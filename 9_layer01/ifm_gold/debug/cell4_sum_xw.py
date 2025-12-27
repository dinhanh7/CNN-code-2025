import os, numpy as np, tensorflow as tf

# ========= CONFIG =========
CANDIDATES = [
    "efficientnetv2_b0_bnless_int8.tflite"
]
TFLITE_PATH = None
for p in CANDIDATES:
    if os.path.exists(p):
        TFLITE_PATH = p
        break
assert TFLITE_PATH is not None, "Không tìm thấy file .tflite nào."

OUT_DIR = "./txt_dump_full_scan_error_only"
os.makedirs(OUT_DIR, exist_ok=True)

# File chứa mẫu sum_xw cần so sánh
HEX_PATH = "sum_xw_xuat_gen.hex"
HEX_DATA = []
if os.path.exists(HEX_PATH):
    print(f"[*] Đã tìm thấy file hex: {HEX_PATH}")
    with open(HEX_PATH, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                HEX_DATA.append(int(line))
    print(f"[*] Đã load {len(HEX_DATA)} mẫu sum_xw để so sánh.")
else:
    print(f"[!] Cảnh báo: Không tìm thấy {HEX_PATH}, sẽ bỏ qua việc so sánh sum_xw.")

# Input deterministic
INPUT_SOURCE = "fixed"             
INPUT_SHAPE  = (1, 224, 224, 3)
RANDOM_SEED  = 123
FIXED_NPY    = os.path.join(OUT_DIR, "fixed_input_uint8.npy")

ELTWISE_MAX_TRACE = 64

# ========= HELPERS =========
def basic_of(td):
    if td is None: return None
    shp = td.get('shape', None)
    if shp is not None:
        shp = [int(v) for v in list(shp)]
    return {
        "name": td.get('name'),
        "index": int(td.get('index')) if td.get('index') is not None else None,
        "shape": shp,
        "dtype": str(td.get('dtype', "")),
    }

def write_tensor_block(f, title, td, arr):
    f.write(f"\n=== {title} ===\n")
    if td is None: f.write("N/A\n"); return
    info = basic_of(td)
    f.write(f"name    : {info['name']}\n")
    f.write(f"shape   : {info['shape']}\n")
    if arr is None: f.write("values  : (N/A)\n"); return
    f.write("values(int):\n")
    f.write(np.array2string(arr, threshold=arr.size, max_line_width=120) + "\n")

# ====== CONV helpers ======
def detect_conv_layout_and_kernel(w, Cin, Cout):
    if w.shape[0] == Cout and w.shape[3] == Cin:
        return "OHWI", int(w.shape[1]), int(w.shape[2])
    if w.shape[2] == Cin and w.shape[3] == Cout:
        return "HWIO", int(w.shape[0]), int(w.shape[1])
    return "OHWI", int(w.shape[1]), int(w.shape[2])

# Hàm tính nhanh chỉ trả về sum_xw để so sánh (không log)
def calculate_sum_xw_fast(ifm, w, h_out, w_out, co, stride, padding, depthwise, layout, Kh, Kw):
    H, W, Cin = ifm.shape[1], ifm.shape[2], ifm.shape[3]
    sH, sW = stride
    if padding == "SAME":
        Ho = (H + sH - 1) // sH
        Wo = (W + sW - 1) // sW
        pad_h = max((Ho - 1) * sH + Kh - H, 0)
        pad_w = max((Wo - 1) * sW + Kw - W, 0)
        pad_top  = pad_h // 2; pad_left = pad_w // 2
    else:
        pad_top = 0; pad_left = 0
    
    sum_xw = np.int64(0)

    if depthwise:
        ci = co 
        w_layout_dw = "1HWC" if w.shape[0] == 1 else "HW1C"
        for kh in range(Kh):
            in_h = h_out * sH + kh - pad_top
            if in_h < 0 or in_h >= H: continue
            for kw in range(Kw):
                in_w = w_out * sW + kw - pad_left
                if in_w < 0 or in_w >= W: continue
                x = int(ifm[0, in_h, in_w, ci])
                if w_layout_dw == "1HWC": ww = int(w[0, kh, kw, co])
                else: ww = int(w[kh, kw, 0, co])
                sum_xw += np.int64(x)*np.int64(ww)
    else:
        for kh in range(Kh):
            in_h = h_out * sH + kh - pad_top
            if in_h < 0 or in_h >= H: continue
            for kw in range(Kw):
                in_w = w_out * sW + kw - pad_left
                if in_w < 0 or in_w >= W: continue
                x_vec = ifm[0, in_h, in_w, :].astype(np.int32)
                if layout == "OHWI":
                    w_vec = w[co, kh, kw, :].astype(np.int32)
                else:
                    w_vec = w[kh, kw, :, co].astype(np.int32)
                sum_xw += np.int64((x_vec * w_vec).sum())
    
    return sum_xw

# Hàm Debug chi tiết (chỉ gọi khi sai)
def debug_mismatch_point(flog, ifm, w, h_out, w_out, co, stride, padding, depthwise, layout, Kh, Kw, expected_hex, hex_line):
    H, W, Cin = ifm.shape[1], ifm.shape[2], ifm.shape[3]
    sH, sW = stride
    if padding == "SAME":
        Ho = (H + sH - 1) // sH
        Wo = (W + sW - 1) // sW
        pad_h = max((Ho - 1) * sH + Kh - H, 0)
        pad_w = max((Wo - 1) * sW + Kw - W, 0)
        pad_top  = pad_h // 2; pad_left = pad_w // 2
    else:
        pad_top = 0; pad_left = 0
    
    flog.write(f"\n[!!!] MISMATCH DETECTED at HexLine {hex_line} | Pos (h={h_out}, w={w_out}, ch={co})\n")
    flog.write(f"Expected (Hex): {expected_hex}\n")
    flog.write("--- Detailed Trace ---\n")
    
    sum_xw = np.int64(0)
    if depthwise:
        ci = co 
        w_layout_dw = "1HWC" if w.shape[0] == 1 else "HW1C"
        for kh in range(Kh):
            in_h = h_out * sH + kh - pad_top
            if in_h < 0 or in_h >= H: continue
            for kw in range(Kw):
                in_w = w_out * sW + kw - pad_left
                if in_w < 0 or in_w >= W: continue
                x = int(ifm[0, in_h, in_w, ci])
                if w_layout_dw == "1HWC": ww = int(w[0, kh, kw, co])
                else: ww = int(w[kh, kw, 0, co])
                prod = x * ww
                flog.write(f"x[{in_h},{in_w},{ci}]={x} * w[{kh},{kw}]={ww} => {prod}\n")
                sum_xw += prod
    else:
        for kh in range(Kh):
            in_h = h_out * sH + kh - pad_top
            if in_h < 0 or in_h >= H: continue
            for kw in range(Kw):
                in_w = w_out * sW + kw - pad_left
                if in_w < 0 or in_w >= W: continue
                x_vec = ifm[0, in_h, in_w, :].astype(np.int32)
                if layout == "OHWI":
                    w_vec = w[co, kh, kw, :].astype(np.int32)
                else:
                    w_vec = w[kh, kw, :, co].astype(np.int32)
                
                for ci in range(Cin):
                    prod = int(x_vec[ci]) * int(w_vec[ci])
                    flog.write(f"x[{in_h},{in_w},{ci}]={int(x_vec[ci])} * w[{kh},{kw},{ci}]={int(w_vec[ci])} => {prod}\n")
                
                sum_xw += np.int64((x_vec * w_vec).sum())
    
    flog.write(f"Calculated sum_xw = {sum_xw}\n")
    flog.write("----------------------\n")

# ========= LOAD & INVOKE =========
print("[*] Using model:", TFLITE_PATH)
interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH, experimental_preserve_all_tensors=True)
interpreter.allocate_tensors()

in_det = interpreter.get_input_details()[0]
in_idx = in_det["index"]
in_scale, in_zp = in_det.get("quantization", (1.0, 0))

if os.path.exists(FIXED_NPY):
    arr_uint8 = np.load(FIXED_NPY)
    real = arr_uint8.astype(np.float32)
else:
    rng = np.random.RandomState(RANDOM_SEED)
    arr_uint8 = rng.randint(0, 256, size=INPUT_SHAPE, dtype=np.uint8)
    np.save(FIXED_NPY, arr_uint8)
    real = arr_uint8.astype(np.float32)

if in_det["dtype"] == np.int8:
    q_in = np.round(real / float(in_scale) + float(in_zp)).clip(-128,127).astype(np.int8)
    interpreter.set_tensor(in_idx, q_in)
else:
    interpreter.set_tensor(in_idx, real.astype(np.float32))

interpreter.invoke()

tensor_details = interpreter.get_tensor_details()
tensor_by_idx = {t["index"]: t for t in tensor_details}
ops = interpreter._get_ops_details()

def try_get_tensor(idx):
    try: return interpreter.get_tensor(idx)
    except: return None

def infer_conv_hyperparams(ifm_shape, ofm_shape):
    if ifm_shape is None or ofm_shape is None: return None
    H, W = ifm_shape[1], ifm_shape[2]
    Ho, Wo = ofm_shape[1], ofm_shape[2]
    for s in [1,2,3,4]:
        ho_same = (H + s - 1) // s
        wo_same = (W + s - 1) // s
        if ho_same == Ho and wo_same == Wo:
            return {"stride": (s,s), "padding": "SAME"}
    return {"stride": (1,1), "padding": "VALID"}

# ========= DUMP + VERIFY (ALL POINTS) =========
FIRST_CONV_CHECKED = False

for op_id, op in enumerate(ops):
    op_name = op.get("op_name", "UNKNOWN")
    in_ids = list(op.get("inputs", []))
    out_ids = list(op.get("outputs", []))

    td_ifm0 = tensor_by_idx.get(int(in_ids[0])) if len(in_ids)>=1 else None
    td_ifm1 = tensor_by_idx.get(int(in_ids[1])) if len(in_ids)>=2 else None
    td_ofm  = tensor_by_idx.get(int(out_ids[0])) if len(out_ids)>=1 else None

    arr_ifm0 = try_get_tensor(td_ifm0["index"]) if td_ifm0 else None
    arr_ifm1 = try_get_tensor(td_ifm1["index"]) if td_ifm1 else None
    arr_ofm  = try_get_tensor(td_ofm["index"])  if td_ofm  else None

    fname = os.path.join(OUT_DIR, f"op{op_id:03d}_{op_name}.txt")
    
    # Chỉ xử lý đặc biệt cho CONV đầu tiên
    if op_name == "CONV_2D" and not FIRST_CONV_CHECKED and len(HEX_DATA) > 0:
        FIRST_CONV_CHECKED = True
        print(f"\n>>> Đang quét toàn bộ điểm ảnh của {op_name} (op {op_id}) để so khớp với Hex...")
        
        with open(fname,"w",encoding="utf-8") as f:
            f.write(f"MODEL : {os.path.basename(TFLITE_PATH)}\n")
            f.write(f"OP #{op_id}: {op_name} (FULL SCAN ERROR LOG)\n")
            write_tensor_block(f,"IFM",     td_ifm0, arr_ifm0)
            write_tensor_block(f,"WEIGHTS", td_ifm1, arr_ifm1)
            
            hyp = infer_conv_hyperparams(arr_ifm0.shape, arr_ofm.shape)
            sH,sW = hyp["stride"]; padding = hyp["padding"]
            Hout, Wout = arr_ofm.shape[1], arr_ofm.shape[2]
            Cin = arr_ifm0.shape[3]
            Cout = arr_ofm.shape[-1]
            
            layout, Kh, Kw = detect_conv_layout_and_kernel(arr_ifm1, Cin=Cin, Cout=Cout)
            
            total_checked = 0
            total_match = 0
            total_diff = 0
            hex_ptr = 0
            
            # QUÉT TOÀN BỘ (H, W, C)
            for h in range(Hout):
                for w in range(Wout):
                    for c in range(Cout):
                        # 1. Tính nhanh
                        val_calc = calculate_sum_xw_fast(
                            arr_ifm0, arr_ifm1, h, w, c,
                            (sH,sW), padding, False, layout, Kh, Kw
                        )
                        
                        # 2. Lấy giá trị Hex tương ứng
                        val_hex = None
                        if hex_ptr < len(HEX_DATA):
                            val_hex = HEX_DATA[hex_ptr]
                            hex_ptr += 1
                        
                        # 3. So sánh
                        if val_hex is not None:
                            total_checked += 1
                            if val_calc == val_hex:
                                total_match += 1
                                # Khớp -> Không làm gì cả (Silent)
                            else:
                                total_diff += 1
                                # Lệch -> Ghi log debug chi tiết
                                debug_mismatch_point(
                                    f, arr_ifm0, arr_ifm1, h, w, c,
                                    (sH,sW), padding, False, layout, Kh, Kw,
                                    val_hex, hex_ptr # hex_ptr đã +1 ở trên, tức là line number (1-based)
                                )
                                # Optional: Stop if too many errors?
                                # if total_diff > 100: break 
                        else:
                            # Hết file hex
                            pass

            f.write(f"\n=== SUMMARY ===\n")
            f.write(f"Total Points Checked: {total_checked}\n")
            f.write(f"MATCH: {total_match}\n")
            f.write(f"DIFF : {total_diff}\n")
            
        print(f"✅ Đã kiểm tra xong Layer đầu tiên.")
        print(f"   Tổng: {total_checked} | Đúng: {total_match} | Sai: {total_diff}")
        print(f"   Log chi tiết lỗi (nếu có) tại: {fname}")
    
    else:
        # Các layer khác chỉ dump info cơ bản
        with open(fname,"w",encoding="utf-8") as f:
            f.write(f"OP #{op_id}: {op_name}\n")
            write_tensor_block(f,"OFM", td_ofm, arr_ofm)

print("\nHoàn tất.")