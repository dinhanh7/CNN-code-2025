# === FULL SCRIPT: TXT DUMP + REQUANT VERIFY + HEX EXPORT ===
# Input: File .tflite (Int8/Quantized)
# Output: Folder chứa log verify và các folder con chứa file .hex (ifm, weight, bias, ofm...)

import os
import shutil
import numpy as np
import tensorflow as tf

# ==========================================
# 1. CONFIGURATION
# ==========================================
# Danh sách file model cần tìm (bạn sửa tên file của bạn vào đây)
CANDIDATES = [
    "efficientnetv2_b0_bnless_int8.tflite",
    "model.tflite" 
]

# Tìm file model
TFLITE_PATH = None
for p in CANDIDATES:
    if os.path.exists(p):
        TFLITE_PATH = p
        break
assert TFLITE_PATH is not None, "❌ Không tìm thấy file .tflite nào! Hãy kiểm tra lại tên file."

# Thư mục xuất kết quả
OUT_DIR = "./dump_output_full"
if os.path.exists(OUT_DIR):
    try:
        shutil.rmtree(OUT_DIR) # Xóa folder cũ để sạch sẽ
    except:
        pass
os.makedirs(OUT_DIR, exist_ok=True)

# Cấu hình Input
INPUT_SOURCE = "fixed"             # "zeros" | "fixed" | "file"
INPUT_SHAPE  = (1, 224, 224, 3)    # Sửa lại theo model của bạn
RANDOM_SEED  = 123
FIXED_NPY    = os.path.join(OUT_DIR, "fixed_input_uint8.npy")

# Cấu hình Verify (Kiểm tra sai số)
PRINT_DEQUANT_VALUES = False
NUM_VERIFY_CHANNELS = 6
GRID_H, GRID_W = 5, 5
DEBUG_FULL_TRACE_MAX = 4   # Số điểm in chi tiết phép nhân cộng
ELTWISE_MAX_TRACE = 64     # Số điểm verify cho Add/Mul

# ==========================================
# 2. HELPER FUNCTIONS (UTILS)
# ==========================================

def qparams_of(td):
    """Lấy thông tin lượng tử hóa từ Tensor Details."""
    if td is None: return None
    qp = td.get('quantization_parameters', {}) or {}
    s  = qp.get('scales', None)
    zp = qp.get('zero_points', None)
    
    # Convert numpy array to list
    s  = None if s  is None else np.array(s).reshape(-1).tolist()
    zp = None if zp is None else np.array(zp).reshape(-1).tolist()
    
    stuple, ztuple = td.get('quantization', (None, None))
    
    return {
        "scales": s, 
        "zero_points": zp, 
        "scale_tuple": float(stuple) if stuple is not None else None,
        "zp_tuple": int(ztuple) if ztuple is not None else None,
    }

def get_qs_qz_final(td):
    """Trả về final scales và zero_points (ưu tiên vector, fallback về scalar)."""
    if td is None: return None, None
    q = qparams_of(td)
    # Ưu tiên mảng 'scales' nếu có dữ liệu
    s = q["scales"] if (q["scales"] is not None and len(q["scales"]) > 0) else [q["scale_tuple"]]
    z = q["zero_points"] if (q["zero_points"] is not None and len(q["zero_points"]) > 0) else [q["zp_tuple"]]
    
    # Nếu vẫn None (ví dụ Bias ko có scale explicit), trả về None
    if s == [None]: s = None
    if z == [None]: z = None
    return s, z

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

def save_decimal_hex(folder, fname, data, is_float=False):
    """Lưu data ra file .hex (dạng thập phân, mỗi số 1 dòng)."""
    if data is None: return
    
    # Tạo đường dẫn
    path = os.path.join(folder, fname)
    
    # Đảm bảo là mảng 1 chiều
    arr = np.array(data).reshape(-1)
    
    # Nếu mảng rỗng hoặc chứa toàn None
    if arr.size == 0 or np.all(arr == None): return

    with open(path, "w") as f:
        for val in arr:
            if val is None: continue
            if is_float:
                # Float: in full precision
                f.write(f"{float(val):.12g}\n")
            else:
                # Int: ép kiểu int
                f.write(f"{int(val)}\n")

def write_tensor_block(f, title, td, arr):
    f.write(f"\n=== {title} ===\n")
    if td is None:
        f.write("N/A\n"); return
    info = basic_of(td); qinf = qparams_of(td)
    f.write(f"name    : {info['name']}\n")
    f.write(f"index   : {info['index']}\n")
    f.write(f"shape   : {info['shape']}\n")
    f.write(f"quant   : {qinf}\n")
    if arr is None:
        f.write("values  : (N/A)\n"); return
    f.write("values(int):\n")
    f.write(np.array2string(arr, threshold=arr.size, max_line_width=120) + "\n")

# --- Math helpers for Verify ---
def broadcast_param(list_or_none, N, default_val):
    if list_or_none is None or len(list_or_none)==0:
        return np.full((N,), default_val)
    if len(list_or_none)==1:
        return np.full((N,), list_or_none[0])
    arr = np.array(list_or_none)
    if arr.size != N: arr = np.resize(arr, N)
    return arr

def quantize_multiplier_smaller_than_one(real_mult):
    rm = np.clip(real_mult, 1e-12, 1.0-1e-7)
    exp = np.zeros_like(rm, dtype=np.int32)
    s = rm.copy()
    while True:
        mask = s < 0.5
        if not np.any(mask): break
        s[mask] *= 2.0
        exp[mask] -= 1
    q = np.floor(s * (1 << 31) + 0.5).astype(np.int64)
    q = np.clip(q, 0, (1 << 31) - 1).astype(np.int32)
    rshift = -exp
    return q, rshift

def srdhm_vec(a, m):
    prod = a.astype(np.int64) * m.astype(np.int64)
    nudge = (1 << 30)
    sign = (prod < 0).astype(np.int64)
    return np.clip(((prod + nudge - sign) >> 31), -2**31, 2**31-1).astype(np.int32)

def rounding_divide_by_pot_scalar(x, shift):
    if shift == 0: return x
    mask = (1 << shift) - 1
    remainder = x & mask
    threshold = (mask >> 1) + (1 if x < 0 else 0)
    return (x >> shift) + (1 if remainder > threshold else 0)

# --- Conv logic for Verify ---
def infer_conv_hyperparams(ifm_shape, ofm_shape):
    if ifm_shape is None or ofm_shape is None: return None
    if len(ifm_shape)!=4 or len(ofm_shape)!=4: return None
    H, W = ifm_shape[1], ifm_shape[2]
    Ho, Wo = ofm_shape[1], ofm_shape[2]
    for s in [1,2,3,4]:
        ho_same = (H + s - 1) // s
        wo_same = (W + s - 1) // s
        if ho_same == Ho and wo_same == Wo:
            return {"stride": (s,s), "padding": "SAME"}
    return {"stride": (1,1), "padding": "VALID"}

def detect_conv_layout_and_kernel(w, Cin, Cout):
    if w.ndim != 4: return "HWIO", 1, 1
    if w.shape[2] == Cin and w.shape[3] == Cout: return "HWIO", int(w.shape[0]), int(w.shape[1]) # TFLite standard
    if w.shape[0] == Cout and w.shape[3] == Cin: return "OHWI", int(w.shape[1]), int(w.shape[2])
    return "HWIO", int(w.shape[0]), int(w.shape[1])

def conv_point_acc_int32_fast(ifm, w, b, h_out, w_out, co, stride, padding, zp_in, zp_w, depthwise, layout, Kh, Kw):
    H, W, Cin = ifm.shape[1], ifm.shape[2], ifm.shape[3]
    sH, sW = stride
    if padding == "SAME":
        Ho = (H + sH - 1) // sH; Wo = (W + sW - 1) // sW
        pad_h = max((Ho - 1) * sH + Kh - H, 0); pad_w = max((Wo - 1) * sW + Kw - W, 0)
        pad_top = pad_h // 2; pad_left = pad_w // 2
    else: pad_top = pad_left = 0
    
    zpw_c = int(zp_w[co]) if np.ndim(zp_w) != 0 else int(zp_w)
    sum_xw = np.int64(0); sum_x = np.int64(0); sum_w = np.int64(0)
    
    if depthwise:
        depth_mult = w.shape[3]; ci = co // depth_mult; dm = co % depth_mult
        for kh in range(Kh):
            in_h = h_out * sH + kh - pad_top
            if in_h < 0 or in_h >= H: continue
            for kw in range(Kw):
                in_w = w_out * sW + kw - pad_left
                if in_w < 0 or in_w >= W: continue
                x = int(ifm[0, in_h, in_w, ci]); ww = int(w[kh, kw, ci, dm])
                sum_xw += np.int64(x)*np.int64(ww); sum_x+=x; sum_w+=ww
        K = Kh * Kw
    else:
        for kh in range(Kh):
            in_h = h_out * sH + kh - pad_top
            if in_h < 0 or in_h >= H: continue
            for kw in range(Kw):
                in_w = w_out * sW + kw - pad_left
                if in_w < 0 or in_w >= W: continue
                x_vec = ifm[0, in_h, in_w, :].astype(np.int32)
                if layout == "OHWI": w_vec = w[co, kh, kw, :].astype(np.int32)
                else: w_vec = w[kh, kw, :, co].astype(np.int32)
                sum_xw += np.int64((x_vec * w_vec).sum())
                sum_x  += np.int64(x_vec.sum())
                sum_w  += np.int64(w_vec.sum())
        K = Kh * Kw * Cin
    acc64 = sum_xw - np.int64(zp_in) * sum_w - np.int64(zpw_c) * sum_x + np.int64(K) * np.int64(zp_in) * np.int64(zpw_c)
    if b is not None: acc64 += np.int64(int(b[co]))
    return np.int32(np.clip(acc64, -2**31, 2**31-1))

# ==========================================
# 3. MAIN EXECUTION
# ==========================================

print(f"[*] Loading model: {TFLITE_PATH}")
interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH, experimental_preserve_all_tensors=True)
interpreter.allocate_tensors()

# --- INPUT SETUP ---
in_det = interpreter.get_input_details()[0]
in_idx = in_det["index"]
in_scale, in_zp = in_det.get("quantization", (1.0, 0))

if INPUT_SOURCE == "zeros":
    real = np.zeros(INPUT_SHAPE, np.float32)
elif INPUT_SOURCE == "fixed":
    if os.path.exists(FIXED_NPY):
        arr_uint8 = np.load(FIXED_NPY)
    else:
        print("[*] Creating new random fixed input...")
        rng = np.random.RandomState(RANDOM_SEED)
        arr_uint8 = rng.randint(0, 256, size=INPUT_SHAPE, dtype=np.uint8)
        np.save(FIXED_NPY, arr_uint8)
    real = arr_uint8.astype(np.float32)
elif INPUT_SOURCE == "file":
    arr = np.load(FIXED_NPY)
    real = arr.astype(np.float32)

np.save(os.path.join(OUT_DIR, "input_used.npy"), real.astype(np.float32))

# Quantize Input if needed
if in_det["dtype"] == np.int8:
    q_in = np.round(real / float(in_scale) + float(in_zp)).clip(-128,127).astype(np.int8)
    interpreter.set_tensor(in_idx, q_in)
elif in_det["dtype"] == np.uint8:
    q_in = np.round(real / float(in_scale) + float(in_zp)).clip(0,255).astype(np.uint8)
    interpreter.set_tensor(in_idx, q_in)
else:
    interpreter.set_tensor(in_idx, real.astype(np.float32))

# --- RUN INFERENCE ---
print("[*] Running inference...")
interpreter.invoke()

tensor_details = interpreter.get_tensor_details()
tensor_by_idx = {t["index"]: t for t in tensor_details}
ops = interpreter._get_ops_details()

def try_get_tensor(idx):
    try: return interpreter.get_tensor(idx)
    except: return None

# --- PROCESS OPERATORS ---
print(f"[*] Processing {len(ops)} operators...")

for op_id, op in enumerate(ops):
    op_name = op.get("op_name", "UNKNOWN")
    in_ids = list(op.get("inputs", []))
    out_ids = list(op.get("outputs", []))

    # Lấy thông tin Tensor
    td_ifm0 = tensor_by_idx.get(int(in_ids[0])) if len(in_ids)>=1 else None
    td_ifm1 = tensor_by_idx.get(int(in_ids[1])) if len(in_ids)>=2 else None # Weight / Input2
    td_b    = tensor_by_idx.get(int(in_ids[2])) if len(in_ids)>=3 else None # Bias
    td_ofm  = tensor_by_idx.get(int(out_ids[0])) if len(out_ids)>=1 else None

    # Lấy dữ liệu mảng
    arr_ifm0 = try_get_tensor(td_ifm0["index"]) if td_ifm0 else None
    arr_ifm1 = try_get_tensor(td_ifm1["index"]) if td_ifm1 else None
    arr_b    = try_get_tensor(td_b["index"])    if td_b    else None
    arr_ofm  = try_get_tensor(td_ofm["index"])  if td_ofm  else None

    # =================================================================
    # A. TEXT LOG & VERIFY (Giữ lại logic cũ để kiểm tra)
    # =================================================================
    txt_fname = os.path.join(OUT_DIR, f"op{op_id:03d}_{op_name}.txt")
    with open(txt_fname,"w",encoding="utf-8") as f:
        f.write(f"MODEL : {os.path.basename(TFLITE_PATH)}\n")
        f.write(f"OP #{op_id}: {op_name}\n")
        
        # Log cơ bản
        if op_name in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"):
            write_tensor_block(f,"IFM",     td_ifm0, arr_ifm0)
            write_tensor_block(f,"WEIGHTS", td_ifm1, arr_ifm1)
            write_tensor_block(f,"BIAS",    td_b,    arr_b)
            write_tensor_block(f,"OFM",     td_ofm,  arr_ofm)
        else:
            write_tensor_block(f,"IFM0", td_ifm0, arr_ifm0)
            write_tensor_block(f,"IFM1", td_ifm1, arr_ifm1)
            write_tensor_block(f,"OFM",  td_ofm,  arr_ofm)

        # Logic Verify Conv/Depthwise (Thu gọn)
        if op_name in ("CONV_2D","DEPTHWISE_CONV_2D") and arr_ifm0 is not None and arr_ofm is not None:
            qi, qw, qo = qparams_of(td_ifm0), qparams_of(td_ifm1), qparams_of(td_ofm)
            s_in = qi["scale_tuple"]; zp_in = qi["zp_tuple"]
            
            # Identify Channel Out for Per-Channel Quant
            N = int(arr_ofm.shape[-1])
            s_w = broadcast_param(qw["scales"] or [1.0], N, 1.0).astype(np.float64)
            zp_w = broadcast_param(qw["zero_points"] or [0], N, 0).astype(np.int32)
            s_out = broadcast_param(qo["scales"] or [qo["scale_tuple"] or 1.0], N, 1.0).astype(np.float64)
            zp_out = broadcast_param(qo["zero_points"] or [qo["zp_tuple"] or 0], N, 0).astype(np.int32)
            
            # Calc Multiplier
            if s_in is not None:
                rm = (float(s_in) * s_w) / s_out
                M, rshift = quantize_multiplier_smaller_than_one(rm)
                
                # Run sample verify
                f.write("\n--- VERIFY SAMPLE OUTPUTS ---\n")
                hyp = infer_conv_hyperparams(arr_ifm0.shape, arr_ofm.shape)
                sH, sW = hyp["stride"]; padding = hyp["padding"]
                Hout, Wout = arr_ofm.shape[1], arr_ofm.shape[2]
                Cin = arr_ifm0.shape[3]
                layout, Kh, Kw = detect_conv_layout_and_kernel(arr_ifm1, Cin, N) if op_name=="CONV_2D" else ("HWIO", arr_ifm1.shape[0], arr_ifm1.shape[1])
                b = arr_b.reshape(-1).astype(np.int32) if arr_b is not None else None

                # Check vài điểm giữa ảnh
                cy, cx = Hout//2, Wout//2
                tested = 0
                for c in range(min(N, NUM_VERIFY_CHANNELS)):
                    acc = conv_point_acc_int32_fast(
                        arr_ifm0, arr_ifm1, b, cy, cx, c,
                        (sH,sW), padding, int(zp_in), zp_w,
                        depthwise=(op_name=="DEPTHWISE_CONV_2D"), layout=layout, Kh=Kh, Kw=Kw
                    )
                    mul = srdhm_vec(np.array([acc],dtype=np.int32), np.array([int(M[c])],dtype=np.int32))[0]
                    rq  = rounding_divide_by_pot_scalar(int(mul), int(rshift[c]))
                    y_calc = int(np.clip(int(zp_out[c]) + rq, -128, 127))
                    y_ref = int(arr_ofm[0, cy, cx, c])
                    ok = "OK" if y_calc==y_ref else "DIFF"
                    f.write(f"Pos({cy},{cx}), Ch={c} | Acc={acc} | M={M[c]},n={rshift[c]} | Calc={y_calc} | Ref={y_ref} | {ok}\n")
    
    # =================================================================
    # B. EXPORT HEX FILES (Dành cho mô phỏng phần cứng)
    # =================================================================
    hex_dir = os.path.join(OUT_DIR, f"op{op_id:03d}_{op_name}_hex")
    os.makedirs(hex_dir, exist_ok=True)

    # 1. EXPORT IFM
    s_ifm, z_ifm = get_qs_qz_final(td_ifm0)
    save_decimal_hex(hex_dir, "ifm.hex",        arr_ifm0, is_float=False)
    save_decimal_hex(hex_dir, "ifm_scale.hex",  s_ifm,    is_float=True)
    save_decimal_hex(hex_dir, "ifm_zp.hex",     z_ifm,    is_float=False)

    # 2. EXPORT OFM
    s_ofm, z_ofm = get_qs_qz_final(td_ofm)
    save_decimal_hex(hex_dir, "ofm_hs.hex",        arr_ofm,  is_float=False)
    save_decimal_hex(hex_dir, "ofm_layer01_scale.hex",  s_ofm,    is_float=True)
    save_decimal_hex(hex_dir, "ofm_layer01_zp.hex",     z_ofm,    is_float=False)

    # 3. EXPORT WEIGHT & BIAS
    # Xử lý cho Conv/FC
    if op_name in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"):
        s_w, z_w = get_qs_qz_final(td_ifm1)
        save_decimal_hex(hex_dir, "weight_01.hex",       arr_ifm1, is_float=False)
        save_decimal_hex(hex_dir, "weight_01_scale.hex", s_w,      is_float=True)
        save_decimal_hex(hex_dir, "weight_01_zp.hex",    z_w,      is_float=False)

        if arr_b is not None:
            s_b, z_b = get_qs_qz_final(td_b)
            save_decimal_hex(hex_dir, "bias_01.hex",       arr_b, is_float=False)
            save_decimal_hex(hex_dir, "bias_01_scale.hex", s_b,   is_float=True)
            save_decimal_hex(hex_dir, "bias_01_zp.hex",    z_b,   is_float=False)

    # Xử lý cho Add/Mul/Sub (Coi Input thứ 2 là weight để mapping file)
    elif op_name in ("ADD", "MUL", "SUB"):
         s_in1, z_in1 = get_qs_qz_final(td_ifm1)
         save_decimal_hex(hex_dir, "weight_01.hex",       arr_ifm1, is_float=False)
         save_decimal_hex(hex_dir, "weight_01_scale.hex", s_in1,    is_float=True)
         save_decimal_hex(hex_dir, "weight_01_zp.hex",    z_in1,    is_float=False)

print(f"\n✅ Done! Output saved to: {os.path.abspath(OUT_DIR)}")