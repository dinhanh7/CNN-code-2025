import os, numpy as np, tensorflow as tf

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
# Thay đổi tên file model của bạn ở đây
CANDIDATES = [
    "bnless_int8.tflite",
    "model.tflite", 
]

TFLITE_PATH = None
for p in CANDIDATES:
    if os.path.exists(p):
        TFLITE_PATH = p
        break

# Thư mục chứa kết quả
OUT_DIR = "./txt_dump_full_debug"
os.makedirs(OUT_DIR, exist_ok=True)

# --- TÙY CHỌN QUAN TRỌNG ---
DUMP_FULL_ACC = True       # True: Xuất TOÀN BỘ Acc ra file (chạy sẽ lâu với layer lớn)
INPUT_SOURCE  = "fixed"    # "zeros" | "fixed" | "file"
INPUT_SHAPE   = (1, 224, 224, 3)

# Cấu hình kiểm tra
NUM_VERIFY_CHANNELS = 6    # Số kênh sẽ in chi tiết debug
GRID_H, GRID_W      = 5, 5 # Lưới điểm ảnh kiểm tra (để tránh in log quá dài)

# ==============================================================================
# 2. HELPER FUNCTIONS (COMMON)
# ==============================================================================
def qparams_of(td):
    if td is None: return None
    qp = td.get('quantization_parameters', {}) or {}
    s  = qp.get('scales', None)
    zp = qp.get('zero_points', None)
    ax = qp.get('quantized_dimension', None)
    s  = None if s  is None else [float(x) for x in np.array(s).reshape(-1)]
    zp = None if zp is None else [int(x)   for x in np.array(zp).reshape(-1)]
    stuple, ztuple = td.get('quantization', (None, None))
    return {
        "scales": s, "zero_points": zp, 
        "scale_tuple": None if stuple is None else float(stuple),
        "zp_tuple": None if ztuple is None else int(ztuple),
    }

def basic_of(td):
    if td is None: return None
    shp = td.get('shape', None)
    if shp is not None: shp = [int(v) for v in list(shp)]
    return {
        "name": td.get('name'), "index": td.get('index'), 
        "shape": shp, "dtype": str(td.get('dtype', ""))
    }

def write_tensor_block(f, title, td, arr):
    f.write(f"\n=== {title} ===\n")
    if td is None: f.write("N/A\n"); return
    info = basic_of(td); qinf = qparams_of(td)
    f.write(f"name: {info['name']}, index: {info['index']}, shape: {info['shape']}, dtype: {info['dtype']}\n")
    f.write(f"quant: {qinf}\n")
    if arr is None: f.write("values: (N/A)\n"); return
    f.write("values(int):\n")
    f.write(np.array2string(arr, threshold=arr.size, max_line_width=120) + "\n")

def infer_conv_hyperparams(ifm_shape, ofm_shape):
    if ifm_shape is None or ofm_shape is None: return {"stride": (1,1), "padding": "VALID"}
    H, W = ifm_shape[1], ifm_shape[2]
    Ho, Wo = ofm_shape[1], ofm_shape[2]
    for s in [1,2,3,4]:
        if (H+s-1)//s == Ho and (W+s-1)//s == Wo: return {"stride": (s,s), "padding": "SAME"}
    return {"stride": (1,1), "padding": "VALID"}

def detect_conv_layout_and_kernel(w, Cin, Cout):
    if w.shape[2] == Cin and w.shape[3] == Cout: return "HWIO", w.shape[0], w.shape[1]
    if w.shape[0] == Cout and w.shape[3] == Cin: return "OHWI", w.shape[1], w.shape[2]
    return "HWIO", w.shape[0], w.shape[1]

def broadcast_param(list_or_none, N, default_val):
    if not list_or_none: return np.full((N,), default_val)
    arr = np.array(list_or_none)
    return np.resize(arr, N) if arr.size != N else arr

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
    return q, -exp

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

# ==============================================================================
# 3. CORE LOGIC: CALC ACC (RAW) & TRACE DEBUG
# ==============================================================================

# --- Hàm 1: Tính ACC nhanh (để dump full file) ---
def conv_point_acc_raw(ifm, w, b, h_out, w_out, co, stride, padding, zp_in, zp_w, depthwise, layout, Kh, Kw):
    H, W, Cin = ifm.shape[1], ifm.shape[2], ifm.shape[3]
    sH, sW = stride
    if padding == "SAME":
        pad_h = max(((H + sH - 1)//sH - 1)*sH + Kh - H, 0)
        pad_w = max(((W + sW - 1)//sW - 1)*sW + Kw - W, 0)
        pad_top, pad_left = pad_h // 2, pad_w // 2
    else: pad_top = pad_left = 0

    zpw_c = int(zp_w[co]) if np.ndim(zp_w) != 0 else int(zp_w)
    h_start = h_out * sH - pad_top
    w_start = w_out * sW - pad_left
    h_k_s, h_k_e = max(0, -h_start), min(Kh, H - h_start)
    w_k_s, w_k_e = max(0, -w_start), min(Kw, W - w_start)
    
    sum_xw = sum_x = sum_w = np.int64(0)
    
    if depthwise:
        ci, dm = co // w.shape[3], co % w.shape[3]
        if h_k_s < h_k_e and w_k_s < w_k_e:
            sub_x = ifm[0, h_start+h_k_s:h_start+h_k_e, w_start+w_k_s:w_start+w_k_e, ci].astype(np.int64)
            sub_w = w[h_k_s:h_k_e, w_k_s:w_k_e, ci, dm].astype(np.int64)
            sum_xw, sum_x, sum_w = np.sum(sub_x * sub_w), np.sum(sub_x), np.sum(sub_w)
        K = Kh * Kw
    else:
        if h_k_s < h_k_e and w_k_s < w_k_e:
            sub_x = ifm[0, h_start+h_k_s:h_start+h_k_e, w_start+w_k_s:w_start+w_k_e, :].astype(np.int64)
            if layout == "OHWI": sub_w = w[co, h_k_s:h_k_e, w_k_s:w_k_e, :].astype(np.int64)
            else: sub_w = w[h_k_s:h_k_e, w_k_s:w_k_e, :, co].astype(np.int64)
            sum_xw, sum_x, sum_w = np.sum(sub_x * sub_w), np.sum(sub_x), np.sum(sub_w)
        K = Kh * Kw * Cin

    acc64 = sum_xw - np.int64(zp_in)*sum_w - np.int64(zpw_c)*sum_x + np.int64(K)*np.int64(zp_in)*np.int64(zpw_c)
    if b is not None: acc64 += np.int64(int(b[co]))
    return acc64

# --- Hàm 2: Trace Debug Chi Tiết (x * w) ---
def conv_point_trace_debug(flog, ifm, w, b, h_out, w_out, co, stride, padding, zp_in, zp_w, depthwise, layout, Kh, Kw):
    H, W, Cin = ifm.shape[1], ifm.shape[2], ifm.shape[3]
    sH, sW = stride
    if padding == "SAME":
        pad_h = max(((H + sH - 1)//sH - 1)*sH + Kh - H, 0)
        pad_w = max(((W + sW - 1)//sW - 1)*sW + Kw - W, 0)
        pad_top, pad_left = pad_h // 2, pad_w // 2
    else: pad_top = pad_left = 0

    zpw_c = int(zp_w[co]) if np.ndim(zp_w) != 0 else int(zp_w)
    
    flog.write(f"--- DEBUG ACC for (h={h_out}, w={w_out}, ch={co}) ---\n")
    sum_xw = np.int64(0); sum_x = np.int64(0); sum_w = np.int64(0)

    if depthwise:
        depth_mult = w.shape[3]
        ci, dm = co // depth_mult, co % depth_mult
        for kh in range(Kh):
            in_h = h_out * sH + kh - pad_top
            if not (0 <= in_h < H): continue
            for kw in range(Kw):
                in_w = w_out * sW + kw - pad_left
                if not (0 <= in_w < W): continue
                x_val, w_val = int(ifm[0, in_h, in_w, ci]), int(w[kh, kw, ci, dm])
                prod = x_val * w_val
                flog.write(f"x[{in_h},{in_w},{ci}]={x_val} * w[{kh},{kw},{ci},{dm}]={w_val} => {prod}\n")
                sum_xw += prod; sum_x += x_val; sum_w += w_val
        K = Kh * Kw
    else:
        for kh in range(Kh):
            in_h = h_out * sH + kh - pad_top
            if not (0 <= in_h < H): continue
            for kw in range(Kw):
                in_w = w_out * sW + kw - pad_left
                if not (0 <= in_w < W): continue
                x_vec = ifm[0, in_h, in_w, :].astype(np.int32)
                if layout == "OHWI": w_vec = w[co, kh, kw, :].astype(np.int32)
                else: w_vec = w[kh, kw, :, co].astype(np.int32)
                
                for ci in range(Cin):
                    xv, wv = int(x_vec[ci]), int(w_vec[ci])
                    w_idx = f"{co},{kh},{kw},{ci}" if layout=="OHWI" else f"{kh},{kw},{ci},{co}"
                    flog.write(f"x[{in_h},{in_w},{ci}]={xv} * w[{w_idx}]={wv} => {xv*wv}\n")
                
                sum_xw += np.int64(np.sum(x_vec * w_vec))
                sum_x += np.int64(np.sum(x_vec))
                sum_w += np.int64(np.sum(w_vec))
        K = Kh * Kw * Cin

    term_zin = -np.int64(zp_in) * sum_w
    term_zw = -np.int64(zpw_c) * sum_x
    term_const = np.int64(K) * np.int64(zp_in) * np.int64(zpw_c)
    acc64 = sum_xw + term_zin + term_zw + term_const
    
    flog.write(f"sum_xw={sum_xw}, sum_x={sum_x}, sum_w={sum_w}\n")
    flog.write(f"-zp_in*sum_w={term_zin}, -zp_w*sum_x={term_zw}, +K*zp_in*zp_w={term_const}\n")
    if b is not None:
        acc64 += np.int64(int(b[co]))
        flog.write(f"+bias={int(b[co])}\n")
    flog.write(f"acc(before clip)={acc64}\n")
    return acc64

# ==============================================================================
# 4. MAIN EXECUTION
# ==============================================================================
if TFLITE_PATH is None:
    print("❌ Error: Không tìm thấy file TFLite. Hãy kiểm tra đường dẫn.")
else:
    print(f"[*] Loading: {TFLITE_PATH}")
    interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH, experimental_preserve_all_tensors=True)
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    
    # 4.1 Input Generator
    if INPUT_SOURCE == "zeros": real = np.zeros(INPUT_SHAPE, np.float32)
    elif INPUT_SOURCE == "fixed":
        fixed_npy = os.path.join(OUT_DIR, "fixed_input_uint8.npy")
        if os.path.exists(fixed_npy): arr_uint8 = np.load(fixed_npy)
        else:
            arr_uint8 = np.random.RandomState(123).randint(0, 256, INPUT_SHAPE, dtype=np.uint8)
            np.save(fixed_npy, arr_uint8)
        real = arr_uint8.astype(np.float32)
    elif INPUT_SOURCE == "file": real = np.load(os.path.join(OUT_DIR, "fixed_input_uint8.npy")).astype(np.float32)
    
    np.save(os.path.join(OUT_DIR, "input_used.npy"), real)
    
    # 4.2 Set Input & Invoke
    if in_det["dtype"] == np.int8:
        sc, zp = in_det["quantization"]
        interpreter.set_tensor(in_det["index"], np.round(real/sc + zp).clip(-128,127).astype(np.int8))
    else: interpreter.set_tensor(in_det["index"], real)
    
    interpreter.invoke()
    
    # 4.3 Process Layers
    tensor_by_idx = {t["index"]: t for t in interpreter.get_tensor_details()}
    ops = interpreter._get_ops_details()

    for op_id, op in enumerate(ops):
        op_name = op.get("op_name", "UNKNOWN")
        in_ids, out_ids = list(op.get("inputs", [])), list(op.get("outputs", []))
        
        td_in = tensor_by_idx.get(in_ids[0]) if in_ids else None
        td_w  = tensor_by_idx.get(in_ids[1]) if len(in_ids)>1 else None
        td_b  = tensor_by_idx.get(in_ids[2]) if len(in_ids)>2 else None
        td_out= tensor_by_idx.get(out_ids[0]) if out_ids else None
        
        arr_in = interpreter.get_tensor(td_in["index"]) if td_in else None
        arr_w  = interpreter.get_tensor(td_w["index"]) if td_w else None
        arr_b  = interpreter.get_tensor(td_b["index"]) if td_b else None
        arr_out= interpreter.get_tensor(td_out["index"]) if td_out else None

        # --- A. Basic Dump (Input/Output Tensors) ---
        fname = os.path.join(OUT_DIR, f"op{op_id:03d}_{op_name}.txt")
        with open(fname, "w", encoding="utf-8") as f:
            f.write(f"OP: {op_name}\n")
            write_tensor_block(f, "IFM", td_in, arr_in)
            write_tensor_block(f, "WEIGHTS", td_w, arr_w)
            write_tensor_block(f, "BIAS", td_b, arr_b)
            write_tensor_block(f, "OFM", td_out, arr_out)
        
        # --- B. CONV Special Handling ---
        if op_name in ("CONV_2D", "DEPTHWISE_CONV_2D") and arr_in is not None and arr_out is not None:
            qi, qw, qo = qparams_of(td_in), qparams_of(td_w), qparams_of(td_out)
            Cin, N = arr_in.shape[3], arr_out.shape[3]
            
            # Conv Params
            ifm_shape, ofm_shape = list(arr_in.shape), list(arr_out.shape)
            hyp = infer_conv_hyperparams(ifm_shape, ofm_shape)
            sH, sW = hyp["stride"]; padding = hyp["padding"]
            Hout, Wout = ofm_shape[1], ofm_shape[2]
            
            # Layout & Kernel
            layout, Kh, Kw = ("HWIO", 1, 1)
            if op_name == "CONV_2D": layout, Kh, Kw = detect_conv_layout_and_kernel(arr_w, Cin, N)
            else: Kh, Kw = arr_w.shape[0], arr_w.shape[1]
            
            # Quant Params Pre-process
            zp_in_val = qi["zp_tuple"] if qi else 0
            zp_w_vec = broadcast_param(qw["zero_points"] if qw else [0], N, 0)
            zp_out_vec = broadcast_param(qo["zero_points"] if qo else [0], N, 0)
            
            # Calculate M & Shift
            s_in = qi["scale_tuple"] if qi else 1.0
            s_out = broadcast_param(qo["scales"] if qo else [1.0], N, 1.0)
            s_w = broadcast_param(qw["scales"] if qw else [1.0], N, 1.0)
            real_m = (s_in * s_w) / s_out
            M_vec, shift_vec = quantize_multiplier_smaller_than_one(real_m)
            
            # --- 1. DUMP FULL ACC (TO TXT) ---
            if DUMP_FULL_ACC:
                acc_fname = os.path.join(OUT_DIR, f"acc_dump_op{op_id:03d}_{op_name}.txt")
                print(f"   -> Generating ACC Dump: {acc_fname}")
                try:
                    with open(acc_fname, "w") as fa:
                        # Dùng vòng lặp thuần tuý để đảm bảo thứ tự
                        # Để tối ưu tốc độ, có thể dùng multiprocessing nếu cần, nhưng code này ưu tiên đơn giản
                        for hh in range(Hout):
                            for ww in range(Wout):
                                for cc in range(N):
                                    raw_acc = conv_point_acc_raw(
                                        arr_in, arr_w, arr_b, hh, ww, cc, (sH,sW), padding, 
                                        zp_in_val, zp_w_vec, (op_name=="DEPTHWISE_CONV_2D"), layout, Kh, Kw
                                    )
                                    fa.write(f"{raw_acc}\n")
                except Exception as e: print(f"Error dumping ACC: {e}")

            # --- 2. TRACE DEBUG (DETAILED) ---
            trace_fname = os.path.join(OUT_DIR, f"trace_debug_op{op_id:03d}_{op_name}.txt")
            print(f"   -> Generating Trace: {trace_fname}")
            with open(trace_fname, "w") as ft:
                ft.write(f"TRACE DEBUG: {op_name}, Kernel: {Kh}x{Kw}, Stride: {sH}x{sW}\n")
                
                # Chỉ debug trên lưới mẫu (Grid)
                hs = np.linspace(0, Hout-1, num=min(GRID_H, Hout), dtype=int)
                ws = np.linspace(0, Wout-1, num=min(GRID_W, Wout), dtype=int)
                
                for hh in hs:
                    for ww in ws:
                        for cc in range(min(N, NUM_VERIFY_CHANNELS)):
                            acc = conv_point_trace_debug(
                                ft, arr_in, arr_w, arr_b, hh, ww, cc, (sH,sW), padding,
                                zp_in_val, zp_w_vec, (op_name=="DEPTHWISE_CONV_2D"), layout, Kh, Kw
                            )
                            # Verify Requant
                            mul = srdhm_vec(np.array([acc]), np.array([M_vec[cc]]))[0]
                            res = rounding_divide_by_pot_scalar(mul, shift_vec[cc])
                            final = np.clip(res + zp_out_vec[cc], -128, 127)
                            match = "MATCH" if final == int(arr_out[0,hh,ww,cc]) else "DIFF"
                            ft.write(f"REQUANT CHECK: Acc={acc} -> SRDHM={mul} -> Shift={res} -> +ZP={final} (Ref={int(arr_out[0,hh,ww,cc])}) [{match}]\n\n")

    print(f"\n✅ Done! Check results in: {os.path.abspath(OUT_DIR)}")