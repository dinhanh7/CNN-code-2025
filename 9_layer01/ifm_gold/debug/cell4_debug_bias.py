import os
import numpy as np
import tensorflow as tf

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
# File TFLite cần kiểm tra
CANDIDATES = [
    "efficientnetv2_b0_bnless_int8.tflite",
    "bnless_int8.tflite",
    "model.tflite", 
]

TFLITE_PATH = None
for p in CANDIDATES:
    if os.path.exists(p):
        TFLITE_PATH = p
        break

# --- QUAN TRỌNG: ĐỔI FILE THAM CHIẾU SANG HEX ---
ACC_REF_PATH = "sum_xw_xuat_gen.hex" 

# Thư mục chứa kết quả debug
OUT_DIR = "./debug_mismatch_output"
os.makedirs(OUT_DIR, exist_ok=True)

# Input Source
INPUT_SOURCE  = "fixed"    # "zeros" | "fixed" | "file"
INPUT_SHAPE   = (1, 224, 224, 3)

# ==============================================================================
# 2. HELPER FUNCTIONS
# ==============================================================================
def load_hex_ref(path):
    """Đọc file hex và convert sang signed 32-bit int"""
    vals = []
    if not os.path.exists(path):
        return vals
    print(f"[*] Reading HEX Reference: {path}")
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    # Parse hex string to int
                    val = int(line, 16)
                    # Handle 32-bit Two's Complement (cho số âm)
                    if val & 0x80000000:
                        val -= 0x100000000
                    vals.append(val)
                except ValueError:
                    print(f"⚠️ Bỏ qua dòng không hợp lệ: {line}")
    print(f"    -> Đã đọc {len(vals)} giá trị từ file Hex.")
    return vals

def qparams_of(td):
    if td is None: return None
    qp = td.get('quantization_parameters', {}) or {}
    s  = qp.get('scales', None)
    zp = qp.get('zero_points', None)
    stuple, ztuple = td.get('quantization', (None, None))
    return {
        "scales": s, "zero_points": zp, 
        "scale_tuple": None if stuple is None else float(stuple),
        "zp_tuple": None if ztuple is None else int(ztuple),
    }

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

# ==============================================================================
# 3. CORE LOGIC: CALC SUM_XW (NO BIAS) & TRACE DEBUG
# ==============================================================================

# --- Hàm 1: Tính nhanh giá trị sum_xw ---
def conv_point_calculate_sum_xw(ifm, w, h_out, w_out, co, stride, padding, depthwise, layout, Kh, Kw):
    H, W = ifm.shape[1], ifm.shape[2]
    sH, sW = stride
    if padding == "SAME":
        pad_h = max(((H + sH - 1)//sH - 1)*sH + Kh - H, 0)
        pad_w = max(((W + sW - 1)//sW - 1)*sW + Kw - W, 0)
        pad_top, pad_left = pad_h // 2, pad_w // 2
    else: pad_top = pad_left = 0

    h_start = h_out * sH - pad_top
    w_start = w_out * sW - pad_left
    
    h_k_s, h_k_e = max(0, -h_start), min(Kh, H - h_start)
    w_k_s, w_k_e = max(0, -w_start), min(Kw, W - w_start)
    
    sum_xw = np.int64(0)
    
    if depthwise:
        ci, dm = co // w.shape[3], co % w.shape[3]
        if h_k_s < h_k_e and w_k_s < w_k_e:
            sub_x = ifm[0, h_start+h_k_s:h_start+h_k_e, w_start+w_k_s:w_start+w_k_e, ci].astype(np.int64)
            sub_w = w[h_k_s:h_k_e, w_k_s:w_k_e, ci, dm].astype(np.int64)
            sum_xw = np.sum(sub_x * sub_w)
    else:
        # Standard Conv
        if h_k_s < h_k_e and w_k_s < w_k_e:
            sub_x = ifm[0, h_start+h_k_s:h_start+h_k_e, w_start+w_k_s:w_start+w_k_e, :].astype(np.int64)
            if layout == "OHWI": sub_w = w[co, h_k_s:h_k_e, w_k_s:w_k_e, :].astype(np.int64)
            else: sub_w = w[h_k_s:h_k_e, w_k_s:w_k_e, :, co].astype(np.int64)
            sum_xw = np.sum(sub_x * sub_w)

    return sum_xw 

# --- Hàm 2: Trace Debug Chi Tiết ---
def conv_point_trace_debug(flog, line_idx, ifm, w, b, h_out, w_out, co, stride, padding, depthwise, layout, Kh, Kw):
    H, W, Cin = ifm.shape[1], ifm.shape[2], ifm.shape[3]
    sH, sW = stride
    if padding == "SAME":
        pad_h = max(((H + sH - 1)//sH - 1)*sH + Kh - H, 0)
        pad_w = max(((W + sW - 1)//sW - 1)*sW + Kw - W, 0)
        pad_top, pad_left = pad_h // 2, pad_w // 2
    else: pad_top = pad_left = 0

    flog.write(f"\n=======================================================\n")
    flog.write(f"!!! MISMATCH FOUND AT LINE {line_idx} IN HEX FILE !!!\n")
    flog.write(f"--- DEBUG SUM_XW for (h={h_out}, w={w_out}, ch={co}) ---\n")
    
    sum_xw = np.int64(0)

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
                sum_xw += prod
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
                    # w_idx logic for display
                    if layout=="OHWI": w_idx = f"{co},{kh},{kw},{ci}" 
                    else: w_idx = f"{kh},{kw},{ci},{co}"
                    
                    flog.write(f"x[{in_h},{in_w},{ci}]={xv} * w[{w_idx}]={wv} => {xv*wv}\n")
                
                sum_xw += np.int64(np.sum(x_vec * w_vec))

    bias_val = 0
    if b is not None: bias_val = int(b[co])

    flog.write(f"\nFinal Calculated Results:\n")
    flog.write(f"  sum_xw (RAW)      = {sum_xw}\n")
    flog.write(f"  Bias (if needed)  = {bias_val}\n")
    flog.write(f"  sum_xw + Bias     = {sum_xw + bias_val}\n")
    flog.write(f"=======================================================\n")
    return sum_xw

# ==============================================================================
# 4. MAIN EXECUTION
# ==============================================================================
if TFLITE_PATH is None:
    print("❌ Error: Không tìm thấy file TFLite.")
else:
    print(f"[*] Loading Model: {TFLITE_PATH}")
    interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH, experimental_preserve_all_tensors=True)
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    
    # Load Hex Ref
    ref_vals = load_hex_ref(ACC_REF_PATH)
    if not ref_vals:
        print(f"⚠️ Warning: Không tìm thấy hoặc không đọc được {ACC_REF_PATH}.")

    # --- PREPARE INPUT ---
    if INPUT_SOURCE == "zeros": real = np.zeros(INPUT_SHAPE, np.float32)
    elif INPUT_SOURCE == "fixed":
        fixed_npy = os.path.join(OUT_DIR, "fixed_input_uint8.npy")
        if os.path.exists(fixed_npy): arr_uint8 = np.load(fixed_npy)
        else:
            arr_uint8 = np.random.RandomState(123).randint(0, 256, INPUT_SHAPE, dtype=np.uint8)
            np.save(fixed_npy, arr_uint8)
        real = arr_uint8.astype(np.float32)
    elif INPUT_SOURCE == "file": 
        real = np.load(os.path.join(OUT_DIR, "fixed_input_uint8.npy")).astype(np.float32)
    
    np.save(os.path.join(OUT_DIR, "input_used.npy"), real)
    
    # Quantize input
    if in_det["dtype"] == np.int8:
        sc, zp = in_det["quantization"]
        interpreter.set_tensor(in_det["index"], np.round(real/sc + zp).clip(-128,127).astype(np.int8))
    else: interpreter.set_tensor(in_det["index"], real)
    
    interpreter.invoke()
    
    # --- PROCESS ONLY THE FIRST CONV LAYER ---
    tensor_by_idx = {t["index"]: t for t in interpreter.get_tensor_details()}
    ops = interpreter._get_ops_details()

    global_ref_idx = 0 
    mismatch_count = 0
    processed_conv_layers = 0 # Đếm số layer Conv đã xử lý

    for op_id, op in enumerate(ops):
        if processed_conv_layers >= 1: 
            print("[*] Đã kiểm tra xong layer đầu tiên. Dừng chương trình.")
            break

        op_name = op.get("op_name", "UNKNOWN")
        in_ids, out_ids = list(op.get("inputs", [])), list(op.get("outputs", []))
        
        arr_in = interpreter.get_tensor(in_ids[0]) if in_ids else None
        arr_w  = interpreter.get_tensor(in_ids[1]) if len(in_ids)>1 else None
        arr_b  = interpreter.get_tensor(in_ids[2]) if len(in_ids)>2 else None
        arr_out= interpreter.get_tensor(out_ids[0]) if out_ids else None

        if op_name in ("CONV_2D", "DEPTHWISE_CONV_2D") and arr_in is not None and arr_out is not None:
            processed_conv_layers += 1
            
            print(f"[*] Checking 1st Layer: OP {op_id} ({op_name}) | Output: {arr_out.shape}")
            
            ifm_shape, ofm_shape = list(arr_in.shape), list(arr_out.shape)
            hyp = infer_conv_hyperparams(ifm_shape, ofm_shape)
            sH, sW = hyp["stride"]; padding = hyp["padding"]
            Hout, Wout, N = ofm_shape[1], ofm_shape[2], ofm_shape[3]
            Cin = arr_in.shape[3]
            
            layout, Kh, Kw = ("HWIO", 1, 1)
            if op_name == "CONV_2D": layout, Kh, Kw = detect_conv_layout_and_kernel(arr_w, Cin, N)
            else: Kh, Kw = arr_w.shape[0], arr_w.shape[1]
            
            log_fname = os.path.join(OUT_DIR, f"mismatch_1st_layer_op{op_id}.txt")
            
            with open(log_fname, "w") as f_log:
                f_log.write(f"MISMATCH LOG FOR LAYER {op_id} ({op_name})\n")
                f_log.write(f"Ref File: {ACC_REF_PATH} (Comparing SUM_XW ONLY)\n")
                
                mismatches_in_layer = 0
                for hh in range(Hout):
                    for ww in range(Wout):
                        for cc in range(N):
                            # 1. Tính toán sum_xw (KHÔNG CỘNG BIAS)
                            calc_val = conv_point_calculate_sum_xw(
                                arr_in, arr_w, hh, ww, cc, (sH,sW), padding, 
                                (op_name=="DEPTHWISE_CONV_2D"), layout, Kh, Kw
                            )
                            
                            # 2. So sánh với hex
                            if len(ref_vals) > 0 and global_ref_idx < len(ref_vals):
                                ref_val = ref_vals[global_ref_idx]
                                line_num = global_ref_idx + 1 # Dòng trong file hex
                                
                                if calc_val != ref_val:
                                    mismatches_in_layer += 1
                                    mismatch_count += 1
                                    
                                    # Log ra console lỗi đầu tiên cho dễ nhìn
                                    if mismatches_in_layer == 1:
                                        print(f"    ❌ Mismatch ĐẦU TIÊN tại dòng {line_num}:")
                                        print(f"       Code tính (sum_xw) = {calc_val}")
                                        print(f"       Hex Ref            = {ref_val}")
                                    
                                    # Log chi tiết vào file
                                    f_log.write(f"Mismatch Line {line_num}: Calc={calc_val} != Ref={ref_val}\n")
                                    
                                    conv_point_trace_debug(
                                        f_log, line_num, arr_in, arr_w, arr_b, hh, ww, cc, (sH,sW), padding,
                                        (op_name=="DEPTHWISE_CONV_2D"), layout, Kh, Kw
                                    )
                                    
                                global_ref_idx += 1
                
                if mismatches_in_layer == 0:
                    print(f"    ✅ Layer {op_id}: Match hoàn toàn với file Hex.")
                else:
                    print(f"    ❌ Layer {op_id}: Có tổng cộng {mismatches_in_layer} lỗi. Kiểm tra file log.")

    if len(ref_vals) > 0:
        print(f"\nKiểm tra hoàn tất. Kết quả chi tiết tại: {os.path.abspath(OUT_DIR)}")