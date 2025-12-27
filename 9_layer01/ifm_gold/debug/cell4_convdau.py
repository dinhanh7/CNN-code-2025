import os, numpy as np, tensorflow as tf

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
# File TFLite cần kiểm tra
CANDIDATES = [
    "bnless_int8.tflite",
    "model.tflite", 
]

TFLITE_PATH = None
for p in CANDIDATES:
    if os.path.exists(p):
        TFLITE_PATH = p
        break

# ĐƯỜNG DẪN FILE THAM CHIẾU (ACC REF)
ACC_REF_PATH = "acc_ref.txt" 

# Thư mục chứa kết quả debug
OUT_DIR = "./debug_mismatch_output"
os.makedirs(OUT_DIR, exist_ok=True)

# Input Source
INPUT_SOURCE  = "fixed"    # "zeros" | "fixed" | "file"
INPUT_SHAPE   = (1, 224, 224, 3)

# ==============================================================================
# 2. HELPER FUNCTIONS
# ==============================================================================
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

# def broadcast_param(list_or_none, N, default_val):
#     if not list_or_none: return np.full((N,), default_val)
#     arr = np.array(list_or_none)
#     return np.resize(arr, N) if arr.size != N else arr
def broadcast_param(list_or_none, N, default_val):
    # Kiểm tra None rõ ràng thay vì dùng 'if not'
    if list_or_none is None:
        return np.full((N,), default_val)
    
    # Chuyển sang numpy array trước
    arr = np.array(list_or_none)
    
    # Kiểm tra size sau khi đã là array
    if arr.size == 0:
        return np.full((N,), default_val)
        
    # Resize nếu kích thước không khớp
    if arr.size != N:
        arr = np.resize(arr, N)
        
    return arr

# ==============================================================================
# 3. CORE LOGIC: CALC ACC (RAW) & TRACE DEBUG
# ==============================================================================

# --- Hàm 1: Tính ACC nhanh (chỉ trả về giá trị int64) ---
def conv_point_acc_raw(ifm, w, b, h_out, w_out, co, stride, padding, zp_in, zp_w, depthwise, layout, Kh, Kw):
    H, W = ifm.shape[1], ifm.shape[2]
    sH, sW = stride
    if padding == "SAME":
        pad_h = max(((H + sH - 1)//sH - 1)*sH + Kh - H, 0)
        pad_w = max(((W + sW - 1)//sW - 1)*sW + Kw - W, 0)
        pad_top, pad_left = pad_h // 2, pad_w // 2
    else: pad_top = pad_left = 0

    zpw_c = int(zp_w[co]) if np.ndim(zp_w) != 0 else int(zp_w)
    h_start = h_out * sH - pad_top
    w_start = w_out * sW - pad_left
    
    # Xác định vùng giao nhau (intersection) giữa kernel và ảnh để tránh check biên trong loop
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
        # Standard Conv
        if h_k_s < h_k_e and w_k_s < w_k_e:
            sub_x = ifm[0, h_start+h_k_s:h_start+h_k_e, w_start+w_k_s:w_start+w_k_e, :].astype(np.int64)
            if layout == "OHWI": sub_w = w[co, h_k_s:h_k_e, w_k_s:w_k_e, :].astype(np.int64)
            else: sub_w = w[h_k_s:h_k_e, w_k_s:w_k_e, :, co].astype(np.int64)
            sum_xw, sum_x, sum_w = np.sum(sub_x * sub_w), np.sum(sub_x), np.sum(sub_w)
        K = Kh * Kw * ifm.shape[3]

    acc64 = sum_xw - np.int64(zp_in)*sum_w - np.int64(zpw_c)*sum_x + np.int64(K)*np.int64(zp_in)*np.int64(zpw_c)
    if b is not None: acc64 += np.int64(int(b[co]))
    return acc64

# --- Hàm 2: Trace Debug Chi Tiết (Chỉ gọi khi Mismatch) ---
def conv_point_trace_debug(flog, line_idx, ifm, w, b, h_out, w_out, co, stride, padding, zp_in, zp_w, depthwise, layout, Kh, Kw):
    H, W, Cin = ifm.shape[1], ifm.shape[2], ifm.shape[3]
    sH, sW = stride
    if padding == "SAME":
        pad_h = max(((H + sH - 1)//sH - 1)*sH + Kh - H, 0)
        pad_w = max(((W + sW - 1)//sW - 1)*sW + Kw - W, 0)
        pad_top, pad_left = pad_h // 2, pad_w // 2
    else: pad_top = pad_left = 0

    zpw_c = int(zp_w[co]) if np.ndim(zp_w) != 0 else int(zp_w)
    
    flog.write(f"\n=======================================================\n")
    flog.write(f"!!! MISMATCH FOUND AT LINE {line_idx} !!!\n")
    flog.write(f"--- DEBUG ACC for (h={h_out}, w={w_out}, ch={co}) ---\n")
    
    sum_xw = np.int64(0); sum_x = np.int64(0); sum_w = np.int64(0)

    # In chi tiết từng phép nhân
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
    flog.write(f"=======================================================\n")
    return acc64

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
    
    # --- LOAD REFERENCE ACC FILE ---
    ref_accs = []
    if os.path.exists(ACC_REF_PATH):
        print(f"[*] Reading Reference: {ACC_REF_PATH}")
        with open(ACC_REF_PATH, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    # Chuyển đổi sang số (hỗ trợ cả float nếu file chứa float, sau đó về int)
                    try: ref_accs.append(int(float(line)))
                    except: pass
        print(f"    -> Đã đọc {len(ref_accs)} giá trị từ acc_ref.txt")
    else:
        print(f"⚠️ Warning: Không tìm thấy file {ACC_REF_PATH}. Sẽ bỏ qua bước so sánh.")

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
        # Giả sử file fixed_input_uint8.npy đã tồn tại
        real = np.load(os.path.join(OUT_DIR, "fixed_input_uint8.npy")).astype(np.float32)
    
    # Save input used
    np.save(os.path.join(OUT_DIR, "input_used.npy"), real)
    
    # Quantize input if needed
    if in_det["dtype"] == np.int8:
        sc, zp = in_det["quantization"]
        interpreter.set_tensor(in_det["index"], np.round(real/sc + zp).clip(-128,127).astype(np.int8))
    else: interpreter.set_tensor(in_det["index"], real)
    
    interpreter.invoke()
    
    # --- PROCESS LAYERS ---
    tensor_by_idx = {t["index"]: t for t in interpreter.get_tensor_details()}
    ops = interpreter._get_ops_details()

    # Biến toàn cục để duyệt qua file acc_ref
    global_ref_idx = 0 
    mismatch_count = 0

    for op_id, op in enumerate(ops):
        op_name = op.get("op_name", "UNKNOWN")
        in_ids, out_ids = list(op.get("inputs", [])), list(op.get("outputs", []))
        
        arr_in = interpreter.get_tensor(in_ids[0]) if in_ids else None
        arr_w  = interpreter.get_tensor(in_ids[1]) if len(in_ids)>1 else None
        arr_b  = interpreter.get_tensor(in_ids[2]) if len(in_ids)>2 else None
        arr_out= interpreter.get_tensor(out_ids[0]) if out_ids else None

        # Chỉ xử lý Conv/Depthwise
        if op_name in ("CONV_2D", "DEPTHWISE_CONV_2D") and arr_in is not None and arr_out is not None:
            
            # Nếu đã hết dữ liệu ref thì dừng so sánh
            if len(ref_accs) > 0 and global_ref_idx >= len(ref_accs):
                print(f"Warning: Đã duyệt hết file acc_ref ({len(ref_accs)} dòng) nhưng model vẫn còn layer.")
            
            print(f"[*] Processing OP {op_id}: {op_name} | Output Shape: {arr_out.shape}")
            
            # Lấy thông số lượng tử hóa
            td_in = tensor_by_idx[in_ids[0]]; td_w = tensor_by_idx[in_ids[1]]; td_out = tensor_by_idx[out_ids[0]]
            qi, qw, qo = qparams_of(td_in), qparams_of(td_w), qparams_of(td_out)
            
            ifm_shape, ofm_shape = list(arr_in.shape), list(arr_out.shape)
            hyp = infer_conv_hyperparams(ifm_shape, ofm_shape)
            sH, sW = hyp["stride"]; padding = hyp["padding"]
            Hout, Wout, N = ofm_shape[1], ofm_shape[2], ofm_shape[3]
            Cin = arr_in.shape[3]
            
            layout, Kh, Kw = ("HWIO", 1, 1)
            if op_name == "CONV_2D": layout, Kh, Kw = detect_conv_layout_and_kernel(arr_w, Cin, N)
            else: Kh, Kw = arr_w.shape[0], arr_w.shape[1]
            
            zp_in_val = qi["zp_tuple"] if qi else 0
            zp_w_vec = broadcast_param(qw["zero_points"] if qw else [0], N, 0)
            
            # File log mismatch riêng cho Op này
            log_fname = os.path.join(OUT_DIR, f"mismatch_log_op{op_id}_{op_name}.txt")
            
            with open(log_fname, "w") as f_log:
                f_log.write(f"MISMATCH LOG FOR {op_name}\n")
                f_log.write(f"Ref File: {ACC_REF_PATH}\n")
                
                # --- LOOP SO SÁNH ---
                # Duyệt tuần tự H -> W -> C (phải khớp thứ tự đã dump ra file acc_ref)
                mismatches_in_layer = 0
                for hh in range(Hout):
                    for ww in range(Wout):
                        for cc in range(N):
                            # 1. Tính toán ACC (Raw)
                            calc_val = conv_point_acc_raw(
                                arr_in, arr_w, arr_b, hh, ww, cc, (sH,sW), padding, 
                                zp_in_val, zp_w_vec, (op_name=="DEPTHWISE_CONV_2D"), layout, Kh, Kw
                            )
                            
                            # 2. Lấy giá trị Ref
                            if len(ref_accs) > 0 and global_ref_idx < len(ref_accs):
                                ref_val = ref_accs[global_ref_idx]
                                line_num = global_ref_idx + 1 # Line trong file txt bắt đầu từ 1
                                
                                # 3. So sánh
                                if calc_val != ref_val:
                                    mismatches_in_layer += 1
                                    mismatch_count += 1
                                    
                                    print(f"    --> Mismatch tại Line {line_num}: Calc={calc_val} vs Ref={ref_val}")
                                    
                                    # 4. In DEBUG TRACE vào file log
                                    f_log.write(f"\n[Mismatch #{mismatch_count}] Line {line_num}: Calc={calc_val} != Ref={ref_val}\n")
                                    conv_point_trace_debug(
                                        f_log, line_num, arr_in, arr_w, arr_b, hh, ww, cc, (sH,sW), padding,
                                        zp_in_val, zp_w_vec, (op_name=="DEPTHWISE_CONV_2D"), layout, Kh, Kw
                                    )
                                    
                                global_ref_idx += 1
                            else:
                                # Nếu không có ref file hoặc hết ref file, chỉ tính toán (hoặc break tùy ý)
                                pass
                
                if mismatches_in_layer == 0:
                    f_log.write("\nExcellent! No mismatches found in this layer.\n")
                    print(f"    ✅ Layer {op_id}: Match hoàn toàn (checked {Hout*Wout*N} values).")
                else:
                    print(f"    ❌ Layer {op_id}: Phát hiện {mismatches_in_layer} lỗi khác biệt! Xem file log.")

    if len(ref_accs) > 0 and mismatch_count == 0:
        print("\n🎉 SUCCESS: Tất cả các giá trị Acc tính được đều khớp với acc_ref.txt!")
    elif len(ref_accs) > 0:
        print(f"\n⚠️ FOUND MISMATCHES: Tổng cộng có {mismatch_count} giá trị khác nhau.")
        print(f"Xem chi tiết tại thư mục: {os.path.abspath(OUT_DIR)}")