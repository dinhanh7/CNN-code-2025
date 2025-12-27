import os
import numpy as np
import tensorflow as tf

# ================= CONFIG =================
MODEL_PATH = "bnless_int8.tflite"
OUT_DIR = "layer01_params_precision"
os.makedirs(OUT_DIR, exist_ok=True)

# ================= HELPER FUNCTIONS =================
def get_quant_params(tensor_detail):
    """Trích xuất scale và zeropoint từ tensor details."""
    qp = tensor_detail['quantization_parameters']
    
    # Lấy scales (list float)
    scales = qp['scales']
    if scales is None or len(scales) == 0:
        # Fallback nếu không có trong qp, thử lấy từ quantization tuple
        s, z = tensor_detail.get('quantization', (0.0, 0))
        scales = [s]
        zps = [z]
    else:
        scales = np.array(scales, dtype=np.float64).flatten() # Dùng float64 để giữ độ chính xác cao nhất
        zps = np.array(qp['zero_points'], dtype=np.int32).flatten()
    
    return scales, zps

def save_txt(filename, data, fmt):
    """Lưu mảng dữ liệu ra file txt, mỗi số 1 dòng."""
    filepath = os.path.join(OUT_DIR, filename)
    arr = np.array(data).flatten()
    np.savetxt(filepath, arr, fmt=fmt)
    print(f"✅ Đã lưu: {filepath} (Format: {fmt})")

# ================= MAIN LOGIC =================
if not os.path.exists(MODEL_PATH):
    print(f"❌ Không tìm thấy file model: {MODEL_PATH}")
    exit()

print(f"[*] Đang load model: {MODEL_PATH}")
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

tensor_details = interpreter.get_tensor_details()
ops = interpreter._get_ops_details()

# Tìm Conv2D đầu tiên
target_op = None
for i, op in enumerate(ops):
    if op['op_name'] == 'CONV_2D':
        print(f"[*] Tìm thấy CONV_2D đầu tiên tại Op Index: {i}")
        target_op = op
        break

if target_op is None:
    print("❌ Không tìm thấy layer CONV_2D nào trong model.")
    exit()

# Lấy index tensor
idx_ifm = target_op['inputs'][0]
idx_w   = target_op['inputs'][1]
idx_b   = target_op['inputs'][2]
idx_ofm = target_op['outputs'][0]

td_ifm = tensor_details[idx_ifm]
td_w   = tensor_details[idx_w]
td_b   = tensor_details[idx_b]
td_ofm = tensor_details[idx_ofm]

# --- 1. XỬ LÝ IFM (Input) ---
ifm_scales, ifm_zps = get_quant_params(td_ifm)
# Scale: 20 số sau dấu phẩy
save_txt("ifm_scale.txt", ifm_scales, fmt='%.16f')
# Zeropoint: Số nguyên
save_txt("ifm_zeropoint.txt", ifm_zps, fmt='%d')

# --- 2. XỬ LÝ OFM (Output) ---
ofm_scales, ofm_zps = get_quant_params(td_ofm)
save_txt("ofm_layer01_scale.txt", ofm_scales, fmt='%.16f')
save_txt("ofm_layer01_zeropoint.txt", ofm_zps, fmt='%d')

# --- 3. XỬ LÝ WEIGHTS ---
w_scales, w_zps = get_quant_params(td_w)
save_txt("weight_01_scale.txt", w_scales, fmt='%.16f')
save_txt("weight_01_zeropoint.txt", w_zps, fmt='%d')

# --- 4. XỬ LÝ BIAS ---
# Tính Bias Scale = IFM_Scale * Weight_Scale (dùng float64)
ifm_scale_scalar = ifm_scales[0]
bias_scales = ifm_scale_scalar * w_scales 

# Bias Zeropoint luôn bằng 0
num_channels = len(w_scales)
bias_zps = np.zeros(num_channels, dtype=np.int32)

save_txt("bias_01_scale.txt", bias_scales, fmt='%.16f')
save_txt("bias_01_zeropoint.txt", bias_zps, fmt='%d')

print("\n🎉 Hoàn tất! File được lưu tại thư mục:", os.path.abspath(OUT_DIR))