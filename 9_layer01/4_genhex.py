import numpy as np
import tensorflow as tf
import os

# Tên file model
MODEL_PATH = "bnless_int8.tflite"

# Tạo thư mục hex nếu chưa có
if not os.path.exists("hex"):
    os.makedirs("hex")

# Tên các file đầu ra
FILE_IFM = "hex/ifm.hex"
FILE_WEIGHT = "hex/weight_01.hex"
FILE_BIAS = "hex/bias_01.hex"
FILE_OFM_REF = "hex/ofm_ref.hex"       # Output TFLite (đã Quantize ra 8-bit)
FILE_OFM_ACCUM = "hex/ofm_accum.hex"   # Output Accumulator (32-bit)

# === CÁC HÀM HỖ TRỢ GHI HEX ===

def int_to_hex_8bit(val):
    val = int(val)
    return f"{val & 0xFF:02X}"

def int_to_hex_32bit(val):
    val = int(val)
    return f"{val & 0xFFFFFFFF:08X}"

def save_hex_file_8bit(filename, data_flat):
    with open(filename, 'w') as f:
        for val in data_flat:
            f.write(int_to_hex_8bit(val) + '\n')
    print(f"-> Đã ghi: {filename}")

def save_hex_file_32bit(filename, data_flat):
    with open(filename, 'w') as f:
        for val in data_flat:
            f.write(int_to_hex_32bit(val) + '\n')
    print(f"-> Đã ghi: {filename}")

# === HÀM LƯU GIỐNG GEN_TF_LAYER_01.PY ===
def save_accum_file_like_layer01(filename, data_hwc):
    """
    Ghi file Accumulator theo đúng quy luật của gen_tf_layer_01.py
    Order: Channel (ngoài cùng) -> Hàng -> Cột
    Format: 32-bit Hex
    """
    H, W, C = data_hwc.shape
    count = 0
    with open(filename, 'w') as f:
        for c in range(C):          # Loop Channel trước (để khớp với gen_tf_layer_01)
            for h in range(H):
                for w in range(W):
                    val = int(round(data_hwc[h, w, c]))
                    # Mask 32-bit và format 8 ký tự Hex
                    hex_val = val & 0xFFFFFFFF
                    f.write(f"{hex_val:08X}\n")
                    count += 1
    print(f"-> Đã ghi: {filename} ({count} dòng - 32bit - Format chuẩn Layer01)")

# === HÀM TÍNH CONVOLUTION THỦ CÔNG (MÔ PHỎNG PHẦN CỨNG) ===
def manual_convolution_3x3(input_data, weights, bias):
    """
    input_data: [1, H, W, Cin] (int8)
    weights:    [Cout, 3, 3, Cin] (int8) - Lấy từ TFLite
    bias:       [Cout] (int32)
    padding:    SAME (giả sử stride=1)
    
    Returns:    Output [H, W, Cout] (int32)
    """
    input_sq = np.squeeze(input_data) # [H, W, Cin]
    H, W, Cin = input_sq.shape
    Cout = weights.shape[0]
    
    # 1. Padding thủ công (Zero padding = 1 cho kernel 3x3)
    # Pad chiều H và W, không pad chiều C
    padded_input = np.pad(input_sq, ((1, 1), (1, 1), (0, 0)), mode='constant', constant_values=0)
    
    # Khởi tạo Output Accumulator (Int32)
    output_accum = np.zeros((H, W, Cout), dtype=np.int32)
    
    print(f"   [Manual Conv] Start Calculation: Input={H}x{W}x{Cin}, Cout={Cout}")
    
    # 2. Vòng lặp tính toán (Mô phỏng quét cửa sổ)
    # Lưu ý: Phần cứng thực tế sẽ tính song song, đây là mô phỏng logic
    for out_c in range(Cout):           # Với mỗi Output Channel (Filter)
        w_kernel = weights[out_c]       # Kernel tương ứng: [3, 3, Cin]
        b_val = bias[out_c]             # Bias tương ứng
        
        for h in range(H):              # Quét dọc
            for w in range(W):          # Quét ngang
                # Cắt vùng Input 3x3 tương ứng (do đã padding nên index từ h đến h+3)
                region = padded_input[h : h+3, w : w+3, :] 
                
                # Tính tổng tích (MAC)
                # int8 * int8 -> int32 accumulator
                mac_sum = np.sum(region.astype(np.int32) * w_kernel.astype(np.int32))
                
                # Cộng Bias
                output_accum[h, w, out_c] = mac_sum + b_val
                
    return output_accum

# === MAIN PROCESS ===

def main():
    print("--- BẮT ĐẦU XỬ LÝ GENHEX (MANUAL MODE) ---")

    # 1. Load Model
    try:
        interpreter = tf.lite.Interpreter(model_path=MODEL_PATH, experimental_preserve_all_tensors=True)
        interpreter.allocate_tensors()
    except Exception as e:
        print(f"Lỗi khi load model: {e}")
        return

    # Lấy thông tin input
    input_details = interpreter.get_input_details()
    input_idx = input_details[0]['index']
    input_shape = input_details[0]['shape'] # [1, H, W, C]
    print(f"Input Shape: {input_shape}")

    # 2. Tạo và Ghi IFM (Random) -> INT8
    input_data = np.random.randint(-128, 127, input_shape, dtype=np.int8)
    save_hex_file_8bit(FILE_IFM, input_data.flatten())

    # 3. Chạy Inference (để lấy Reference Output cuối cùng)
    interpreter.set_tensor(input_idx, input_data)
    interpreter.invoke()

    # 4. TRÍCH XUẤT WEIGHT VÀ BIAS
    in_channels = input_shape[3]
    all_tensors = interpreter.get_tensor_details()
    weight_idx = -1
    
    # Tìm Weight Index (3x3 conv)
    for tensor in all_tensors:
        shape = tensor['shape']
        if len(shape) == 4 and shape[3] == in_channels and shape[1] == 3 and shape[2] == 3:
            weight_idx = tensor['index']
            print(f"--> Found Weight Index: {weight_idx}, Shape: {shape}")
            break
            
    if weight_idx == -1: return

    # Lấy Weight: [Cout, 3, 3, Cin]
    weights_tflite = interpreter.get_tensor(weight_idx)
    # Lưu Weight (Flatten để ghi file)
    # Lưu ý: Phần cứng đọc weight theo thứ tự nào thì phải flatten theo thứ tự đó.
    # Code này đang flatten mặc định (Row-major của Numpy array).
    save_hex_file_8bit(FILE_WEIGHT, weights_tflite.flatten())

    # Tìm Bias Index
    bias_idx = -1
    target_op = None
    for op in interpreter._get_ops_details():
        if weight_idx in op['inputs']:
            target_op = op
            if len(op['inputs']) >= 3:
                bias_idx = op['inputs'][2]
            break
            
    if bias_idx == -1: return

    # Lấy Bias: [Cout]
    biases_tflite = interpreter.get_tensor(bias_idx)
    save_hex_file_32bit(FILE_BIAS, biases_tflite.flatten())

    # =========================================================================
    # BƯỚC 5: TÍNH TOÁN ACCUMULATOR HOÀN TOÀN THỦ CÔNG
    # =========================================================================
    print("\n--- Đang tính toán Manual Convolution (Accumulator) ---")
    
    # Gọi hàm tính toán thủ công bằng Numpy
    accum_hwc = manual_convolution_3x3(input_data, weights_tflite, biases_tflite)
    
    print(f"Accumulator Shape: {accum_hwc.shape} (H, W, C)")

    # Ghi file theo đúng định dạng yêu cầu
    save_accum_file_like_layer01(FILE_OFM_ACCUM, accum_hwc)
    # =========================================================================

    # Ghi file OFM Reference (Kết quả cuối cùng từ TFLite - 8 bit)
    if target_op:
        ofm_idx = target_op['outputs'][0]
        ofm_data = interpreter.get_tensor(ofm_idx)
        # ofm_data shape [1, H, W, C] -> lấy [H, W, C]
        # Tuy nhiên TFLite output thường là NHWC
        save_hex_file_8bit(FILE_OFM_REF, ofm_data.flatten())

    print("\n=== HOÀN TẤT ===")

if __name__ == "__main__":
    main()