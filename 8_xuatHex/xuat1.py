import numpy as np
import tensorflow as tf
import os

# ================= CẤU HÌNH =================
MODEL_PATH = "bnless_int8.tflite"
OUTPUT_DIR = "hex_data_layer1"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def float_to_hex(x):
    return hex(struct.unpack('<I', struct.pack('<f', x))[0])

def save_hex(data, filename, bit_width=8):
    """
    Lưu numpy array ra file hex. 
    Hỗ trợ xử lý số âm bù 2 (Two's Complement).
    """
    flatten_data = data.flatten()
    with open(filename, 'w') as f:
        for val in flatten_data:
            val = int(val)
            if bit_width == 8:
                hex_val = val & 0xFF
                f.write(f"{hex_val:02X}\n") # 2 ký tự (VD: FF)
            elif bit_width == 32:
                hex_val = val & 0xFFFFFFFF
                f.write(f"{hex_val:08X}\n") # 8 ký tự (VD: FFFFFF01)

def save_quant_params(filename, name, scale, zp):
    """Lưu tham số lượng tử hóa ra file text dễ đọc"""
    with open(filename, "a") as f:
        f.write(f"--- {name} ---\n")
        
        # Xử lý Scale (có thể là mảng hoặc số đơn)
        if isinstance(scale, (np.ndarray, list)):
            f.write(f"Scale (per-channel/array): {list(scale)}\n")
        else:
            f.write(f"Scale: {scale}\n")
            
        # Xử lý Zero-point
        if isinstance(zp, (np.ndarray, list)):
            f.write(f"Zero Point: {list(zp)}\n")
        else:
            f.write(f"Zero Point: {zp}\n")
        f.write("\n")

def main():
    # 1. Load Model
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    
    # Lấy chi tiết các tensor
    tensor_details = interpreter.get_tensor_details()
    
    # 2. Tìm lớp Conv2D đầu tiên
    # Logic: Tìm tensor Weight (4 chiều) có tên chứa "Conv2D"
    conv_idx = -1
    for i, t in enumerate(tensor_details):
        if "Conv2D" in t['name'] and len(t['shape']) == 4:
            conv_idx = i
            break
            
    if conv_idx == -1:
        print("Lỗi: Không tìm thấy lớp Conv2D nào!")
        return

    print(f"Đã tìm thấy Weight Tensor index: {conv_idx}")
    print(f"Tên layer: {tensor_details[conv_idx]['name']}")

    # Xác định index của các thành phần liên quan
    # Lưu ý: tensor_details chỉ là danh sách phẳng. Để biết chính xác Input/Output của node Conv2D
    # ta nên duyệt node. Tuy nhiên, với TFLite flat, ta dùng heuristic:
    # Weight là tensor tìm được. Bias thường đi kèm. Input là tensor đầu vào của model (cho layer 1).
    
    # === A. INPUT (IFM) ===
    input_details = interpreter.get_input_details()[0]
    input_idx = input_details['index']
    input_shape = input_details['shape']
    
    # Tạo dữ liệu giả lập (hoặc load ảnh thật nếu có)
    # Random từ -128 đến 127
    ifm_data = np.random.randint(-128, 127, input_shape, dtype=np.int8)
    
    # Lấy Quantization info
    ifm_scale, ifm_zp = input_details['quantization']
    
    # === B. WEIGHT ===
    weight_info = tensor_details[conv_idx]
    weight_data = interpreter.get_tensor(conv_idx) # Shape [Out, H, W, In]
    w_scale = weight_info['quantization'][0] # List (per-channel)
    w_zp = weight_info['quantization'][1]    # List (thường là 0)

    # === C. BIAS ===
    # Tìm bias: Thường là tensor 1 chiều, kích thước bằng số Filter (Out Channel)
    # và index thường nằm ngay sau Weight hoặc gần đó.
    bias_idx = -1
    num_filters = weight_data.shape[0]
    
    for i, t in enumerate(tensor_details):
        if len(t['shape']) == 1 and t['shape'][0] == num_filters:
             # Kiểm tra tên có khớp pattern không
             w_name_core = weight_info['name'].replace("/weights", "").replace("Conv2D", "")
             if w_name_core in t['name']:
                 bias_idx = i
                 break
    
    if bias_idx != -1:
        bias_data = interpreter.get_tensor(bias_idx) # Int32
        # Bias không lưu scale trong file, Scale Bias = Scale_Input * Scale_Weight
        # Ta sẽ tính toán scale bias lý thuyết để xuất ra
        b_scale_calculated = ifm_scale * np.array(w_scale)
        b_zp = 0 # Bias int32 thường luôn có ZP = 0
    else:
        print("Cảnh báo: Không tìm thấy Bias, tạo Bias = 0")
        bias_data = np.zeros((num_filters,), dtype=np.int32)
        b_scale_calculated = 0
        b_zp = 0

    # === D. OUTPUT (OFM) ===
    # Chạy model để lấy output chuẩn
    interpreter.set_tensor(input_idx, ifm_data)
    interpreter.invoke()
    
    # Để lấy Output của Layer Conv đầu tiên, ta cần tìm tensor output của nó.
    # Cách đơn giản nhất cho layer đầu: Tìm tensor có Input là Output của Conv.
    # Nhưng để chính xác, ta cần biết index output node. 
    # Mẹo: Với Conv2D layer đầu, output tensor thường có index > bias_idx một chút.
    # Hoặc ta dò theo kích thước output mong muốn.
    
    # Tính kích thước output lý thuyết
    H_out = int((input_shape[1] - weight_data.shape[1])/1 + 1) # Giả sử stride 1, valid padding
    # Cần check padding/stride của bạn. Ở đây lấy tensor output của model (nếu model chỉ có 1 layer)
    # Nếu model nhiều layer, việc lấy output giữa chừng hơi phức tạp trong Python API chuẩn.
    # Tạm thời code này lấy Output Details (giả sử bạn test model cắt sẵn hoặc lấy output cuối).
    
    output_details = interpreter.get_output_details()[0]
    ofm_data = interpreter.get_tensor(output_details['index'])
    ofm_scale, ofm_zp = output_details['quantization']

    # ================= XUẤT FILE HEX & TXT =================
    print(f"\nĐang xuất dữ liệu vào thư mục: {OUTPUT_DIR}/ ...")

    # 1. IFM
    save_hex(ifm_data, f"{OUTPUT_DIR}/ifm.hex", 8)
    save_quant_params(f"{OUTPUT_DIR}/quant_params.txt", "IFM (Input)", ifm_scale, ifm_zp)

    # 2. WEIGHT
    save_hex(weight_data, f"{OUTPUT_DIR}/weight.hex", 8)
    save_quant_params(f"{OUTPUT_DIR}/quant_params.txt", "WEIGHT", w_scale, w_zp)

    # 3. BIAS (Lưu ý: Bias là 32-bit)
    save_hex(bias_data, f"{OUTPUT_DIR}/bias.hex", 32)
    save_quant_params(f"{OUTPUT_DIR}/quant_params.txt", "BIAS", b_scale_calculated, b_zp)

    # 4. OFM (Output chuẩn)
    save_hex(ofm_data, f"{OUTPUT_DIR}/ofm_ref.hex", 8)
    save_quant_params(f"{OUTPUT_DIR}/quant_params.txt", "OFM (Output)", ofm_scale, ofm_zp)

    print("Hoàn tất! Kiểm tra thư mục 'hex_data_layer1'.")

if __name__ == "__main__":
    main()