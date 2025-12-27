import numpy as np
import tensorflow as tf
import os

# === CẤU HÌNH ===
MODEL_PATH = "bnless_int8.tflite"  # Tên file model của bạn
OUTPUT_DIR = "hex"                 # Thư mục chứa file hex output
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Hàm ghi file HEX cho IFM (int8)
# Logic khớp với read_hex_file: H -> W -> C
def export_ifm_hex(filename, tensor_data):
    # tensor_data shape gốc: (1, H, W, C) hoặc (H, W, C)
    data = tensor_data.flatten() # Flatten mặc định là Row-major (C thay đổi nhanh nhất -> W -> H)
    
    print(f"[*] Exporting IFM to {filename}...")
    print(f"    Shape: {tensor_data.shape} -> Flatten size: {data.size}")
    
    with open(filename, "w") as f:
        for val in data:
            # Mask 0xFF để chuyển số âm thành hex 2 ký tự (ví dụ -1 -> FF)
            f.write(f"{int(val) & 0xFF:02X}\n")

# Hàm ghi file HEX cho Weight (int8)
# Logic khớp với read_hex_file_weight: F -> H -> W -> C
# Layout TFLite gốc là (F, H, W, C) -> Flatten trực tiếp là đúng thứ tự.
def export_weight_hex(filename, tensor_data):
    # tensor_data shape: (F, H, W, C)
    data = tensor_data.flatten()
    
    print(f"[*] Exporting WEIGHT to {filename}...")
    print(f"    Shape: {tensor_data.shape} -> Flatten size: {data.size}")
    
    with open(filename, "w") as f:
        for val in data:
            f.write(f"{int(val) & 0xFF:02X}\n")

# Hàm ghi file HEX cho Bias (int32)
# Logic khớp với read_bias_file: 32-bit hex
def export_bias_hex(filename, tensor_data):
    # tensor_data shape: (F,)
    data = tensor_data.flatten()
    
    print(f"[*] Exporting BIAS to {filename}...")
    print(f"    Shape: {tensor_data.shape} -> Flatten size: {data.size}")
    
    with open(filename, "w") as f:
        for val in data:
            # Mask 0xFFFFFFFF cho số 32-bit (ví dụ -1 -> FFFFFFFF)
            f.write(f"{int(val) & 0xFFFFFFFF:08X}\n")

# === MAIN PROCESS ===
def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Lỗi: Không tìm thấy file {MODEL_PATH}")
        return

    # 1. Load TFLite Model
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    
    # 2. Setup Input giả lập (để có dữ liệu IFM hợp lệ)
    input_details = interpreter.get_input_details()[0]
    input_index = input_details['index']
    input_shape = input_details['shape']
    
    # Tạo input ngẫu nhiên (hoặc thay bằng input cố định của bạn nếu cần)
    # Vì là int8 model, input thường là int8 [-128, 127]
    dummy_input = np.random.randint(-128, 127, size=input_shape, dtype=np.int8)
    interpreter.set_tensor(input_index, dummy_input)
    
    # Chạy inference một lần để lan truyền dữ liệu vào các tensor
    interpreter.invoke()
    
    # 3. Tìm Layer Conv2D ĐẦU TIÊN
    ops = interpreter._get_ops_details()
    target_op = None
    
    for op in ops:
        if op['op_name'] == 'CONV_2D':
            target_op = op
            break
            
    if target_op is None:
        print("Không tìm thấy layer CONV_2D nào trong model!")
        return

    print(f"Found First CONV_2D Layer: Index {target_op['index']}")
    
    # 4. Lấy Tensor Data
    # inputs[0] = IFM, inputs[1] = Weight, inputs[2] = Bias
    input_tensor_idx = target_op['inputs'][0]
    weight_tensor_idx = target_op['inputs'][1]
    bias_tensor_idx = target_op['inputs'][2]
    
    # Lấy dữ liệu thực tế từ interpreter
    ifm_data = interpreter.get_tensor(input_tensor_idx)
    weight_data = interpreter.get_tensor(weight_tensor_idx)
    bias_data = interpreter.get_tensor(bias_tensor_idx)
    
    # Lưu ý: Weight và Bias là hằng số (read-only), IFM phụ thuộc vào input set bên trên
    
    # 5. Xuất File
    export_ifm_hex(os.path.join(OUTPUT_DIR, "ifm.hex"), ifm_data)
    export_weight_hex(os.path.join(OUTPUT_DIR, "weight_01.hex"), weight_data)
    export_bias_hex(os.path.join(OUTPUT_DIR, "bias_01.hex"), bias_data)
    
    print("\n=== DONE ===")
    print(f"IFM Shape: {ifm_data.shape} (Batch, H, W, C)")
    print(f"Weight Shape: {weight_data.shape} (Out, H, W, In)")
    print(f"Bias Shape: {bias_data.shape} (Out,)")

if __name__ == "__main__":
    main()