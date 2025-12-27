import numpy as np
import tensorflow as tf
import os
import re

# ================= CẤU HÌNH =================
MODEL_PATH = "bnless_int8.tflite"
BASE_OUTPUT_DIR = "hex_export_5_layers"
NUM_LAYERS_TO_EXPORT = 5

# ================= HÀM HỖ TRỢ =================
def save_hex(data, filename, bit_width=8):
    """Lưu data ra file HEX, xử lý bù 2 cho số âm"""
    flatten_data = data.flatten()
    with open(filename, 'w') as f:
        for val in flatten_data:
            val = int(val)
            if bit_width == 8:
                f.write(f"{val & 0xFF:02X}\n")
            elif bit_width == 32:
                f.write(f"{val & 0xFFFFFFFF:08X}\n")

def save_params(filename, name, scale, zp, shape):
    """Lưu thông số Scale, Zero-point và Shape"""
    with open(filename, "a") as f:
        f.write(f"--- {name} ---\n")
        f.write(f"Shape: {shape}\n")
        
        # Scale
        if isinstance(scale, (np.ndarray, list)):
             # Rút gọn nếu list quá dài
            s_str = str(list(scale)) if len(scale) < 10 else str(list(scale)[:5]) + "..."
            f.write(f"Scale: {s_str}\n")
        else:
            f.write(f"Scale: {scale}\n")
            
        # Zero Point
        if isinstance(zp, (np.ndarray, list)):
            z_str = str(list(zp)) if len(zp) < 10 else str(list(zp)[:5]) + "..."
            f.write(f"Zero Point: {z_str}\n")
        else:
            f.write(f"Zero Point: {zp}\n")
        f.write("\n")

def main():
    # 1. Load Model & Allocate
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    tensor_details = interpreter.get_tensor_details()
    
    print(f"--- Đang xử lý model: {MODEL_PATH} ---")
    
    # 2. Tạo Input giả lập và chạy Inference (để có dữ liệu OFM chuẩn)
    input_details = interpreter.get_input_details()[0]
    input_idx = input_details['index']
    
    # Tạo ảnh random (giả lập)
    input_data = np.random.randint(-128, 127, input_details['shape'], dtype=np.int8)
    
    interpreter.set_tensor(input_idx, input_data)
    interpreter.invoke()
    print("Đã chạy inference để lấy dữ liệu kích hoạt (Activations).")

    # 3. Tìm các Tensor là Weight (đại diện cho các Layer)
    # Đặc điểm Weight Conv: 4 chiều, tên thường chứa 'w' hoặc thuộc node Conv
    weight_indices = []
    for i, t in enumerate(tensor_details):
        # Lọc: Phải là 4 chiều (Conv2D) và không phải là tensor thay đổi (RW)
        # Tên thường chứa "Conv2D", "Depthwise"
        if len(t['shape']) == 4 and ("Conv" in t['name'] or "Depthwise" in t['name']):
            # Kiểm tra xem đây có phải là hằng số (Weight) không bằng cách check kích thước buffer
            # (Cách đơn giản hơn: check index < số lượng input/output tensor, nhưng ở đây dùng shape là tạm ổn)
            weight_indices.append(i)

    print(f"Tìm thấy {len(weight_indices)} layers tiềm năng. Sẽ xuất {NUM_LAYERS_TO_EXPORT} layers đầu.")

    # 4. Vòng lặp xuất dữ liệu từng Layer
    # Lưu ý: Ta cần theo dõi luồng dữ liệu. Output layer 0 là Input layer 1.
    
    # Input khởi tạo của Layer 0 chính là Input của Model
    current_input_tensor_idx = input_idx
    
    for i in range(min(NUM_LAYERS_TO_EXPORT, len(weight_indices))):
        w_idx = weight_indices[i]
        layer_dir = os.path.join(BASE_OUTPUT_DIR, f"layer_{i}")
        os.makedirs(layer_dir, exist_ok=True)
        
        print(f"\n>>> Đang xử lý Layer {i}...")
        
        # --- LẤY THÔNG TIN TENSOR ---
        w_info = tensor_details[w_idx]
        w_data = interpreter.get_tensor(w_idx)
        w_scale, w_zp = w_info['quantization']
        
        # --- TÌM BIAS ---
        # Heuristic: Bias thường có shape = [Out_Channels] và nằm gần Weight index
        # Out_channels của Conv2D là shape[0], của Depthwise là shape[3] (hoặc khác tùy format)
        # Thông thường TFLite Weight: [Out, H, W, In]
        num_filters = w_data.shape[0] 
        if "Depthwise" in w_info['name']:
             num_filters = w_data.shape[3] # Depthwise thường là [1, H, W, Out]

        bias_idx = -1
        # Quét xung quanh index weight để tìm bias
        for search_i in range(len(tensor_details)):
            t = tensor_details[search_i]
            if len(t['shape']) == 1 and t['shape'][0] == num_filters:
                # Check tên xem có tương đồng (cùng prefix)
                # Ví dụ: model/conv1/weights vs model/conv1/bias
                common_prefix = os.path.commonprefix([w_info['name'], t['name']])
                if len(common_prefix) > 5: # Đủ dài để tin cậy
                    bias_idx = search_i
                    break
        
        if bias_idx != -1:
            b_info = tensor_details[bias_idx]
            b_data = interpreter.get_tensor(bias_idx)
            # Scale Bias = Scale_Input * Scale_Weight (Tính toán lý thuyết)
            # Ở đây ta lấy scale input từ tensor input hiện tại
            in_info = tensor_details[current_input_tensor_idx]
            in_scale = in_info['quantization'][0]
            # Bias scale tính toán
            # Lưu ý: w_scale có thể là mảng (per-channel), in_scale là số
            b_scale_calc = np.array(w_scale) * in_scale
            b_zp = 0
            print(f"   - Found Bias: {b_info['name']}")
        else:
            print("   - Warning: Bias not found! Using zeros.")
            b_data = np.zeros((num_filters,), dtype=np.int32)
            b_scale_calc = 0
            b_zp = 0

        # --- TÌM OUTPUT (OFM) ---
        # Đây là phần khó nhất nếu không có graph.
        # Ta dùng heuristic: Tensor output của layer thường có kích thước H_out, W_out tính từ H_in, W_in.
        # Hoặc đơn giản: Trong chuỗi Sequential, tensor Input của layer kế tiếp chính là Output layer này.
        # Với layer cuối cùng trong chuỗi 5, ta phải đoán.
        
        # MẸO: Tìm tensor có tên giống Weight nhưng không có chữ "weights"
        # Ví dụ Weight: "model/conv2d/Conv2D_weights" -> Output Node thường tên "model/conv2d/Conv2D"
        # Output Tensor index thường nằm ở output_details của node.
        # Vì khó truy cập node, ta tìm tensor có tên khớp pattern.
        
        ofm_idx = -1
        # Tên cơ sở (bỏ _weights, _bias)
        base_name = w_info['name'].replace("weights", "").replace("Wrapper", "").rstrip("/_")
        
        for search_i, t in enumerate(tensor_details):
            if search_i == w_idx or search_i == bias_idx: continue
            # Tìm tensor có tên chứa base_name và không phải là weight/bias
            if base_name in t['name'] and len(t['shape']) == 4:
                # Kiểm tra shape output có hợp lý (nhỏ hơn hoặc bằng input về không gian)
                ofm_idx = search_i
                break
        
        # Fallback: Nếu không tìm thấy theo tên, giả sử model Sequential,
        # Output tensor là tensor có index lớn hơn w_idx một chút và shape hợp lý.
        
        if ofm_idx != -1:
            ofm_data = interpreter.get_tensor(ofm_idx)
            ofm_info = tensor_details[ofm_idx]
            print(f"   - Found Output: {ofm_info['name']}")
        else:
            print("   - Critical: Could not auto-detect Output tensor. Skipping.")
            continue

        # --- INPUT (IFM) ---
        # Input của layer này là Output của layer trước (hoặc Input model)
        ifm_data = interpreter.get_tensor(current_input_tensor_idx)
        ifm_info = tensor_details[current_input_tensor_idx]

        # ================= GHI FILE =================
        param_file = os.path.join(layer_dir, "params.txt")
        
        # 1. IFM
        save_hex(ifm_data, os.path.join(layer_dir, "ifm.hex"), 8)
        save_params(param_file, "IFM", ifm_info['quantization'][0], ifm_info['quantization'][1], ifm_data.shape)
        
        # 2. WEIGHT
        save_hex(w_data, os.path.join(layer_dir, "weight.hex"), 8)
        save_params(param_file, "WEIGHT", w_scale, w_zp, w_data.shape)
        
        # 3. BIAS
        save_hex(b_data, os.path.join(layer_dir, "bias.hex"), 32)
        save_params(param_file, "BIAS", b_scale_calc, b_zp, b_data.shape)
        
        # 4. OFM
        save_hex(ofm_data, os.path.join(layer_dir, "ofm.hex"), 8)
        save_params(param_file, "OFM", ofm_info['quantization'][0], ofm_info['quantization'][1], ofm_data.shape)

        print(f"   [OK] Đã xuất data vào: {layer_dir}")

        # CẬP NHẬT CHO VÒNG LẶP SAU
        # Output của layer này sẽ là Input của layer tiếp theo
        current_input_tensor_idx = ofm_idx

if __name__ == "__main__":
    main()