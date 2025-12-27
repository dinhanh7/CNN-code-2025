import tensorflow as tf
import csv
import re

def analyze_tflite_bias(tflite_model_path, output_csv_path):
    # 1. Load TFLite Model
    try:
        interpreter = tf.lite.Interpreter(model_path=tflite_model_path)
        interpreter.allocate_tensors()
    except Exception as e:
        print(f"Lỗi không đọc được file tflite: {e}")
        return

    # Lấy thông tin chi tiết tất cả các tensor
    tensor_details = interpreter.get_tensor_details()
    
    # Danh sách để chứa kết quả
    csv_data = []
    
    # Header cho CSV
    header = ['Layer Name', 'Block Name', 'Layer Type', 'Bias Count (Channels)', 'Data Type']
    csv_data.append(header)

    print(f"Đang phân tích: {tflite_model_path}...")

    # 2. Duyệt qua từng tensor để tìm Bias trong MB Blocks
    # Naming convention của EfficientNetV2 thường là: .../blocks/0/EXPAND/conv2d/BiasAdd/...
    for tensor in tensor_details:
        name = tensor['name']
        shape = tensor['shape']
        dtype = tensor['dtype']

        # Điều kiện lọc:
        # 1. Phải là tensor chứa chữ 'bias' (thường là bias vector)
        # 2. Phải thuộc về 'block' (MB Block của EfficientNet)
        # 3. Shape phải là 1 chiều (vector bias)
        if 'bias' in name.lower() and 'block' in name.lower() and len(shape) == 1:
            
            # Phân loại Block (Ví dụ: block1a, block2b...)
            # Regex tìm pattern 'blocks/số/' hoặc 'block...'
            block_match = re.search(r'block[s]?[\/_]?(\w+)', name, re.IGNORECASE)
            block_name = block_match.group(0) if block_match else "Unknown Block"

            # Phân loại Layer Type trong MB Block
            # EfficientNetV2 MBBlock thường có: Expand (Conv 1x1), Depthwise, SqueezeExcite, Project (Conv 1x1)
            layer_type = "Other Conv2D"
            if "expand" in name.lower():
                layer_type = "Expand Conv (1x1)"
            elif "project" in name.lower():
                layer_type = "Project Conv (1x1)"
            elif "depthwise" in name.lower():
                layer_type = "Depthwise Conv"
            elif "se" in name.lower() or "squeeze" in name.lower():
                layer_type = "SE Block (FC/Conv)"

            # Số lượng bias chính là kích thước của vector này (số channels output)
            bias_count = shape[0]

            csv_data.append([name, block_name, layer_type, bias_count, str(dtype)])

    # 3. Xuất ra file CSV
    try:
        with open(output_csv_path, mode='w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerows(csv_data)
        print(f"Xong! Đã xuất file CSV tại: {output_csv_path}")
        print(f"Tìm thấy {len(csv_data)-1} lớp bias trong các MB Block.")
    except Exception as e:
        print(f"Lỗi khi ghi file CSV: {e}")

# --- CHẠY CHƯƠNG TRÌNH ---
tflite_path = 'EfficientNetV2B0_INT8.tflite' # Đường dẫn file model của bạn
csv_path = 'EfficientNetV2B0_Bias_Analysis.csv'

analyze_tflite_bias(tflite_path, csv_path)