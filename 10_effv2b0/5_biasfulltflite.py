import tensorflow as tf
import csv
import numpy as np

# CẤU HÌNH
MODEL_PATH = "EfficientNetV2B0_INT8.tflite" # Tên file model của bạn
CSV_OUTPUT = "efficientnet_channels.csv"

def get_layer_channels():
    try:
        # Load TFLite model
        interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
        interpreter.allocate_tensors()
        
        # Lấy chi tiết tất cả các tensors
        tensor_details = interpreter.get_tensor_details()
        
        layers_data = []
        
        print(f"Đang phân tích {MODEL_PATH}...")

        for tensor in tensor_details:
            name = tensor['name']
            shape = tensor['shape']
            
            # LOGIC LỌC LAYER:
            # 1. TFLite chuẩn dùng layout NHWC (Batch, Height, Width, Channels).
            # 2. Các tensor activation (output của layer) thường có Batch size = 1 (hoặc ? trong Netron).
            # 3. Các tensor Weight (trọng số) thường có Channel Out ở dimension đầu tiên.
            # 4. Lọc theo tên có chứa "Conv2D" hoặc "Depthwise".
            
            # Chỉ lấy các tensor 4 chiều (Feature Maps) và batch dimension là 1 (để loại bỏ Weights)
            if len(shape) == 4 and shape[0] == 1:
                layer_type = "Unknown"
                if "DepthwiseConv2D" in name or "depthwise" in name.lower():
                    layer_type = "DepthwiseConv2D"
                elif "Conv2D" in name or "conv2d" in name.lower():
                    layer_type = "Conv2D"
                
                # Nếu tìm thấy keywords của Conv/Depthwise trong tên tensor
                if layer_type != "Unknown":
                    # Trong TFLite (NHWC), kênh C luôn là dimension cuối cùng [-1]
                    output_c = shape[-1]
                    
                    # Lưu vào danh sách
                    layers_data.append({
                        "Layer Name": name,
                        "Type": layer_type,
                        "Output Channel (C)": output_c,
                        "Full Shape": str(shape)
                    })

        # Xuất ra CSV
        if layers_data:
            with open(CSV_OUTPUT, mode='w', newline='', encoding='utf-8') as file:
                writer = csv.DictWriter(file, fieldnames=["Layer Name", "Type", "Output Channel (C)", "Full Shape"])
                writer.writeheader()
                writer.writerows(layers_data)
            print(f"--> Đã xuất thành công file: {CSV_OUTPUT}")
            print(f"--> Tổng số layer tìm thấy: {len(layers_data)}")
        else:
            print("Không tìm thấy layer nào thỏa mãn điều kiện.")

    except Exception as e:
        print(f"Lỗi: {e}")
        print("Đảm bảo bạn đã cài tensorflow: pip install tensorflow")

if __name__ == "__main__":
    get_layer_channels()