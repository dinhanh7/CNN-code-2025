import tensorflow as tf
import csv
import numpy as np

# CẤU HÌNH
MODEL_PATH = "EfficientNetV2B0_INT8.tflite" 
CSV_OUTPUT = "efficientnet_detailed.csv"

def get_layer_details():
    try:
        # Load TFLite model
        interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
        interpreter.allocate_tensors()
        
        # Lấy danh sách chi tiết các tensor (để tra cứu shape theo index)
        tensor_details = interpreter.get_tensor_details()
        
        # Lấy danh sách các Operations (Nodes) trong graph
        # Lưu ý: _get_ops_details là phương thức nội bộ nhưng rất hữu ích để lấy cấu trúc graph
        try:
            ops_details = interpreter._get_ops_details()
        except AttributeError:
            print("Phiên bản TensorFlow của bạn không hỗ trợ _get_ops_details(). Hãy thử update TF.")
            return

        layers_data = []
        
        print(f"Đang phân tích cấu trúc graph của {MODEL_PATH}...")

        for i, op in enumerate(ops_details):
            op_name = op['op_name'] # Ví dụ: 'CONV_2D', 'DEPTHWISE_CONV_2D', 'ADD'...
            
            # Chỉ quan tâm đến Conv2D và DepthwiseConv2D
            if "CONV_2D" in op_name:
                # Trong TFLite Op:
                # inputs[0] = Input Feature Map (IFM)
                # inputs[1] = Weights (Kernel)
                # inputs[2] = Bias (nếu có)
                # outputs[0] = Output Feature Map (OFM)
                
                input_tensor_index = op['inputs'][0]
                output_tensor_index = op['outputs'][0]
                
                # Tra cứu thông tin tensor từ index
                input_tensor = tensor_details[input_tensor_index]
                output_tensor = tensor_details[output_tensor_index]
                
                # Lấy shape
                input_shape = input_tensor['shape']
                output_shape = output_tensor['shape']
                
                # Lấy tên tensor (thường chứa thông tin layer gốc từ Keras)
                layer_tensor_name = output_tensor['name']

                # Tính số kênh (Channel) - Layout NHWC nên lấy phần tử cuối [-1]
                if_c = input_shape[-1] if len(input_shape) == 4 else 0
                of_c = output_shape[-1] if len(output_shape) == 4 else 0
                
                layers_data.append({
                    "Op Index": i,
                    "Op Type": op_name,
                    "Layer Name (Tensor)": layer_tensor_name,
                    "IFM Shape": str(input_shape),
                    "IFM Channel": if_c,
                    "OFM Shape": str(output_shape),
                    "OFM Channel": of_c
                })

        # Xuất ra CSV
        if layers_data:
            headers = ["Op Index", "Op Type", "Layer Name (Tensor)", "IFM Shape", "IFM Channel", "OFM Shape", "OFM Channel"]
            with open(CSV_OUTPUT, mode='w', newline='', encoding='utf-8') as file:
                writer = csv.DictWriter(file, fieldnames=headers)
                writer.writeheader()
                writer.writerows(layers_data)
            print(f"--> Đã xuất thành công file: {CSV_OUTPUT}")
            print(f"--> Tổng số layer Conv/Depthwise tìm thấy: {len(layers_data)}")
            
            # In thử 5 dòng đầu để kiểm tra
            print("\n--- Preview 5 layers đầu tiên ---")
            for row in layers_data[:5]:
                print(f"{row['Op Type']} | IFM: {row['IFM Shape']} -> OFM: {row['OFM Shape']}")
        else:
            print("Không tìm thấy layer Conv2D nào.")

    except Exception as e:
        print(f"Lỗi: {e}")

if __name__ == "__main__":
    get_layer_details()