import tensorflow as tf
import csv
import re

def export_bias_info_to_csv(filename="efficientnet_bias_info.csv"):
    # 1. Load model (không cần weights để check shape)
    print("Đang tải model EfficientNetV2B0...")
    model = tf.keras.applications.EfficientNetV2B0(
        include_top=False, 
        weights=None,
        input_shape=(224, 224, 3)
    )

    # 2. Định nghĩa header cho CSV
    header = [
        "Layer_Name",           # Tên layer
        "Block_Name",           # Tên khối (ví dụ: block1a)
        "Layer_Type",           # Conv2D hay Depthwise
        "Kernel_Size",          # Kích thước kernel (3x3, 1x1...)
        "Input_Channels",       # Số kênh đầu vào
        "Output_Channels",      # Số kênh đầu ra
        "Use_Bias_Flag",        # Trong code có bật use_bias=True không?
        "Explicit_Bias_Count",  # Số lượng bias thực tế trong code (Keras)
        "Hardware_Bias_Count"   # Số lượng bias cần cho Inference (sau khi Fuse BN)
    ]

    print(f"Đang phân tích và ghi vào file '{filename}'...")
    
    with open(filename, mode='w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(header)

        for layer in model.layers:
            # Chỉ quan tâm đến các lớp Convolution
            if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
                
                # --- Trích xuất thông tin ---
                layer_type = layer.__class__.__name__
                
                # Lấy tên Block (dựa trên regex: block[số][chữ])
                # Ví dụ: block2a_expand_conv -> block2a
                match = re.search(r"(block\w+)", layer.name)
                block_name = match.group(1) if match else "Stem/Head"

                # Shape
                # Input shape: (Batch, H, W, Channel) -> Lấy index -1 là Channel
                in_channels = layer.input.shape[-1]
                out_channels = layer.output.shape[-1]
                
                # Kernel
                kernel = layer.kernel_size if hasattr(layer, 'kernel_size') else "N/A"

                # --- Phân tích Bias ---
                use_bias = layer.use_bias
                
                # 1. Bias tường minh (Explicit): Có sẵn trong định nghĩa layer
                explicit_bias_count = out_channels if use_bias else 0
                
                # 2. Bias phần cứng (Hardware): 
                # Nếu deploy inference, BN sẽ gộp vào Conv, tạo ra bias cho mỗi channel output.
                # Do đó, số lượng bias luôn bằng số Output Channels.
                hardware_bias_count = out_channels

                # Ghi dòng dữ liệu
                row = [
                    layer.name,
                    block_name,
                    layer_type,
                    kernel,
                    in_channels,
                    out_channels,
                    use_bias,
                    explicit_bias_count,
                    hardware_bias_count
                ]
                writer.writerow(row)

    print(">>> Hoàn tất! File csv đã được tạo.")

# Chạy hàm
if __name__ == "__main__":
    export_bias_info_to_csv()