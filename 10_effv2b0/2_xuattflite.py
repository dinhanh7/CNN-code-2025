import tensorflow as tf
import numpy as np

# 1. Khởi tạo mô hình EfficientNetV2B0
# Lưu ý: include_preprocessing=True là mặc định, mô hình nhận input [0, 255]
model = tf.keras.applications.EfficientNetV2B0(
    include_top=True,
    weights='imagenet',
    input_shape=(224, 224, 3), # Kích thước chuẩn của B0
    classes=1000,
    classifier_activation='softmax',
    include_preprocessing=True 
)

# 2. Tạo Representative Dataset (Quan trọng)
# Hàm này cung cấp dữ liệu mẫu để TFLite tính toán thang đo (scale) cho INT8.
# Trong thực tế, bạn NÊN dùng khoảng 100-500 ảnh thực tế từ bộ dữ liệu của bạn.
# Ở đây mình dùng random dữ liệu giả lập để code có thể chạy được ngay.

def representative_data_gen():
    for _ in range(100):
        # Tạo ảnh ngẫu nhiên giả lập input (batch_size=1, height, width, channels)
        # EfficientNetV2 với include_preprocessing=True mong đợi giá trị pixel [0, 255]
        data = np.random.uniform(0, 255, size=(1, 224, 224, 3)).astype(np.float32)
        yield [data]

# 3. Thiết lập TFLite Converter
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Bật tối ưu hóa (Optimizations)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# Thiết lập Representative Dataset
converter.representative_dataset = representative_data_gen

# Đảm bảo mô hình chỉ sử dụng các phép toán INT8
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]

# (Tùy chọn) Ép kiểu Input/Output về số nguyên nếu phần cứng yêu cầu (VD: Edge TPU, MCU)
# Nếu không thiết lập dòng này, Input/Output vẫn có thể là Float32 dù bên trong là Int8
converter.inference_input_type = tf.uint8 # Hoặc tf.int8
converter.inference_output_type = tf.uint8 # Hoặc tf.int8

# 4. Thực hiện chuyển đổi
print("Đang chuyển đổi mô hình... Vui lòng đợi.")
tflite_model_quant = converter.convert()

# 5. Lưu mô hình ra file
output_path = 'EfficientNetV2B0_INT8.tflite'
with open(output_path, 'wb') as f:
    f.write(tflite_model_quant)

print(f"Đã lưu mô hình thành công tại: {output_path}")
print(f"Kích thước file: {len(tflite_model_quant) / 1024 / 1024:.2f} MB")