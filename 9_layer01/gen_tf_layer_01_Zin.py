import numpy as np
import tensorflow as tf
import argparse
import math

# BIAS_FRAC_BIT = 7

# --- [BỔ SUNG 1] Hàm đọc giá trị ZP từ file ---
def read_zp_file(filename):
    try:
        with open(filename, "r") as file:
            # Đọc toàn bộ nội dung, ví dụ: "F2"
            content = file.read().strip()
            # Lấy chuỗi cuối cùng (F2) để tránh các ký tự thừa
            hex_value = content.split()[-1] 
            
        val = int(hex_value, 16)
        
        # Xử lý số âm 8-bit (nếu > 127 thì trừ 256)
        # Ví dụ: F2 (242) -> -14
        if val > 0x7F:
            val -= 0x100
        return val
    except Exception as e:
        print(f"Cảnh báo: Không đọc được file {filename}, dùng ZP=0. Lỗi: {e}")
        return 0
    
# Hàm đọc dữ liệu từ file HEX với thứ tự hàng → cột → channel → filter
def read_bias_file(filename, length):
    with open(filename, "r") as file:
        hex_values = file.readlines()
    
    # 1. Đọc dữ liệu Hex (Python tự hiểu 0xFF...F là số dương lớn)
    # Chúng ta dùng int(x, 16) sẽ ra số dương unsigned nếu x >= 0x80000000
    data = np.array([int(x.strip(), 16) for x in hex_values], dtype=np.int64)

    # 2. Xử lý số âm (Signed 32-bit conversion)
    # Nếu giá trị >= 2^31 (0x80000000), tức là số âm trong hệ bù 2 32-bit
    for i in range(len(data)):
        if data[i] >= 0x80000000: 
            data[i] -= 0x100000000  # Trừ đi 2^32 để về số âm

    # 3. Ép kiểu về đúng int32 để đưa vào Model
    data = data.astype(np.int32)

    # LƯU Ý QUAN TRỌNG: 
    # Đã XÓA đoạn: data[j] = data[j] * (1 << BIAS_FRAC_BIT)
    # Bias là số nguyên cộng trực tiếp vào accumulator, không cần shift.

    return data.reshape((length,))
# def read_bias_file(filename, length):
#     with open(filename, "r") as file:
#         hex_values = file.readlines()
    
#     # Chuyển đổi từ HEX thành số nguyên 8-bit có dấu
#     data = np.array([int(x.strip(), 16) for x in hex_values], dtype=np.int16)

#     # Đảm bảo dữ liệu trong phạm vi số nguyên có dấu 8-bit
#     for i in range(len(data)):
#         if data[i] > 0x7F:  # Nếu giá trị > 127, chuyển thành số âm
#             data[i] -= 0x100  # 0x100 là 256, nên ta trừ đi để có giá trị âm
            
#     for j in range(len(data)):
#         data[j] = data[j] * (1 << BIAS_FRAC_BIT)
        
#     return data.reshape((length,))
def read_hex_file_weight(filename, shape):
    with open(filename, "r") as file:
        hex_values = file.readlines()
    
    # Chuyển đổi từ HEX thành số nguyên 8-bit có dấu
    data = np.array([int(x.strip(), 16) for x in hex_values], dtype=np.int16)

    # Đảm bảo dữ liệu trong phạm vi số nguyên có dấu 8-bit
    for i in range(len(data)):
        if data[i] > 0x7F:  # Nếu giá trị > 127, chuyển thành số âm
            data[i] -= 0x100  # 0x100 là 256, nên ta trừ đi để có giá trị âm

    H, W, C, F = shape
    reshaped_data = np.zeros((H, W, C, F), dtype=np.int16)
    index = 0
    for f in range(F):
        for h in range(H):
            for w in range(W):
                for c in range(C):
                    reshaped_data[h, w, c, f] = data[index]
                    index += 1
    return reshaped_data

def read_hex_file(filename, shape):
    with open(filename, "r") as file:
        hex_values = file.readlines()
    
    # Chuyển đổi từ HEX thành số nguyên 8-bit có dấu
    data = np.array([int(x.strip(), 16) for x in hex_values], dtype=np.int32)

    # Đảm bảo dữ liệu trong phạm vi số nguyên có dấu 8-bit
    # Nếu giá trị lớn hơn 127, chúng ta sẽ chuyển thành số âm
    for i in range(len(data)):
        if data[i] > 0x7F:  # Nếu giá trị > 127, chuyển thành số âm
            data[i] -= 0x100  # 0x100 là 256, nên ta trừ đi để có giá trị âm
    H, W, C = shape
    reshaped_data = np.zeros((H, W, C), dtype=np.int32)
    index = 0
    for h in range(H):
        for w in range(W):
            for c in range(C):
                reshaped_data[h, w, c] = data[index]

                index += 1

    return reshaped_data

# Hàm ghi dữ liệu ra file HEX
# Sửa trong gen_tf_layer_01.py
# Sửa trong gen_tf_layer_01.py
def write_hex_file(filename, data):
    H, W, C = data.shape
    with open(filename, "w") as file:
        for h in range(H):          # Loop Channel trước (để khớp với genhex.py)
            for w in range(W):
                for c in range(C):
                    int_value = int(round(data[h, w, c]))
                    
                    # SỬA LẠI: Mask 32-bit và format 8 ký tự
                    hex_value = int_value & 0xFFFFFFFF 
                    file.write(f"{int_value}\n")
                    # file.write(f"{hex_value:08X}\n")

# def write_hex_file(filename, data):
#     H, W, C = data.shape
#     with open(filename, "w") as file:
#         for c in range(C):
#             for h in range(H):
#                 for w in range(W):
#                     int_value = int(round(data[h, w, c]))
#                     # Sửa ở đây: Mask 0xFF và format 02X cho chuẩn 8-bit
#                     hex_value = int_value & 0xFF 
#                     file.write(f"{hex_value:02X}\n")
# def write_hex_file(filename, data):
#     H, W, C = data.shape
#     with open(filename, "w") as file:
#         for c in range(C):
#             for h in range(H):
#                 for w in range(W):
#                     int_value = int(round(data[h, w, c]))
#                     hex_value = int_value & 0xFFFF
#                     file.write(f"{hex_value:04X}\n")

# === Main ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ifm_height", type=int, required=True)
    parser.add_argument("--ifm_width", type=int, required=True)
    parser.add_argument("--ifm_channel", type=int, required=True)
    parser.add_argument("--weight_filter", type=int, required=True)
    parser.add_argument("--padding1", type=int, default=1)  # Padding P
    parser.add_argument("--stride1", type=int, default=1)   # Stride S
    args = parser.parse_args()

    # Tính kích thước OFM với padding và stride
    output_feature_height = (args.ifm_height - 3 + 2 * args.padding1) // args.stride1 + 1
    output_feature_width = (args.ifm_width - 3 + 2 * args.padding1) // args.stride1 + 1
    output_feature_channel = args.weight_filter

    # File paths cố định
    #input_file = "hex/input_out.hex"
    input_file = "hex/ifm.hex"
    #weight_file = "hex/weight_hex_out.txt"
    weight_file = "hex/weight_01.hex"
    output_file = "hex/ofm_layer01.hex"
    bias_file = "hex/bias_01.hex"

    
    # Đọc dữ liệu
    input_data = read_hex_file(input_file, (args.ifm_height, args.ifm_width, args.ifm_channel))
    weight_data_flat = read_hex_file_weight(weight_file, (3, 3, args.ifm_channel, args.weight_filter))
    weight_data = weight_data_flat.reshape(3, 3, args.ifm_channel, args.weight_filter)
    bias_data = read_bias_file(bias_file, args.weight_filter).astype(np.float32)
    bias_data_1 = np.zeros(args.weight_filter, dtype=np.float32)

    # Xác định padding cho TensorFlow layer
    tf_padding = "same" if args.padding1 > 0 else "valid"

    # Tạo mô hình
    input_layer = tf.keras.layers.Input(shape=(args.ifm_height, args.ifm_width, args.ifm_channel))
    conv_layer = tf.keras.layers.Conv2D(filters=args.weight_filter,
                                        kernel_size=(3, 3),
                                        strides=(args.stride1, args.stride1),
                                        padding=tf_padding,
                                        activation=None)(input_layer)
    model = tf.keras.Model(inputs=input_layer, outputs=conv_layer)
    model.layers[1].set_weights([weight_data.astype(np.float32), bias_data])
    # model.layers[1].set_weights([weight_data.astype(np.float32), bias_data_1])

    # Dự đoán và reshape
    output_data = model.predict(input_data.reshape(1, args.ifm_height, args.ifm_width, args.ifm_channel).astype(np.float32))
    output_data = output_data.reshape(output_feature_height, output_feature_width, output_feature_channel)
    # output_data = requantize_32_to_8(output_data)
    # output_data = swish(output_data).numpy()
    
    
    # 1. Đọc giá trị zp_in
    # Lưu ý: Đảm bảo file ifm_zp.hex nằm đúng thư mục hoặc sửa đường dẫn cho đúng
    zp_file = "hex/ifm_zp.hex" 
    zp_in = read_zp_file(zp_file)
    print(f"Info: ZP input = {zp_in}")
    # 2. Tính tổng trọng số (Sum Weight) cho từng Filter
    # weight_data có shape (H=3, W=3, Channel, Filter)
    # Ta cộng gộp 3 chiều đầu (0, 1, 2) để ra mảng (Filter,) chứa tổng weight của từng filter
    sum_w = np.sum(weight_data, axis=(0, 1, 2))
    
    # 3. Tính lượng bù (Correction) = zp_in * sum_w
    # Kết quả 'correction' là một mảng có số phần tử bằng số Filter (args.weight_filter)
    correction = zp_in * sum_w
    
    # 4. Trừ bù vào kết quả Output (Thực hiện cho TOÀN BỘ Layer)
    # Numpy Broadcasting sẽ tự động lấy từng pixel tại Filter i trừ đi correction[i]
    output_data = output_data - correction
    # Ghi kết quả
    write_hex_file(output_file, output_data)
    print(f"Kết quả đã được ghi vào {output_file}")
