import numpy as np
import tensorflow as tf
import argparse
import math
# ===== Fixed-point constants (Q10.6 & Q2.6) ==================
FRAC_BITS      = 14
SCALE          = 1 << FRAC_BITS          # 64

C3_Q106        = tf.constant(3  * SCALE, dtype=tf.int32)   #  +3  -> 192
REL6_Q106      = tf.constant(6  * SCALE, dtype=tf.int32)   #   6  -> 384

INV6_Q26       = tf.constant(11, dtype=tf.int32)           # 11/64 ≈ 1/6
INV6_FRAC_BITS = 6
ROUND_BIAS     = 1 << (INV6_FRAC_BITS - 1)                 # 32

INT16_MIN, INT16_MAX = -32768, 32767
# Các tham số cho Q5.3
FRAC_BITS_53 = 6               # 3 bit phần lẻ cho Q5.3
SCALE_53     = 1 << FRAC_BITS_53  # 8

INT8_MIN, INT8_MAX = -128, 127  # Dải giá trị cho Q5.3
BIAS_FRAC_BIT = 7
# =============================================================

def _saturating_rounding_doubling_high_mul(a_int32, m_int32):
    a64 = a_int32.astype(np.int64)
    m64 = np.int64(m_int32)
    prod = a64 * m64
    result = (prod + (1 << 30)) >> 31
    result = np.clip(result, np.iinfo(np.int32).min, np.iinfo(np.int32).max)
    return result.astype(np.int32)

def _rounding_divide_by_pot(x_int32, shift):
    if shift == 0:
        return x_int32
    return (x_int32 + (1 << (shift - 1))) >> shift

def requantize_int32_to_int8(acc_int32, quantized_multiplier, right_shift, output_zero_point=0):
    y = _saturating_rounding_doubling_high_mul(acc_int32.astype(np.int32), np.int32(quantized_multiplier))
    y = _rounding_divide_by_pot(y, int(right_shift))
    y = y.astype(np.int32) + int(output_zero_point)
    y = np.clip(y, INT8_MIN, INT8_MAX).astype(np.int8)
    return y

# --- Hàm hậu-xử lý cắm-thẳng vào sau predict ---
# Placeholder tham số: thay sau
_RQ_M      = np.int32(1593835520)  # ~0.742 * 2^31 (ví dụ)
_RQ_N      = 7                     # dịch phải 7 bit (ví dụ)
_RQ_ZP     = 0                     # zero-point output (ví dụ)
_ACC_SCALE = 128                   # quy float32 -> acc32 tạm thời: acc = round(float * 128)

def post_requantize_per_tensor(ofm_f32):
    """
    ofm_f32: np.ndarray float32 [H, W, C]
    Trả về: np.ndarray int8 [H, W, C]
    Quy ước: acc32_stub = round(ofm_f32 * _ACC_SCALE)
    """
    acc32_stub = np.round(ofm_f32 * _ACC_SCALE).astype(np.int32)
    ofm_i8 = requantize_int32_to_int8(acc32_stub, _RQ_M, _RQ_N, _RQ_ZP)
    return ofm_i8
# =======================================================================

# Hàm đọc dữ liệu từ file HEX với thứ tự hàng → cột → channel → filter
def read_bias_file(filename, length):
    with open(filename, "r") as file:
        hex_values = file.readlines()
    
    # Chuyển đổi từ HEX thành số nguyên 8-bit có dấu
    data = np.array([int(x.strip(), 16) for x in hex_values], dtype=np.int16)

    # Đảm bảo dữ liệu trong phạm vi số nguyên có dấu 8-bit
    for i in range(len(data)):
        if data[i] > 0x7F:  # Nếu giá trị > 127, chuyển thành số âm
            data[i] -= 0x100  # 0x100 là 256, nên ta trừ đi để có giá trị âm
            
    for j in range(len(data)):
        data[j] = data[j] * (1 << BIAS_FRAC_BIT)
        
    return data.reshape((length,))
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
def write_hex_file(filename, data):
    H, W, C = data.shape
    with open(filename, "w") as file:
        for c in range(C):
            for h in range(H):
                for w in range(W):
                    int_value = int(round(data[h, w, c]))
                    hex_value = int_value & 0xFFFF
                    file.write(f"{hex_value:04X}\n")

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
    #input_file = "../Fused-Block-CNN/address/golden_full_fused/hex/input_out.hex"
    input_file = "../Fused-Block-CNN/address/golden_full_fused/hex/ifm.hex"

    #weight_file = "../Fused-Block-CNN/address/golden_full_fused/hex/weight_hex_out.txt"
    weight_file = "../Fused-Block-CNN/address/golden_full_fused/hex/weight_01.hex"

    output_file = "../Fused-Block-CNN/address/golden_full_fused/hex/ofm_layer01.hex"
    bias_file = "../Fused-Block-CNN/address/golden_full_fused/hex/bias_01.hex"

    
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
    #output_data = post_requantize_per_tensor(output_data)
    output_data = hswish_q53(output_data).numpy()

    # Ghi kết quả
    write_hex_file(output_file, output_data)
    print(f"Kết quả đã được ghi vào {output_file}")
