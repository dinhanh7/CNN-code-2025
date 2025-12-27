import numpy as np
import tensorflow as tf
import argparse
import math

# =============================================================================
# KHU VỰC CÁC HÀM HỖ TRỢ (HELPER FUNCTIONS)
# =============================================================================

def read_zp_file(filename):
    try:
        with open(filename, "r") as file:
            content = file.read().strip()
            # Lấy chuỗi cuối cùng để tránh lỗi format
            hex_value = content.split()[-1] 
        val = int(hex_value, 16)
        # Xử lý Signed 8-bit
        if val > 0x7F:
            val -= 0x100
        return val
    except Exception as e:
        print(f"Lỗi đọc ZP {filename}: {e}")
        return 0

def read_float_file(filename):
    with open(filename, "r") as file:
        content = file.read().strip()
        val_str = content.split()[-1]
    return float(val_str)

def read_float_array_file(filename):
    with open(filename, "r") as file:
        lines = file.readlines()
    data = []
    for line in lines:
        val_str = line.strip().split()[-1]
        data.append(float(val_str))
    return np.array(data, dtype=np.float64)

def read_bias_file(filename, length):
    with open(filename, "r") as file:
        hex_values = file.readlines()
    data = np.array([int(x.strip(), 16) for x in hex_values], dtype=np.int64)
    for i in range(len(data)):
        if data[i] >= 0x80000000: 
            data[i] -= 0x100000000
    return data.astype(np.int32).reshape((length,))

def read_hex_file_weight(filename, shape):
    with open(filename, "r") as file:
        hex_values = file.readlines()
    data = np.array([int(x.strip(), 16) for x in hex_values], dtype=np.int16)
    for i in range(len(data)):
        if data[i] > 0x7F:
            data[i] -= 0x100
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
    data = np.array([int(x.strip(), 16) for x in hex_values], dtype=np.int32)
    for i in range(len(data)):
        if data[i] > 0x7F:
            data[i] -= 0x100
    H, W, C = shape
    reshaped_data = np.zeros((H, W, C), dtype=np.int32)
    index = 0
    for h in range(H):
        for w in range(W):
            for c in range(C):
                reshaped_data[h, w, c] = data[index]
                index += 1
    return reshaped_data

def write_hex_file(filename, data):
    H, W, C = data.shape
    with open(filename, "w") as file:
        for h in range(H):
            for w in range(W):
                for c in range(C):
                    int_value = int(round(data[h, w, c]))
                    file.write(f"{int_value}\n")

# --- Logic mô phỏng phần cứng ---
def QuantizeMultiplier(double_multiplier):
    if double_multiplier == 0.:
        return 0, 0
    q, shift = math.frexp(double_multiplier)
    q_fixed = int(round(q * (1 << 31)))
    if q_fixed == (1 << 31):
        q_fixed //= 2
        shift += 1
    if shift < -31:
        shift = 0
        q_fixed = 0
    return q_fixed, shift

# =============================================================================
# HÀM XỬ LÝ CHÍNH: REQUANTIZE_32_TO_8
# =============================================================================
def requantize_32_to_8(output_data, weight_data):
    """
    Thực hiện toàn bộ chuỗi xử lý sau Convolution:
    1. Input ZP Correction: Acc_new = Acc - ZP_in * Sum_W
    2. Scaling: Acc_scaled = (Acc_new * M) >> n
    3. Output ZP Addition & Clamping
    """
    print("--- Bắt đầu xử lý Requantize ---")
    
    # --- PHẦN 1: INPUT ZERO POINT CORRECTION ---
    zp_in_file = "hex/ifm_zp.hex"
    zp_in = read_zp_file(zp_in_file)
    
    # Tính tổng weight cho từng filter (axis 0,1,2: H,W,Channel) -> mảng (Filter,)
    sum_w = np.sum(weight_data, axis=(0, 1, 2))
    
    # Tính correction và thực hiện phép trừ
    correction = zp_in * sum_w
    output_data = output_data - correction
    
    print(f"Info: Đã thực hiện trừ ZP input ({zp_in}).")

    # --- PHẦN 2: SCALING & OUTPUT ZP ---
    # Đọc các file tham số
    scale_ifm = read_float_file("hex/ifm_scale.hex")
    scale_ofm = read_float_file("hex/ofm_layer01_scale.hex")
    scale_weights = read_float_array_file("hex/weight_01_scale.hex")
    zp_ofm = read_zp_file("hex/ofm_layer01_zp.hex")
    
    # Chuẩn bị mảng kết quả
    H_out, W_out, C_out = output_data.shape
    output_final = np.zeros((H_out, W_out, C_out), dtype=np.int32)
    
    # Lặp qua từng Filter để áp dụng Scale riêng biệt
    for f in range(C_out):
        # Tính Effective Scale
        effective_scale = (scale_ifm * scale_weights[f]) / scale_ofm
        
        # Tính M và n
        multiplier_m, shift_n = QuantizeMultiplier(effective_scale)
        
        # Lấy dữ liệu của filter f (Accumulator đã trừ bù ZP)
        acc_data = output_data[:, :, f]
        
        # Thực hiện nhân M và dịch n (Logic MultiplyByQuantizedMultiplier)
        total_shift = 31 - shift_n
        round_val = 1 << (total_shift - 1)
        
        # Phép tính 64-bit: (Acc * M + Round) >> Shift
        res_scaled = (acc_data.astype(np.int64) * multiplier_m + round_val) >> total_shift
        
        # Cộng Output Zero Point
        res_final = res_scaled + zp_ofm
        
        # Clip về [-128, 127]
        res_final = np.clip(res_final, -128, 127)
        
        # Gán vào mảng kết quả
        output_final[:, :, f] = res_final.astype(np.int32)

    print("Info: Đã hoàn tất Requantize (Scale -> Shift -> Add ZP_out -> Clip).")
    return output_final

# =============================================================================
# MAIN FUNCTION
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ifm_height", type=int, required=True)
    parser.add_argument("--ifm_width", type=int, required=True)
    parser.add_argument("--ifm_channel", type=int, required=True)
    parser.add_argument("--weight_filter", type=int, required=True)
    parser.add_argument("--padding1", type=int, default=1)
    parser.add_argument("--stride1", type=int, default=1)
    args = parser.parse_args()

    # Tính kích thước OFM
    output_feature_height = (args.ifm_height - 3 + 2 * args.padding1) // args.stride1 + 1
    output_feature_width = (args.ifm_width - 3 + 2 * args.padding1) // args.stride1 + 1
    output_feature_channel = args.weight_filter

    # File paths
    input_file = "hex/ifm.hex"
    weight_file = "hex/weight_01.hex"
    output_file = "hex/ofm_layer01.hex"
    bias_file = "hex/bias_01.hex"

    # Đọc dữ liệu
    input_data = read_hex_file(input_file, (args.ifm_height, args.ifm_width, args.ifm_channel))
    weight_data_flat = read_hex_file_weight(weight_file, (3, 3, args.ifm_channel, args.weight_filter))
    weight_data = weight_data_flat.reshape(3, 3, args.ifm_channel, args.weight_filter)
    bias_data = read_bias_file(bias_file, args.weight_filter).astype(np.float32)

    # Padding setting
    tf_padding = "same" if args.padding1 > 0 else "valid"

    # Tạo mô hình TensorFlow
    input_layer = tf.keras.layers.Input(shape=(args.ifm_height, args.ifm_width, args.ifm_channel))
    conv_layer = tf.keras.layers.Conv2D(filters=args.weight_filter,
                                        kernel_size=(3, 3),
                                        strides=(args.stride1, args.stride1),
                                        padding=tf_padding,
                                        activation=None)(input_layer)
    model = tf.keras.Model(inputs=input_layer, outputs=conv_layer)
    model.layers[1].set_weights([weight_data.astype(np.float32), bias_data])

    # 1. Dự đoán (Tính Accumulator = Sum_XW + Bias)
    print("Đang chạy model predict...")
    output_data = model.predict(input_data.reshape(1, args.ifm_height, args.ifm_width, args.ifm_channel).astype(np.float32))
    output_data = output_data.reshape(output_feature_height, output_feature_width, output_feature_channel)
    
    # 2. Requantize (Input Correction -> Scale -> Output Correction)
    # Lưu ý: Cần truyền weight_data để tính correction sum_w
    output_data = requantize_32_to_8(output_data, weight_data)

    # 3. Ghi kết quả
    write_hex_file(output_file, output_data)
    print(f"Kết quả cuối cùng đã được ghi vào {output_file}")