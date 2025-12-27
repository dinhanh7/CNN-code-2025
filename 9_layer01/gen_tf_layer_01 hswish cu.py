import numpy as np
import tensorflow as tf
import argparse
import math

# BIAS_FRAC_BIT = 7
# --- BẮT ĐẦU ĐOẠN BỔ SUNG CÁC HÀM XỬ LÝ SCALE ---

# Hàm đọc file chứa 1 số thực (Scale của IFM, OFM)
def read_float_file(filename):
    with open(filename, "r") as file:
        content = file.read().strip()
        # Lấy phần tử cuối cùng nếu file có dạng "0.69..."
        val_str = content.split()[-1]
    return float(val_str)

# Hàm đọc file chứa nhiều số thực (Scale của Weight)
def read_float_array_file(filename):
    with open(filename, "r") as file:
        lines = file.readlines()
    # Lọc và lấy số thực từ mỗi dòng
    data = []
    for line in lines:
        val_str = line.strip().split()[-1]
        data.append(float(val_str))
    return np.array(data, dtype=np.float64)

# Mô phỏng chính xác hàm QuantizeMultiplier trong genMn.cpp
def QuantizeMultiplier(double_multiplier):
    if double_multiplier == 0.:
        return 0, 0
    
    # math.frexp trả về (mantissa, exponent) tương tự std::frexp
    q, shift = math.frexp(double_multiplier)
    
    # q_fixed = round(q * 2^31)
    q_fixed = int(round(q * (1 << 31)))
    
    if q_fixed == (1 << 31):
        q_fixed //= 2
        shift += 1
        
    if shift < -31:
        shift = 0
        q_fixed = 0
        
    return q_fixed, shift

# Mô phỏng chính xác hàm MultiplyByQuantizedMultiplier trong genMn.cpp
def MultiplyByQuantizedMultiplier(x, quantized_multiplier, shift):
    # x: int32, quantized_multiplier: int32, shift: int
    
    total_shift = 31 - shift
    
    # Tính round: 1 << (total_shift - 1)
    round_val = 1 << (total_shift - 1)
    
    # Thực hiện nhân 64-bit: result = x * multiplier + round
    result = x * quantized_multiplier + round_val
    
    # Dịch phải
    result = result >> total_shift
    
    # Trong Python số nguyên tự mở rộng, nhưng ta cần mô phỏng int32 nếu cần
    # Tuy nhiên kết quả phép này thường được dùng để cộng ZP rồi clip
    return result

# --- KẾT THÚC ĐOẠN BỔ SUNG ---

# --- [BỔ SUNG 1] Hàm đọc giá trị ZP từ file ---
def read_zp_file(filename):
    try:
        with open(filename, "r") as file:
            # Đọc toàn bộ nội dung, ví dụ: "F2"
            content = file.read().strip()
            # Lấy chuỗi cuối cùng (F2) để tránh các ký tự thừa
            val_str = content.split()[-1]
            
        val = int(val_str)
        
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
        # hex_values = file.readlines()
        lines = file.readlines()    
    # 1. Đọc dữ liệu Hex (Python tự hiểu 0xFF...F là số dương lớn)
    # Chúng ta dùng int(x, 16) sẽ ra số dương unsigned nếu x >= 0x80000000
    # data = np.array([int(x.strip(), 16) for x in hex_values], dtype=np.int64)
    data = np.array([int(x.strip()) for x in lines], dtype=np.int64)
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
        # hex_values = file.readlines()
        lines = file.readlines()    
    # Chuyển đổi từ HEX thành số nguyên 8-bit có dấu
    # data = np.array([int(x.strip(), 16) for x in hex_values], dtype=np.int16)
    data = np.array([int(x.strip()) for x in lines], dtype=np.int16)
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
        # hex_values = file.readlines()
        lines = file.readlines()    
    # Chuyển đổi từ HEX thành số nguyên 8-bit có dấu
    # data = np.array([int(x.strip(), 16) for x in hex_values], dtype=np.int32)
    data = np.array([int(x.strip()) for x in lines], dtype=np.int32)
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

    scale_ifm = read_float_file("hex/ifm_scale.hex")
    scale_ofm = read_float_file("hex/ofm_layer01_scale.hex")
    scale_weights = read_float_array_file("hex/weight_01_scale.hex")
    zp_ofm = read_zp_file("hex/ofm_layer01_zp.hex")

    print(f"Info: IFM Scale: {scale_ifm}")
    print(f"Info: OFM Scale: {scale_ofm}")
    print(f"Info: OFM ZP: {zp_ofm}")
    
    # 2. Chuẩn bị mảng chứa kết quả 8-bit
    H_out, W_out, C_out = output_data.shape
    output_final = np.zeros((H_out, W_out, C_out), dtype=np.int32)
    # 3. Thực hiện vòng lặp Requantize cho từng Filter (Channel)
    # Vì mỗi Filter có weight_scale khác nhau -> M và n khác nhau
    for f in range(C_out):
        # a. Tính Effective Scale: (S_in * S_w) / S_out
        effective_scale = (scale_ifm * scale_weights[f]) / scale_ofm
        
        # b. Tính M (quantized_multiplier) và n (shift) từ C++ logic
        multiplier_m, shift_n = QuantizeMultiplier(effective_scale)
        
        # In debug cho filter đầu tiên
        if f == 0:
            print(f"Debug Filter 0: Eff_Scale={effective_scale}, M={multiplier_m}, n={shift_n}")

        # c. Lấy dữ liệu của filter f (đã trừ bù ZP ở bước trước)
        acc_data = output_data[:, :, f]
        
        # d. Áp dụng MultiplyByQuantizedMultiplier (vectorized)
        # Python xử lý số lớn tự động nên ta có thể viết code tương tự logic C++
        total_shift = 31 - shift_n
        round_val = 1 << (total_shift - 1)
        
        # result = (acc * M + round) >> total_shift
        # Lưu ý: acc_data là mảng numpy int32/int64
        res_scaled = (acc_data.astype(np.int64) * multiplier_m + round_val) >> total_shift
        
        # e. Cộng ZP Output
        res_final = res_scaled + zp_ofm
        
        # f. Clip về khoảng 8-bit Signed [-128, 127]
        res_final = np.clip(res_final, -128, 127)
        
        # g. Lưu vào mảng kết quả
        output_final[:, :, f] = res_final.astype(np.int32)

    # ======================================================
    # Ghi kết quả
    write_hex_file(output_file, output_final)
    # write_hex_file(output_file, output_data)
    print(f"Kết quả đã được ghi vào {output_file}")

    
    # 2. XỬ LÝ HARD SWISH (Tích hợp từ test_hs.py)
    # ======================================================
    print("\n--- Bắt đầu xử lý Hard Swish ---")
    
    # --- A. Thiết lập thông số Input cho Hard Swish ---
    # Input của HS chính là Output của Conv vừa tính (output_final)
    # Scale/ZP input của HS chính là Scale/ZP output của Conv
    hs_input_data = output_final 
    sx = scale_ofm  # Lấy từ biến đã đọc ở trên (hex/ofm_layer01_scale.hex)
    zx = zp_ofm     # Lấy từ biến đã đọc ở trên (hex/ofm_layer01_zp.hex)
    
    # --- B. Đọc thông số Output mong muốn cho Hard Swish ---
    # Bạn cần đảm bảo 2 file này tồn tại (tương tự test_hs.py)
    hs_ofm_scale_file = "hex/ofm_hs_scale.hex"
    hs_ofm_zp_file = "hex/ofm_hs_zp.hex"
    hs_output_file = "hex/ofm_hs.hex"

    try:
        sy = read_float_file(hs_ofm_scale_file)
        zy = read_zp_file(hs_ofm_zp_file)
    except Exception as e:
        print(f"Lỗi: Không đọc được file scale/zp cho Hard Swish output ({e}). Dùng mặc định.")
        sy = 1.0
        zy = 0

    print(f"Hard Swish Params: Sx={sx}, Zx={zx} -> Sy={sy}, Zy={zy}")

    # --- C. Tính toán các hằng số Quantization (Pre-computation) ---
    # Công thức: 
    # Scale 0: Sx / Sy
    # Scale 1: Sx / (2 * Sy)
    # Scale 2: Sx^2 / (6 * Sy)
    
    scale_0 = sx / sy
    scale_1 = sx / (2 * sy)
    scale_2 = (sx * sx) / (6 * sy)
    
    # Sử dụng hàm QuantizeMultiplier có sẵn trong file này
    m0, n0 = QuantizeMultiplier(scale_0)
    m1, n1 = QuantizeMultiplier(scale_1)
    m2, n2 = QuantizeMultiplier(scale_2)
    
    # Tính ngưỡng (Thresholds)
    half_width = 3.0 / sx
    t_lo = int(math.floor(zx - half_width))
    t_hi = int(math.ceil(zx + half_width))
    
    print(f"Thresholds: t_lo={t_lo}, t_hi={t_hi}")

    # --- D. Vòng lặp xử lý dữ liệu (Element-wise) ---
    # Làm phẳng mảng để duyệt cho dễ (giống logic test_hs.py)
    flat_input = hs_input_data.flatten()
    flat_output = []
    
    for X in flat_input:
        # Tính v = X - Zx
        v = int(X) - zx 
        
        Y_val = 0
        
        if int(X) <= t_lo:
            # Case 1: X <= t_lo -> Y = Zy
            Y_val = zy
            
        elif int(X) >= t_hi:
            # Case 2: X >= t_hi -> Y = Zy + Round(Scale(v, M0, n0))
            scaled_v = MultiplyByQuantizedMultiplier(v, m0, n0)
            Y_val = zy + scaled_v
            
        else:
            # Case 3: t_lo < X < t_hi -> Hard Swish logic (Quadratic)
            # Term bậc 1: v * (Sx / 2Sy)
            term1 = MultiplyByQuantizedMultiplier(v, m1, n1)
            
            # Term bậc 2: v^2 * (Sx^2 / 6Sy)
            v2 = v * v
            term2 = MultiplyByQuantizedMultiplier(v2, m2, n2)
            
            Y_val = zy + term1 + term2
            
        # Clamp kết quả về int8 [-128, 127]
        # Logic trong test_hs dùng max(-128, min(127...))
        Y_final = max(-128, min(127, int(Y_val)))
        flat_output.append(Y_final)

    # --- E. Reshape lại đúng kích thước và Xuất file ---
    # hs_input_data shape là (H, W, C), output cũng vậy
    hs_output_arr = np.array(flat_output, dtype=np.int32).reshape(hs_input_data.shape)
    
    write_hex_file(hs_output_file, hs_output_arr)
    print(f"Kết quả Hard Swish đã được ghi vào {hs_output_file}")
