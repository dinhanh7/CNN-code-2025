import numpy as np
import tensorflow as tf
import argparse
import os

# ==========================================
# 1. CÁC HÀM HỖ TRỢ TOÁN HỌC (FIXED-POINT) - TỪ CELL4.PY
# ==========================================

def quantize_multiplier_smaller_than_one(real_mult):
    """Chuyển số thực < 1 thành (Multiplier, Shift)"""
    rm = np.clip(real_mult, 1e-12, 1.0-1e-7)
    exp = np.zeros_like(rm, dtype=np.int32)
    s = rm.copy()
    while True:
        mask = s < 0.5
        if not np.any(mask): break
        s[mask] *= 2.0
        exp[mask] -= 1
    q = np.floor(s * (1 << 31) + 0.5).astype(np.int64)
    q = np.clip(q, 0, (1 << 31) - 1).astype(np.int32)
    rshift = -exp
    return q, rshift

def srdhm_vec(a, m):
    """Saturating Rounding Doubling High Multiply"""
    prod = a.astype(np.int64) * m.astype(np.int64)
    nudge = (1 << 30)
    sign = (prod < 0).astype(np.int64)
    # Cộng nudge để làm tròn, shift phải 31 bit
    return np.clip(((prod + nudge - sign) >> 31), -2**31, 2**31-1).astype(np.int32)

def rounding_divide_by_pot_scalar(x, shift):
    """Chia lấy nguyên cho lũy thừa 2 có làm tròn"""
    if shift == 0: return x
    mask = (1 << shift) - 1
    remainder = x & mask
    threshold = (mask >> 1) + (1 if x < 0 else 0)
    return (x >> shift) + (1 if remainder > threshold else 0)

# ==========================================
# 2. CÁC HÀM ĐỌC/GHI HEX & DEBUG FILE
# ==========================================

def export_signed_debug(name, data, dtype_cast):
    data_signed = data.astype(dtype_cast)
    data_flat = data_signed.flatten()
    print(f"--- [DEBUG] {name} ({dtype_cast.__name__}) ---")
    print(f"  Shape: {data_signed.shape}")
    print(f"  Min: {np.min(data_flat)}, Max: {np.max(data_flat)}")
    filename = f"{name}_signed.txt"
    np.savetxt(filename, data_flat, fmt="%d")
    print(f"  -> Đã lưu file: {filename}")

def read_bias_file(filename, length):
    with open(filename, "r") as file:
        hex_values = file.readlines()
    data = np.array([int(x.strip(), 16) for x in hex_values], dtype=np.int64)
    for i in range(len(data)):
        if data[i] >= 0x80000000: data[i] -= 0x100000000
    return data.astype(np.int32).reshape((length,))

def read_hex_file_weight(filename, shape):
    with open(filename, "r") as file:
        hex_values = file.readlines()
    data = np.array([int(x.strip(), 16) for x in hex_values], dtype=np.int32)
    for i in range(len(data)):
        if data[i] > 0x7F: data[i] -= 0x100
    
    H, W, C, F = shape
    reshaped_data = np.zeros((H, W, C, F), dtype=np.int8)
    index = 0
    # Thứ tự map dữ liệu: F -> H -> W -> C (tùy thuộc tool gen hex của bạn)
    # Logic cũ của bạn:
    for f in range(F):
        for h in range(H):
            for w in range(W):
                for c in range(C):
                    if index < len(data):
                        reshaped_data[h, w, c, f] = data[index]
                        index += 1
    return reshaped_data

def read_hex_file_ifm(filename, shape):
    with open(filename, "r") as file:
        hex_values = file.readlines()
    data = np.array([int(x.strip(), 16) for x in hex_values], dtype=np.int32)
    for i in range(len(data)):
        if data[i] > 0x7F: data[i] -= 0x100 
    H, W, C = shape
    reshaped_data = np.zeros((H, W, C), dtype=np.int8)
    index = 0
    for h in range(H):
        for w in range(W):
            for c in range(C):
                if index < len(data):
                    reshaped_data[h, w, c] = data[index]
                    index += 1
    return reshaped_data

def write_hex_file(filename, data):
    H, W, C = data.shape
    with open(filename, "w") as file:
        for c in range(C):
            for h in range(H):
                for w in range(W):
                    int_value = int(round(data[h, w, c]))
                    hex_value = int_value & 0xFFFFFFFF 
                    file.write(f"{hex_value:08X}\n")

# ==========================================
# 3. HÀM DEBUG CHI TIẾT (Tương tự Cell4.py)
# ==========================================

def debug_conv2d_detailed(filename, ifm, weight, bias, ofm_ref, stride, padding_val):
    """
    Giả lập Conv2D bằng vòng lặp và ghi log chi tiết từng phép nhân cộng.
    Hỗ trợ debug xem Hardware Accumulator có khớp Logic không.
    """
    H, W, Cin = ifm.shape
    Kh, Kw, _, F = weight.shape
    H_out, W_out, _ = ofm_ref.shape
    
    # Tính padding thực tế (giả sử symmetric padding như code cũ logic)
    # Trong code cũ: padding1=1 -> output calculated. Ở đây ta giả lập lại.
    # Để đơn giản, ta dùng padding 0 (vì ifm có thể đã pad hoặc logic tính index có check biên)
    # Tuy nhiên code cũ dùng padding="same"/"valid" của Keras. 
    # Ta sẽ dùng logic check biên giới hạn (Boundary Check).
    
    pad = padding_val
    stride_h, stride_w = stride, stride
    
    print(f"--- [DETAILED TRACE] Generating trace to {filename} ---")
    
    with open(filename, "w") as f:
        f.write(f"=== DETAILED CONV2D TRACE ===\n")
        f.write(f"IFM Shape: {ifm.shape}\nWeight Shape: {weight.shape}\n")
        f.write(f"Stride: {stride}, Padding: {pad}\n")
        f.write("Format: (h_out, w_out, ch_out) -> Accumulator details\n\n")

        # Giới hạn số lượng pixel in ra để tránh file quá lớn (ví dụ: góc trái trên)
        MAX_TRACE_H = min(2, H_out)
        MAX_TRACE_W = min(2, W_out)
        MAX_TRACE_C = min(2, F)
        
        f.write(f"Tracing first {MAX_TRACE_H}x{MAX_TRACE_W} pixels and {MAX_TRACE_C} channels...\n")

        for h_o in range(MAX_TRACE_H):
            for w_o in range(MAX_TRACE_W):
                for ch_o in range(MAX_TRACE_C):
                    f.write(f"\n--- Output Pixel (h={h_o}, w={w_o}, c={ch_o}) ---\n")
                    
                    acc = 0
                    bias_val = int(bias[ch_o])
                    
                    # Sliding Window
                    # Tọa độ gốc trên IFM tương ứng với góc trái trên của kernel
                    h_in_start = h_o * stride_h - pad
                    w_in_start = w_o * stride_w - pad
                    
                    sum_prod = 0
                    
                    for kh in range(Kh):
                        for kw in range(Kw):
                            h_in = h_in_start + kh
                            w_in = w_in_start + kw
                            
                            # Check Boundary (Padding handling)
                            if 0 <= h_in < H and 0 <= w_in < W:
                                # Loop qua các kênh đầu vào (Accumulate over Channels)
                                for c_in in range(Cin):
                                    val_x = int(ifm[h_in, w_in, c_in])
                                    val_w = int(weight[kh, kw, c_in, ch_o])
                                    prod = val_x * val_w
                                    sum_prod += prod
                                    
                                    # Ghi log chi tiết từng phép nhân (giống cell4)
                                    f.write(f"  x[{h_in},{w_in},{c_in}]({val_x}) * w[{kh},{kw},{c_in},{ch_o}]({val_w}) = {prod}\n")
                            else:
                                # Padding zero
                                f.write(f"  x[{h_in},{w_in},:] (PAD 0) -> Ignored\n")
                    
                    acc = sum_prod + bias_val
                    f.write(f"  Sum Products (MAC) = {sum_prod}\n")
                    f.write(f"  + Bias ({bias_val}) = {acc}\n")
                    
                    # So sánh với TF Golden
                    ref_val = int(ofm_ref[h_o, w_o, ch_o])
                    match_str = "MATCH" if acc == ref_val else "DIFF"
                    f.write(f"  => Final Acc: {acc} | TF Ref: {ref_val} [{match_str}]\n")

    print(f"  -> Đã lưu file trace: {filename}\n")

# ==========================================
# 4. CHƯƠNG TRÌNH CHÍNH
# ==========================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ifm_height", type=int, default=5) # Default nhỏ để dễ test
    parser.add_argument("--ifm_width", type=int, default=5)
    parser.add_argument("--ifm_channel", type=int, default=3)
    parser.add_argument("--weight_filter", type=int, default=4)
    parser.add_argument("--padding1", type=int, default=1)
    parser.add_argument("--stride1", type=int, default=1)
    args = parser.parse_args()

    # Tính kích thước OFM
    output_feature_height = (args.ifm_height - 3 + 2 * args.padding1) // args.stride1 + 1
    output_feature_width = (args.ifm_width - 3 + 2 * args.padding1) // args.stride1 + 1
    output_feature_channel = args.weight_filter

    print("=== CONFIGURATION ===")
    print(f"Input: {args.ifm_height}x{args.ifm_width}x{args.ifm_channel}")
    print(f"Filter: {args.weight_filter} filters")
    print(f"Output Expected: {output_feature_height}x{output_feature_width}x{output_feature_channel}")
    
    # Tạo thư mục hex nếu chưa có
    if not os.path.exists("hex"): os.makedirs("hex")
    
    # FILE PATHS
    input_file = "hex/ifm.hex"
    weight_file = "hex/weight_01.hex"
    bias_file = "hex/bias_01.hex"
    output_file = "hex/ofm_layer01.hex"
    trace_file = "hex/trace_layer01.txt"  # File log chi tiết mới

    # --- BƯỚC 1: ĐỌC DỮ LIỆU ---
    try:
        print("\n[1] Reading Data...")
        ifm_data = read_hex_file_ifm(input_file, (args.ifm_height, args.ifm_width, args.ifm_channel))
        export_signed_debug("debug_ifm", ifm_data, np.int8)

        # Lưu ý shape weights: (H, W, Cin, Cout) cho phù hợp Conv2D standard
        weight_data_flat = read_hex_file_weight(weight_file, (3, 3, args.ifm_channel, args.weight_filter))
        weight_data = weight_data_flat # Hàm read đã trả về shape đúng
        export_signed_debug("debug_weight", weight_data, np.int8)

        bias_data = read_bias_file(bias_file, args.weight_filter)
        export_signed_debug("debug_bias", bias_data, np.int32)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        print("Hãy đảm bảo bạn đã chạy gen_hex_data.py hoặc có file hex đầu vào.")
        exit()

    # --- BƯỚC 2: CHẠY GOLDEN MODEL (TENSORFLOW) ---
    print("\n[2] Running TensorFlow Model (Golden)...")

    input_tf = ifm_data.reshape(1, args.ifm_height, args.ifm_width, args.ifm_channel).astype(np.float32)
    weight_tf = weight_data.astype(np.float32)
    bias_tf = bias_data.astype(np.float32)

    tf_padding = "same" if args.padding1 > 0 else "valid"

    input_layer = tf.keras.layers.Input(shape=(args.ifm_height, args.ifm_width, args.ifm_channel))
    conv_layer = tf.keras.layers.Conv2D(filters=args.weight_filter,
                                        kernel_size=(3, 3),
                                        strides=(args.stride1, args.stride1),
                                        padding=tf_padding,
                                        use_bias=True,
                                        activation=None)(input_layer)
    
    model = tf.keras.Model(inputs=input_layer, outputs=conv_layer)
    model.layers[1].set_weights([weight_tf, bias_tf])

    output_tf = model.predict(input_tf)
    output_data = output_tf.reshape(output_feature_height, output_feature_width, output_feature_channel)

    # --- BƯỚC 3: XUẤT KẾT QUẢ ---
    print("\n[3] Exporting Results...")
    export_signed_debug("debug_ofm_result", output_data, np.int32)
    write_hex_file(output_file, output_data)
    print(f"-> Kết quả HEX output: {output_file}")

    # --- BƯỚC 4: DETAILED TRACE (GIỐNG CELL4.PY) ---
    # Đây là bước mới thêm vào để verify phần cứng
    print("\n[4] Running Detailed Hardware Trace Verification...")
    
    debug_conv2d_detailed(
        filename=trace_file,
        ifm=ifm_data,           # Int8
        weight=weight_data,     # Int8
        bias=bias_data,         # Int32
        ofm_ref=output_data,    # Kết quả từ TF để so khớp
        stride=args.stride1,
        padding_val=args.padding1
    )