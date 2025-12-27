import math
import sys
import os

# ==========================================
# PHẦN 1: MÔ PHỎNG CÁC HÀM C++ TFLITE
# ==========================================

def quantize_multiplier(double_multiplier):
    """
    Mô phỏng hàm QuantizeMultiplier_32bit trong TFLite.
    Chuyển đổi số thực scale thành (multiplier, shift) nguyên.
    """
    if double_multiplier == 0.:
        return 0, 0

    # Tương đương std::frexp
    # Python math.frexp trả về (m, e) sao cho x = m * 2^e, với 0.5 <= abs(m) < 1
    q, shift = math.frexp(double_multiplier)

    # Tương đương: auto q_fixed = static_cast<int64_t>(round(q * (1LL << 31)));
    q_fixed = int(round(q * (1 << 31)))

    # Xử lý trường hợp biên giống C++
    if q_fixed == (1 << 31):
        q_fixed //= 2
        shift += 1

    # Xử lý shift quá nhỏ (flush to zero)
    if shift < -31:
        shift = 0
        q_fixed = 0

    # TFLITE_SINGLE_ROUNDING saturation
    # Nếu shift > 30, saturate về giá trị max
    if shift > 30:
        shift = 30
        q_fixed = (1 << 31) - 1

    return int(q_fixed), int(shift)

def multiply_by_quantized_multiplier(x, quantized_multiplier, shift):
    """
    Mô phỏng hàm MultiplyByQuantizedMultiplier.
    Thực hiện phép nhân x * multiplier và dịch bit (bit-shift).
    """
    # x: int32, quantized_multiplier: int32, shift: int (-31..30)
    
    total_shift = 31 - shift
    
    # Tính toán round: 1 << (total_shift - 1)
    round_val = 1 << (total_shift - 1)
    
    # Thực hiện phép nhân trong không gian 64-bit (Python tự động xử lý số lớn)
    result = x * quantized_multiplier + round_val
    
    # Dịch bit phải (Arithmetic right shift - Python xử lý số âm đúng như C++)
    result = result >> total_shift
    
    # Cast về int32 (mặc dù Python không cần, nhưng để mô phỏng overflow nếu có)
    # Tuy nhiên trong logic TFLite chuẩn, kết quả thường nằm trong range mong muốn.
    # Ở đây ta trả về int thuần túy.
    return int(result)

# ==========================================
# PHẦN 2: LOGIC HARD SWISH
# ==========================================

def clamp_int8(val):
    """Giới hạn giá trị trong khoảng int8 [-128, 127]"""
    return max(-128, min(127, int(val)))

def compute_hard_swish(ifm_path, ifm_scale_path, ifm_zp_path, 
                       ofm_scale_path, ofm_zp_path, output_path):
    
    print("Đang đọc dữ liệu...")
    
    # 1. Đọc Parameters (Scale, Zero Point)
    try:
        with open(ifm_scale_path, 'r') as f: sx = float(f.read().strip())
        with open(ifm_zp_path, 'r') as f:    zx = int(f.read().strip())
        with open(ofm_scale_path, 'r') as f: sy = float(f.read().strip())
        with open(ofm_zp_path, 'r') as f:    zy = int(f.read().strip())
        
        # Đọc input data (mỗi dòng 1 số int8 thập phân)
        with open(ifm_path, 'r') as f:
            ifm_data = [int(line.strip()) for line in f if line.strip()]
            
    except FileNotFoundError as e:
        print(f"Lỗi: Không tìm thấy file - {e}")
        return
    except ValueError as e:
        print(f"Lỗi: Định dạng dữ liệu không hợp lệ - {e}")
        return

    print(f"Tham số: Sx={sx}, Zx={zx}, Sy={sy}, Zy={zy}")

    # 2. Tính toán các hằng số Quantization (Pre-computation)
    # Công thức từ ảnh:
    # Scale 0: Sx / Sy
    # Scale 1: Sx / (2 * Sy)
    # Scale 2: Sx^2 / (6 * Sy)  <-- Lưu ý: Sx^2 vì term này nhân với v^2 (tương đương x^2)
    
    scale_0 = sx / sy
    scale_1 = sx / (2 * sy)
    scale_2 = (sx * sx) / (6 * sy)
    
    m0, n0 = quantize_multiplier(scale_0)
    m1, n1 = quantize_multiplier(scale_1)
    m2, n2 = quantize_multiplier(scale_2)
    
    print(f"Multipliers:")
    print(f"  (M0, n0) = ({m0}, {n0})")
    print(f"  (M1, n1) = ({m1}, {n1})")
    print(f"  (M2, n2) = ({m2}, {n2})")

    # 3. Tính ngưỡng (Thresholds)
    # t_lo = floor(Zx - 3.0/Sx)
    # t_hi = ceil(Zx + 3.0/Sx)
    # Trong TFLite implement, thường dùng float calculation rồi cast
    
    half_width = 3.0 / sx
    t_lo = int(math.floor(zx - half_width))
    t_hi = int(math.ceil(zx + half_width))
    
    print(f"Thresholds: t_lo = {t_lo}, t_hi = {t_hi}")

    # 4. Xử lý dữ liệu (Main Loop)
    ofm_data = []
    
    for X in ifm_data:
        # Tính v = X - Zx
        v = X - zx
        
        Y_val = 0
        
        if X <= t_lo:
            # Case 1: X <= t_lo -> Y = Zy
            Y_val = zy
            
        elif X >= t_hi:
            # Case 2: X >= t_hi -> Y = Zy + Round(Scale(v, M0, n0))
            # Hàm tuyến tính: y = x
            scaled_v = multiply_by_quantized_multiplier(v, m0, n0)
            Y_val = zy + scaled_v
            
        else:
            # Case 3: t_lo < X < t_hi -> Hard Swish logic (Quadratic)
            # Y = Zy + Round( Scale(v, M1, n1) + Scale(v^2, M2, n2) )
            
            # Term bậc 1: v * (Sx / 2Sy)
            term1 = multiply_by_quantized_multiplier(v, m1, n1)
            
            # Term bậc 2: v^2 * (Sx^2 / 6Sy)
            # Lưu ý v là int8 (-128..127), v^2 max ~16384, vẫn fit int32 tốt.
            v2 = v * v
            term2 = multiply_by_quantized_multiplier(v2, m2, n2)
            
            Y_val = zy + term1 + term2
            
        # Clamp kết quả về int8
        Y_final = clamp_int8(Y_val)
        ofm_data.append(Y_final)

    # 5. Xuất file
    print(f"Đang ghi kết quả ra {output_path}...")
    with open(output_path, 'w') as f:
        for val in ofm_data:
            f.write(f"{val}\n")
            
    print("Hoàn tất.")

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    # Định nghĩa đường dẫn file (cùng thư mục với script)
    files = {
        'ifm_path': 'hex/ifm_hs.hex',
        'ifm_scale_path': 'hex/ifm_hs_scale.hex',
        'ifm_zp_path': 'hex/ifm_hs_zp.hex',
        'ofm_scale_path': 'hex/ofm_hs_scale.hex',
        'ofm_zp_path': 'hex/ofm_hs_zp.hex',
        'output_path': 'hex/ofm_hs.hex'
    }
    
    # Kiểm tra file input có tồn tại không để tránh lỗi
    if os.path.exists(files['ifm_path']):
        compute_hard_swish(**files)
    else:
        print("Không tìm thấy file input (hex/ifm_hs.hex). Hãy đảm bảo các file .hex nằm cùng thư mục với script này.")