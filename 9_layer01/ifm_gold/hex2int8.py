import os

# --- CẤU HÌNH ---
input_filename = 'sosanhinput/ifm.hex'  # Tên file chứa dữ liệu Hex (ví dụ: FF, 0A, 80)
output_filename = 'sosanhinput/ifm_int.hex'     # Tên file kết quả

def hex8_to_signed_int8(hex_str):
    """
    Chuyển chuỗi Hex 8-bit sang Int8.
    Ví dụ: 'FF' -> -1, '80' -> -128, '7F' -> 127
    """
    try:
        hex_str = hex_str.strip()
        if not hex_str: return None
        
        # 1. Chuyển Hex sang số nguyên dương (0-255)
        val = int(hex_str, 16)
        
        # 2. Xử lý dấu cho 8-bit
        # Nếu lớn hơn 127 (0x7F), tức là số âm
        if val > 127:
            val = val - 256
            
        return val
    except ValueError:
        return None

# --- XỬ LÝ FILE ---
if not os.path.exists(input_filename):
    # Tạo file mẫu để test
    print(f"Không tìm thấy '{input_filename}', đang tạo file mẫu...")
    with open(input_filename, 'w') as f:
        f.write("00\n7F\n80\nFF\n0A\nFB\n") # Các giá trị mẫu

print(f"Đang xử lý file '{input_filename}'...")

count = 0
with open(input_filename, 'r') as f_in, open(output_filename, 'w') as f_out:
    for line in f_in:
        result = hex8_to_signed_int8(line)
        if result is not None:
            f_out.write(f"{result}\n")
            count += 1
            
            # In mẫu vài dòng kiểm tra
            if count <= 6:
                print(f"Hex: {line.strip():<4} -> Int8: {result}")

print("-" * 30)
print(f"Hoàn tất! Đã lưu kết quả vào: {output_filename}")