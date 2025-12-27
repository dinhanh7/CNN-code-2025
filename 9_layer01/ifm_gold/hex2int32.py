import os

# --- CẤU HÌNH TÊN FILE ---
input_filename = 'sosanhinput/bias_01.hex'          # File chứa dữ liệu Hex
output_filename = 'sosanhinput/bias_01_int.hex' # File kết quả

def hex32_to_signed_int32(hex_str):
    """
    Chuyển đổi chuỗi Hex 32-bit sang Signed Int32.
    Nguyên lý: Bù 2 (Two's Complement)
    """
    try:
        hex_str = hex_str.strip()
        if not hex_str: return None
        
        # 1. Chuyển chuỗi Hex sang số nguyên (Python mặc định là số dương vô hạn)
        val = int(hex_str, 16)
        
        # 2. Xử lý dấu cho 32-bit
        # Nếu bit thứ 31 (bit dấu) là 1 (tức là giá trị >= 0x80000000 hoặc 2147483648)
        if val & 0x80000000:
            val = val - 0x100000000 # Trừ đi 2^32 để ra số âm
            
        return val
    except ValueError:
        return None # Bỏ qua dòng lỗi (ví dụ dòng trống hoặc không phải hex)

# --- CHƯƠNG TRÌNH CHÍNH ---
def main():
    if not os.path.exists(input_filename):
        print(f"Lỗi: Không tìm thấy file '{input_filename}' trong thư mục này.")
        # Tạo file mẫu để test nếu không tìm thấy file thật
        with open(input_filename, 'w') as f:
            f.write("FFFFFFFF\n00000001\n80000000\n7FFFFFFF\n")
        print(f"Đã tạo file mẫu '{input_filename}'. Hãy chạy lại code.")
        return

    print(f"Đang xử lý file '{input_filename}'...")
    
    count = 0
    with open(input_filename, 'r') as f_in, open(output_filename, 'w') as f_out:
        for line in f_in:
            result = hex32_to_signed_int32(line)
            
            if result is not None:
                f_out.write(f"{result}\n")
                count += 1
                
                # In thử 5 dòng đầu tiên để kiểm tra
                if count <= 5:
                    print(f"Sample: {line.strip()} -> {result}")

    print("-" * 30)
    print(f"Hoàn tất! Đã chuyển đổi {count} dòng.")
    print(f"Kết quả được lưu tại: {output_filename}")

if __name__ == "__main__":
    main()