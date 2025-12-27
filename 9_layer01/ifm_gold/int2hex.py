input_filename = 'ofm_layer01_zeropoint.hex'
output_filename = 'ofm_layer01_zp.hex'

try:
    with open(input_filename, 'r') as f:
        lines = f.readlines()

    with open(output_filename, 'w') as f_out:
        for line in lines:
            line = line.strip()
            if line:
                # 1. Chuyển chuỗi sang số nguyên (int8)
                val_int8 = int(line)
                
                # 2. Chuyển sang Unsigned 8-bit và định dạng Hex
                # (val_int8 & 0xFF) giúp chuyển số âm (ví dụ -5) thành số dương tương ứng trong hệ 8-bit (251)
                # :02X định dạng thành 2 ký tự Hex viết hoa (ví dụ: 0A, FF)
                hex_val = f"{val_int8 & 0xFF:02X}"
                
                # Ghi vào file hoặc in ra màn hình
                f_out.write(hex_val + '\n')
                
    print(f"Đã chuyển đổi xong và lưu vào {output_filename}")

except Exception as e:
    print(f"Có lỗi xảy ra: {e}")