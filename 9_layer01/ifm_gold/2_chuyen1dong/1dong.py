# /home/abuntu/Documents/CNN_Fused/CNN_Fused_Block/9_layer01/ifm_gold/format_ifmInt8.py

input_path = "ofm_hs_op5.hex"
output_path = "ofm_op005_golden.hex"

def format_ifm_file(in_file, out_file):
    with open(in_file, "r", encoding="utf-8") as f:
        data = f.read()

    # Tách theo khoảng trắng (space, tab, newline, ...)
    numbers = data.split()

    with open(out_file, "w", encoding="utf-8") as f:
        for num in numbers:
            f.write(num + "\n")

if __name__ == "__main__":
    format_ifm_file(input_path, output_path)
    print(f"Đã ghi kết quả vào: {output_path}")