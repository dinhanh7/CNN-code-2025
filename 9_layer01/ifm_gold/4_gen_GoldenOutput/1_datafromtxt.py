import os
import re
import ast

# --- CẤU HÌNH ---
INPUT_FOLDER = 'debug_logs'  # Tên folder chứa các file .txt opXXX
HEX_OUTPUT_FOLDER = 'HEX'    # Folder chứa tham số (Input, Weight, Bias...)
GOLDEN_OUTPUT_FOLDER = 'Golden' # Folder chứa Output chuẩn (OFM)

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

def parse_values_array(values_text):
    """
    Chuyển chuỗi text chứa mảng (VD: [[1, 2], [3, 4]]) thành list phẳng.
    """
    # Xử lý dọn dẹp các ký tự thừa
    clean_text = values_text.replace('[', ' ').replace(']', ' ').replace('\n', ' ')
    try:
        # Lọc và chuyển đổi sang số (int hoặc float nếu cần, ở đây values(int) là int)
        values = [int(x) for x in clean_text.split() if x.strip() not in ['', '...']]
        return values
    except ValueError:
        return []

def write_decimal_file(filepath, data_list):
    """
    Ghi dữ liệu ra file dạng số thập phân, mỗi số 1 dòng.
    """
    with open(filepath, 'w') as f:
        for item in data_list:
            f.write(str(item) + '\n')

def extract_section_data(content):
    """Hàm phụ trợ để parse scale, zp, values từ một khối text"""
    scales = []
    zps = []
    values = []
    
    # 1. Quantization Info
    quant_match = re.search(r"quant\s*:\s*({.*?})", content, re.DOTALL)
    if quant_match:
        try:
            quant_dict = ast.literal_eval(quant_match.group(1))
            scales = quant_dict.get('scales', [])
            zps = quant_dict.get('zero_points', [])
        except:
            pass

    # 2. Values
    values_match = re.search(r"values\(int\):\s*(.*)", content, re.DOTALL)
    if values_match:
        # Cắt chuỗi values để tránh lấy nhầm nội dung của section ẩn phía sau (nếu regex lỡ bắt quá nhiều)
        # Tuy nhiên logic tách section bên ngoài đã xử lý việc này.
        values = parse_values_array(values_match.group(1))
        
    return scales, zps, values

def process_file(filepath):
    filename_with_ext = os.path.basename(filepath)
    file_prefix = os.path.splitext(filename_with_ext)[0] # VD: op021_ADD
    
    print(f"Processing: {filename_with_ext}...")
    
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    # 1. Tách file thành các section chính dựa trên header "=== NAME ==="
    # Regex này giữ lại delimiter để chúng ta biết tên header
    raw_parts = re.split(r'(===\s*.*?\s*===)', content)
    
    # Ghép Header và Content lại với nhau thành danh sách các blocks
    blocks = []
    current_header = "UNKNOWN"
    
    # Bỏ qua phần text rác đầu file (trước header đầu tiên)
    start_idx = 0
    if raw_parts and not raw_parts[0].startswith("==="):
        start_idx = 1
        
    for i in range(start_idx, len(raw_parts) - 1, 2):
        header_part = raw_parts[i].strip()
        body_part = raw_parts[i+1]
        
        # Lấy tên header sạch (VD: "=== INPUT0 ===" -> "INPUT0")
        header_name = header_part.strip("= \n\t")
        blocks.append({"header": header_name, "content": body_part})

    # 2. Xử lý logic tách section ẩn (cho trường hợp ADD bị mất header OUTPUT)
    final_sections = []
    
    for block in blocks:
        text = block["content"]
        header = block["header"]
        
        # Tìm tất cả các vị trí bắt đầu bằng "name :" (đánh dấu section mới)
        # Regex tìm "name :" ở đầu dòng (hoặc sau newline)
        split_indices = [m.start() for m in re.finditer(r'\nname\s*:', text)]
        
        if not split_indices:
            # Không có section con ẩn, giữ nguyên
            final_sections.append({"type": header, "content": text})
        else:
            # Có section ẩn. Cắt text thành nhiều phần.
            # Phần đầu tiên (từ 0 đến split_indices[0]) là nội dung của Header hiện tại
            parts = []
            last_idx = 0
            for idx in split_indices:
                parts.append(text[last_idx:idx])
                last_idx = idx
            parts.append(text[last_idx:]) # Phần cuối cùng
            
            # Gán loại (Type) cho các phần
            # Phần 0: Giữ nguyên Header cũ (VD: INPUT0)
            final_sections.append({"type": header, "content": parts[0]})
            
            # Các phần sau: Đây là các section bị mất header.
            # Với file ADD, phần cuối cùng thường là OUTPUT (OFM).
            # Các phần giữa (nếu có) có thể là INPUT1, BIAS... nhưng thường khó đoán.
            # Ta sẽ tạm đặt tên là IMPLICIT_i
            for i, p in enumerate(parts[1:]):
                # Nếu là phần cuối cùng trong block này -> Khả năng cao là OFM
                if i == len(parts[1:]) - 1:
                    new_type = "OFM" 
                else:
                    new_type = f"IMPLICIT_{i}"
                final_sections.append({"type": new_type, "content": p})

    # 3. Đếm số lượng IFM để quyết định đặt tên (ifm vs ifm0)
    ifm_count = sum(1 for s in final_sections if "INPUT" in s["type"] or "IFM" in s["type"])

    # 4. Trích xuất và ghi file
    for sec in final_sections:
        name = sec["type"]
        content = sec["content"]
        
        scales, zps, values = extract_section_data(content)
        
        # Bỏ qua nếu không có values (có thể là section rỗng)
        if not values and not scales:
            continue

        # Xác định file_type cho tên file output
        file_type = ""
        is_ofm = False
        
        if "INPUT" in name or "IFM" in name:
            if ifm_count > 1:
                # Lấy số index từ header (VD: INPUT0 -> 0)
                match = re.search(r'\d+$', name)
                idx = match.group() if match else "0"
                file_type = f"ifm{idx}"
            else:
                file_type = "ifm"
        elif "WEIGHT" in name:
            file_type = "weight"
        elif "BIAS" in name:
            file_type = "bias"
        elif "OUTPUT" in name or "OFM" in name:
            file_type = "ofm"
            is_ofm = True
        else:
            # Fallback cho các section lạ
            file_type = name.lower().replace(" ", "_")

        # --- GHI FILE ---
        
        # 1. Scale (Luôn vào HEX)
        if scales:
            path = os.path.join(HEX_OUTPUT_FOLDER, f"{file_prefix}_{file_type}_scale.hex")
            write_decimal_file(path, scales)

        # 2. Zero Point (Luôn vào HEX)
        if zps:
            path = os.path.join(HEX_OUTPUT_FOLDER, f"{file_prefix}_{file_type}_zp.hex")
            write_decimal_file(path, zps)

        # 3. Values
        if values:
            if is_ofm:
                # OFM -> Golden
                path = os.path.join(GOLDEN_OUTPUT_FOLDER, f"{file_prefix}_{file_type}_values.hex")
            else:
                # Các loại khác -> HEX
                path = os.path.join(HEX_OUTPUT_FOLDER, f"{file_prefix}_{file_type}_values.hex")
            
            write_decimal_file(path, values)

def main():
    ensure_dir(HEX_OUTPUT_FOLDER)
    ensure_dir(GOLDEN_OUTPUT_FOLDER)
    
    if not os.path.exists(INPUT_FOLDER):
        print(f"Error: Folder '{INPUT_FOLDER}' not found.")
        return

    files = [f for f in os.listdir(INPUT_FOLDER) if f.endswith('.txt')]
    
    if not files:
        print("No .txt files found.")
        return

    for f in files:
        try:
            process_file(os.path.join(INPUT_FOLDER, f))
        except Exception as e:
            print(f"Error processing {f}: {e}")
        
    print(f"\nDone! Processed {len(files)} files.")
    print(f"Check folders: '{HEX_OUTPUT_FOLDER}' and '{GOLDEN_OUTPUT_FOLDER}'")

if __name__ == "__main__":
    main()