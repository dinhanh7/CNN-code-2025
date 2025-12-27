import pandas as pd
import re

# Đọc file CSV
df = pd.read_csv("conv_channels.csv")

# Hàm kiểm tra: ô chỉ chứa số và không chứa chữ cái hay '['
def is_pure_number(x):
    if pd.isna(x):
        return False
    x = str(x).strip()
    if "[" in x:
        return False
    if re.search(r"[A-Za-z]", x):
        return False
    return x.isdigit()

# Tạo cột H nếu chưa có
if 'H' not in df.columns:
    df['H'] = ""

# Duyệt từng dòng
for idx, row in df.iterrows():
    val_H = ""
    
    # Kiểm tra cột F
    if 'F' in df.columns and is_pure_number(row['F']):
        val_H = row['F']
        df.at[idx, 'F'] = ""  # Xóa giá trị gốc
    
    # Nếu H chưa có giá trị, kiểm tra cột G
    if val_H == "" and 'G' in df.columns and is_pure_number(row['G']):
        val_H = row['G']
        df.at[idx, 'G'] = ""

    df.at[idx, 'H'] = val_H

# Ghi lại file CSV mới
df.to_csv("conv_channels_fixed.csv", index=False)

print("Đã xử lý xong → tạo file conv_channels_fixed.csv")
