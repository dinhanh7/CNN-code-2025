import tensorflow as tf
import numpy as np
import csv

def get_layer_metadata(layer, block_type):
    """Xác định Role và L-Type của layer"""
    name = layer.name
    k_h, k_w = layer.kernel_size
    
    # Xác định L-Type
    if isinstance(layer, tf.keras.layers.DepthwiseConv2D):
        l_type = "DWC"
        role = "Depthwise"
    elif k_h == 1 and k_w == 1:
        l_type = "PWC"
        if "expand" in name: role = "Expand"
        elif "project" in name: role = "Project"
        elif "se" in name: role = "SE-Block"
        elif "head" in name: role = "Head" # Lớp cuối
        else: role = "PWC Generic"
    else:
        l_type = "Spatial"
        if "stem" in name: role = "Stem"
        else: role = "Fused 3x3"

    # Lấy tên Block (ví dụ: block1a)
    if 'block' in name:
        block_name = name.split('_')[0]
    elif 'stem' in name:
        block_name = 'Stem'
    elif 'head' in name or 'top' in name:
        block_name = 'Head'
    else:
        block_name = 'Unknown'

    return block_name, role, l_type

def export_conv_analysis_csv(output_filename="efficientnet_v2_b3_memory_analysis.csv"):
    # 1. Khởi tạo Model (Input chuẩn của B3 là 300, nhưng bạn có thể đổi thành 224 nếu muốn)
    # Ở đây mình để 300x300x3 theo chuẩn V2B3
    input_shape = (300, 300, 3) 
    model = tf.keras.applications.EfficientNetV2B3(
        include_top=False, weights=None, input_shape=input_shape
    )

    # 2. Xác định Block Type (Fused vs MBConv) trước
    block_types = {}
    for layer in model.layers:
        if 'block' in layer.name:
            b_name = layer.name.split('_')[0]
            if b_name not in block_types:
                block_types[b_name] = "Fused" # Mặc định
            
            # Nếu block chứa Depthwise -> Là MBConv
            if isinstance(layer, tf.keras.layers.DepthwiseConv2D):
                block_types[b_name] = "MBConv"

    # 3. Chuẩn bị dữ liệu CSV
    csv_rows = []
    header = ["Block", "Type", "Layer Role", "L-Type", "input", "Shape", "Size"]
    
    # 4. Duyệt qua các layer
    for layer in model.layers:
        # Chỉ xét Conv2D và DepthwiseConv2D
        if not isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
            continue

        # Lấy thông tin cơ bản
        b_name, role, l_type = get_layer_metadata(layer, None)
        
        # Xác định Type (Fused/MBConv/Stem/Head)
        if b_name in block_types:
            b_type = block_types[b_name]
        else:
            b_type = "Stem/Head"

        # --- DÒNG 1: IFM (Input Feature Map) ---
        # Input shape gốc có dạng (None, H, W, C). Ta giả sử Batch size = 1
        in_shape_tuple = (1, *layer.input_shape[1:]) 
        in_shape_str = "x".join(map(str, in_shape_tuple))
        in_size = np.prod(in_shape_tuple)
        
        row_ifm = [
            b_name, b_type, role, l_type, 
            "IFM", in_shape_str, in_size
        ]
        csv_rows.append(row_ifm)

        # --- DÒNG 2: WEIGHTS (Kernels) ---
        # Weights shape: (Kh, Kw, Cin, Cout) hoặc (Kh, Kw, Cin, DepthMultiplier) cho Depthwise
        # Lấy trực tiếp từ biến kernel của layer
        if hasattr(layer, 'kernel'):
            w_shape_tuple = layer.kernel.shape
            w_shape_str = "x".join(map(str, w_shape_tuple))
            w_size = np.prod(w_shape_tuple)
            
            row_weights = [
                b_name, b_type, role, l_type, 
                "WEIGHTS", w_shape_str, w_size
            ]
            csv_rows.append(row_weights)

    # 5. Ghi ra file CSV
    with open(output_filename, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(csv_rows)

    print(f"Đã xuất file '{output_filename}' thành công!")
    print("Example 5 rows:")
    for row in csv_rows[:10]: # In thử vài dòng đầu (bao gồm IFM và Weights)
        print(row)

# Chạy hàm
export_conv_analysis_csv()