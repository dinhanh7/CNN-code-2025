import tensorflow as tf
import numpy as np

def count_flops(layer, input_shape):
    # Hàm tính số phép tính (MACs)
    if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
        h_out, w_out, cout = layer.output_shape[1:]
        k_h, k_w = layer.kernel_size
        
        if isinstance(layer, tf.keras.layers.DepthwiseConv2D):
            # Depthwise: H * W * K * K * Channels
            macs = h_out * w_out * k_h * k_w * layer.input_shape[-1] * layer.depth_multiplier
        else:
            # Conv2D: H * W * K * K * Cin * Cout
            cin = input_shape[-1]
            macs = h_out * w_out * k_h * k_w * cin * cout
        return macs
    return 0

def analyze_efficientnet_stride_dwc(output_filename="efficientnet_v2_b3_stride_analysis.txt"):
    # 1. Khởi tạo Model
    input_shape = (300, 300, 3)
    model = tf.keras.applications.EfficientNetV2B3(
        include_top=False, weights=None, input_shape=input_shape
    )

    # 2. Gom layer vào Block
    blocks = {}
    for layer in model.layers:
        if 'block' in layer.name:
            block_name = layer.name.split('_')[0] 
            if block_name not in blocks:
                blocks[block_name] = []
            blocks[block_name].append(layer)

    # Chuẩn bị nội dung
    lines = []
    header = f"{'Block':<10} | {'Type':<12} | {'Stride (DWC)':<14} | {'Comp 1 (DWC/Spatial)':<22} | {'Comp 2 (PWC Total)':<22} | {'Ratio (C1:C2)':<20}"
    separator = "=" * 110
    
    lines.append("PHÂN TÍCH EFFICIENTNET V2 B3 - CHÚ TRỌNG STRIDE DWC")
    lines.append(f"Input Shape: {input_shape}")
    lines.append("Note: Với Fused-MBConv, Stride được lấy từ lớp Conv 3x3 (vì không có DWC riêng).")
    lines.append(separator)
    lines.append(header)
    lines.append(separator)

    # 3. Duyệt block
    for block_name, layers in blocks.items():
        # Kiểm tra loại block
        has_dwc = any(isinstance(l, tf.keras.layers.DepthwiseConv2D) for l in layers)
        block_type = "MBConv" if has_dwc else "Fused"

        stats = {'spatial_ops': 0, 'pwc_ops': 0}
        stride_display = "1x1" # Mặc định

        for layer in layers:
            if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
                flops = count_flops(layer, layer.input_shape)
                k_size = layer.kernel_size

                # --- LOGIC TRÍCH XUẤT STRIDE ---
                if block_type == "Fused":
                    # Fused-MBConv: Tìm lớp Conv 3x3 (đóng vai trò Spatial/DWC)
                    if k_size == (3, 3):
                        stats['spatial_ops'] += flops
                        # LẤY STRIDE TỪ ĐÂY
                        s = layer.strides
                        stride_display = f"{s[0]}x{s[1]}"
                    elif k_size == (1, 1):
                        stats['pwc_ops'] += flops
                
                elif block_type == "MBConv":
                    # MBConv: Tìm lớp DepthwiseConv2D
                    if isinstance(layer, tf.keras.layers.DepthwiseConv2D):
                        stats['spatial_ops'] += flops
                        # LẤY STRIDE TỪ ĐÂY
                        s = layer.strides
                        stride_display = f"{s[0]}x{s[1]}"
                    elif k_size == (1, 1):
                        stats['pwc_ops'] += flops

        # Tính toán tỷ lệ
        c1 = stats['spatial_ops']
        c2 = stats['pwc_ops']
        total = c1 + c2
        
        if total > 0:
            r1 = (c1 / total) * 100
            r2 = (c2 / total) * 100
            
            # Label hiển thị
            lbl_c1 = "Spatial 3x3" if block_type == "Fused" else "DWC"
            
            line = f"{block_name:<10} | {block_type:<12} | {stride_display:<14} | {f'{lbl_c1}: {c1/1e6:.1f}M':<22} | {f'PWC: {c2/1e6:.1f}M':<22} | {f'{r1:.1f}% : {r2:.1f}%':<20}"
            lines.append(line)

    lines.append(separator)

    # Ghi file
    with open(output_filename, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")
            print(line)

    print(f"\n[OK] Đã xuất file: {output_filename}")

# Chạy
analyze_efficientnet_stride_dwc()