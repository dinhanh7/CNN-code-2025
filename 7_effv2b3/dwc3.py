import tensorflow as tf
import numpy as np

def get_layer_info(layer, input_shape):
    """Tính MACs và xác định thông tin layer"""
    if not isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
        return None

    # Lấy thông số cơ bản
    h_out, w_out, cout = layer.output_shape[1:]
    k_h, k_w = layer.kernel_size
    name = layer.name
    
    # Tính MACs
    if isinstance(layer, tf.keras.layers.DepthwiseConv2D):
        cin = layer.input_shape[-1]
        macs = h_out * w_out * k_h * k_w * cin * layer.depth_multiplier
        l_type = "DWC"
        role = "Depthwise"
    else:
        cin = input_shape[-1]
        macs = h_out * w_out * k_h * k_w * cin * cout
        # Phân loại dựa trên Kernel
        if k_h == 1 and k_w == 1:
            l_type = "PWC"
            # Đoán vai trò dựa trên tên layer (quy ước đặt tên của TF EfficientNet)
            if "expand" in name: role = "Expand (Tang kenh)"
            elif "project" in name: role = "Project (Giam kenh)"
            elif "se" in name: role = "SE-Block (1x1)" # Squeeze-Excite
            else: role = "PWC Generic"
        else:
            l_type = "Spatial" # Fused Conv 3x3
            role = "Fused 3x3"

    # Lấy Stride
    s = layer.strides
    stride_str = f"{s[0]}x{s[1]}"
    
    return {
        "macs": macs / 1e6, # Triệu phép tính
        "type": l_type,
        "role": role,
        "stride": stride_str,
        "kernel": f"{k_h}x{k_w}"
    }

def analyze_layer_by_layer_sequence(output_filename="efficientnet_v2_b3_layer_sequence.txt"):
    # 1. Init Model
    input_shape = (300, 300, 3)
    model = tf.keras.applications.EfficientNetV2B3(
        include_top=False, weights=None, input_shape=input_shape
    )

    lines = []
    lines.append("PHÂN TÍCH TUẦN TỰ LAYER-BY-LAYER (EFFICIENTNET V2 B3)")
    lines.append(f"Input: {input_shape}")
    lines.append("=" * 110)
    
    # Header
    # Block | Role | Type | Kernel | Stride | MACs
    header_fmt = "{:<10} | {:<20} | {:<10} | {:<8} | {:<8} | {:<15}"
    lines.append(header_fmt.format("Block", "Role (Chuc nang)", "Type", "Kernel", "Stride", "MACs (M)"))
    lines.append("-" * 110)

    # Biến để theo dõi block hiện tại giúp in đẹp hơn
    current_block = ""

    for layer in model.layers:
        # Chỉ xử lý các layer nằm trong block
        if 'block' in layer.name:
            # Lấy tên block (vd: block4a)
            block_name = layer.name.split('_')[0]
            
            # Kiểm tra layer là Conv hay DWC
            info = get_layer_info(layer, layer.input_shape)
            
            if info:
                # Nếu chuyển sang block mới thì in dòng gạch ngang mờ
                if block_name != current_block and current_block != "":
                    lines.append("-" * 110)
                
                # Hiển thị tên block
                display_block = block_name if block_name != current_block else ""
                current_block = block_name

                # Format dòng
                line = header_fmt.format(
                    display_block,
                    info['role'],
                    info['type'],
                    info['kernel'],
                    info['stride'],
                    f"{info['macs']:.2f} M"
                )
                lines.append(line)

    lines.append("=" * 110)
    
    # Ghi file
    with open(output_filename, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")
            print(line)

    print(f"\n[DONE] Đã xuất file chi tiết: {output_filename}")

analyze_layer_by_layer_sequence()