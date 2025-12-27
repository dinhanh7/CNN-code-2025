import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def plot_memory_with_stages(csv_path):
    # 1. ĐỌC VÀ XỬ LÝ DỮ LIỆU
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Không tìm thấy file: {csv_path}")
        return

    # Lấy danh sách block theo thứ tự xuất hiện (quan trọng để vẽ đúng trục thời gian)
    ordered_blocks = df['Block'].unique()

    # Tạo bảng tổng hợp: Index=Block, Columns=[IFM, WEIGHTS]
    df_pivot = df.pivot_table(
        index='Block', 
        columns='input', 
        values='Size', 
        aggfunc='sum',
        fill_value=0
    )
    
    # Sắp xếp lại theo thứ tự đúng của mạng
    df_pivot = df_pivot.reindex(ordered_blocks)

    # Lấy thông tin 'Type' (Fused hay MBConv) cho mỗi block để vẽ vùng
    # Mỗi block có nhiều lớp, ta chỉ cần lấy Type của lớp đầu tiên làm đại diện
    block_types = df.drop_duplicates('Block').set_index('Block')['Type']
    df_pivot['Type'] = block_types

    # Tạo tên ngắn cho trục X (ví dụ: block1a -> 1a, Stem -> Stem)
    short_labels = [name.replace('block', '') for name in df_pivot.index]

    # 2. VẼ BIỂU ĐỒ
    fig, ax = plt.subplots(figsize=(16, 8))

    # Vẽ cột chồng (Stacked Bar)
    # Lấy dữ liệu IFM và WEIGHTS để vẽ (bỏ cột Type ra)
    df_pivot[['IFM', 'WEIGHTS']].plot(
        kind='bar', 
        stacked=True, 
        width=0.7, 
        color=['#4c72b0', '#dd8452'], # Màu xanh (IFM) và cam (Weights)
        ax=ax
    )

    # 3. TÙY CHỈNH TRỤC
    ax.set_ylabel('Size (pixel)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Block Name', fontsize=12, fontweight='bold')
    ax.set_xticklabels(short_labels, rotation=45, ha='right')
    ax.set_title('Memory Analysis per Block with Layer Types', fontsize=14)
    ax.legend(title='Memory Type')
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    # 4. VẼ VÙNG PHÂN LOẠI (FUSED vs MBConv)
    # Thuật toán: Duyệt qua các block, nếu Type thay đổi thì vẽ vạch ngăn cách
    
    # Lấy danh sách Type theo thứ tự
    types_seq = df_pivot['Type'].tolist()
    n_blocks = len(types_seq)
    
    # Biến lưu vị trí bắt đầu của một nhóm Type
    start_idx = 0
    
    # Vị trí y để viết chữ (cao hơn cột cao nhất một chút)
    y_max = df_pivot[['IFM', 'WEIGHTS']].sum(axis=1).max()
    text_y_pos = y_max * 1.05 
    
    # Giới hạn trục Y cao hơn chút để chứa chữ
    ax.set_ylim(0, y_max * 1.15)

    for i in range(1, n_blocks + 1):
        # Nếu đã đến cuối danh sách HOẶC Type hiện tại khác Type trước đó
        if i == n_blocks or types_seq[i] != types_seq[start_idx]:
            end_idx = i - 1
            
            # Tính điểm giữa của vùng này để đặt chữ
            mid_point = (start_idx + end_idx) / 2
            current_type = types_seq[start_idx]
            
            # Chỉ đánh dấu nếu là Fused hoặc MBConv (Bỏ qua Stem/Head nếu muốn, hoặc giữ lại)
            if "Fused" in current_type:
                label_text = "Fused-MB"
                color_zone = 'red'
            elif "MBConv" in current_type:
                label_text = "MBConv"
                color_zone = 'green'
            else:
                label_text = current_type # Ví dụ: Stem
                color_zone = 'gray'

            # Vẽ đường gạch phân chia (Vertical Line)
            if i < n_blocks:
                ax.axvline(x=i - 0.5, color='black', linestyle='--', alpha=0.5)

            # Viết tên nhóm (Fused/MBConv) ở trên đầu
            ax.text(mid_point, text_y_pos, label_text, 
                    ha='center', va='bottom', fontsize=10, fontweight='bold', 
                    color=color_zone, bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
            
            # (Tùy chọn) Tô màu nền mờ để phân biệt rõ hơn
            # alpha=0.05 để màu rất nhạt
            if "Fused" in current_type:
                ax.axvspan(start_idx - 0.5, end_idx + 0.5, color='red', alpha=0.05)
            elif "MBConv" in current_type:
                ax.axvspan(start_idx - 0.5, end_idx + 0.5, color='green', alpha=0.05)

            # Cập nhật điểm bắt đầu cho nhóm tiếp theo
            start_idx = i

    plt.tight_layout()
    plt.show()

# Chạy hàm
csv_file = 'efficientnet_v2_b3_memory_analysis.csv'
plot_memory_with_stages(csv_file)