# filename: plot_scaled_by_ratio_split_groups_per_x.py
import matplotlib.pyplot as plt
import numpy as np
from textwrap import wrap
from pathlib import Path

# ================== EDIT TẠI ĐÂY ==================
blocks = [
    # ("tên block A", MACs (M) của PWC trong block A ,  MACs (M) của DWC trong block A),
    ("Block 1a",  0.00,   129.60),
    ("Block 1b",  0.00,    51.84),

    ("Block 2a", 14.40,    51.84),
    ("Block 2b", 36.00,   324.00),
    ("Block 2c", 36.00,   324.00),

    ("Block 3a", 12.94,    83.17),
    ("Block 3b", 18.11,   163.02),
    ("Block 3c", 18.11,   163.02),

    ("Block 4a", 18.11,     0.73),
    ("Block 4b", 18.11,     1.46),
    ("Block 4c", 18.11,     1.46),
    ("Block 4d", 18.11,     1.46),
    ("Block 4e", 18.11,     1.46),

    ("Block 5a", 27.17,     2.18),
    ("Block 5b", 40.06,     2.65),
    ("Block 5c", 40.06,     2.65),
    ("Block 5d", 40.06,     2.65),
    ("Block 5e", 40.06,     2.65),
    ("Block 5f", 40.06,     2.65),
    ("Block 5g", 40.06,     2.65),

    ("Block 6a", 40.06,     0.73),
    ("Block 6b", 32.29,     1.25),
    ("Block 6c", 32.29,     1.25),
    ("Block 6d", 32.29,     1.25),
    ("Block 6e", 32.29,     1.25),
    ("Block 6f", 32.29,     1.25),
    ("Block 6g", 32.29,     1.25),
    ("Block 6h", 32.29,     1.25),
    ("Block 6i", 32.29,     1.25),
    ("Block 6j", 32.29,     1.25),
    ("Block 6k", 32.29,     1.25),
    ("Block 6l", 32.29,     1.25),
]

# X cho từng nhóm (mỗi x tạo thành 1 đường)
X_VALUES_G1      = [1, 0.5, 0.25, 0.125, 0.0625]                 # 2a -> 3b
X_VALUES_G2      = [1/16, 3/16, 9/16]                            # 4a -> end

# Hằng số theo nhóm
CONST_GROUP1      = 1.0
CONST_GROUP2      = 1.0
GROUP1_END_LABEL  = "Block 3b"

# ⚠️ Hệ số hiệu chỉnh riêng theo block (ví dụ: 4a và 6a chia 4)
SCALE_OVERRIDES = {
    "Block 4a": 1/2,
    "Block 6a": 1/2,
}
DEFAULT_SCALE = 1.0

# Cài đặt vẽ
USE_LOG_SCALE_Y   = False
SAVE_PATH_G1      = "scaled_by_ratio_group1_2a_3b.png"
SAVE_PATH_G2      = "scaled_by_ratio_group2_4a_end.png"
BASE_TITLE        = "a = (value1 / value2) * x * CONST per Block"
Y_LABEL           = "a"
XTICK_WRAP_WIDTH  = 10
ANNOTATE_POINTS   = False
MARKER_STYLE      = "o"
LINE_WIDTH        = 2.0
GRID_ALPHA        = 0.35
# ===================================================

def compute_ratios(blocks, scale_overrides=None, default_scale=1.0):
    if scale_overrides is None:
        scale_overrides = {}
    labels = [b[0] for b in blocks]
    v1 = np.array([float(b[1]) for b in blocks])
    v2 = np.array([float(b[2]) for b in blocks])
    base = v1 / np.maximum(v2, 1e-12)

    # áp dụng hệ số riêng theo từng block
    scales = np.array([scale_overrides.get(lbl, default_scale) for lbl in labels], dtype=float)
    ratios = base * scales
    return labels, ratios

def build_const_array(labels, group1_end_label, const1, const2):
    if group1_end_label not in labels:
        raise ValueError(f"Không tìm thấy block '{group1_end_label}' trong danh sách.")
    g1_end = labels.index(group1_end_label)
    const_array = np.array([const1 if i <= g1_end else const2 for i in range(len(labels))])
    return const_array, g1_end

def compute_a_by_x(ratios, const_array, x_values):
    return {x: ratios * x * const_array for x in x_values}

def slice_series_for_range(labels, a_by_x, start_idx, end_idx):
    labels_sub = labels[start_idx:end_idx+1]
    a_by_x_sub = {x: vec[start_idx:end_idx+1] for x, vec in a_by_x.items()}
    return labels_sub, a_by_x_sub

def plot_group(labels_sub, a_by_x_sub, title, y_label, save_path,
               use_log=False, annotate_points=False,
               marker="o", line_width=2.0, xtick_wrap_width=10, grid_alpha=0.35):
    x_idx = np.arange(len(labels_sub))
    fig, ax = plt.subplots(figsize=(11, 6))

    for x_val, a_vec in a_by_x_sub.items():
        ax.plot(x_idx, a_vec, marker=marker, linewidth=line_width,
                label=f"PE(MAC) = {1/x_val}")

        if annotate_points:
            for xi, av in zip(x_idx, a_vec):
                ax.text(xi, av, f"{av:.3g}", ha="center", va="bottom", fontsize=8)

    # y = 1
    ax.axhline(y=1, linestyle="--", linewidth=1.2, label="y = 1")

    ax.set_xlabel("Block")
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(['\n'.join(wrap(lbl, width=xtick_wrap_width)) for lbl in labels_sub])
    ax.grid(True, linestyle="--", alpha=grid_alpha)
    ax.legend(title="Series", ncols=min(4, len(a_by_x_sub)))

    if use_log:
        ax.set_yscale("log")
        ax.set_ylabel(f"{y_label} (log scale)")

    plt.tight_layout()
    if save_path:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(p, dpi=160, bbox_inches="tight")
        print(f"[INFO] Saved figure to: {p.resolve()}")
    plt.show()

if __name__ == "__main__":
    labels, ratios = compute_ratios(blocks, scale_overrides=SCALE_OVERRIDES, default_scale=DEFAULT_SCALE)
    const_array, g1_end = build_const_array(labels, GROUP1_END_LABEL, CONST_GROUP1, CONST_GROUP2)

    # Tính a(x) trên toàn dải, rồi tách nhóm
    a_by_x_all = compute_a_by_x(ratios, const_array, sorted(set(X_VALUES_G1 + X_VALUES_G2)))

    # Nhóm 1: 2a -> 3b (chỉ lấy các x trong X_VALUES_G1)
    labels_g1, _ = slice_series_for_range(labels, a_by_x_all, start_idx=0, end_idx=g1_end)
    a_by_x_g1_full = {x: a_by_x_all[x] for x in X_VALUES_G1}
    _, a_by_x_g1 = slice_series_for_range(labels, a_by_x_g1_full, start_idx=0, end_idx=g1_end)
    plot_group(
        labels_sub=labels_g1,
        a_by_x_sub=a_by_x_g1,
        title=f"{BASE_TITLE}  (Group1: 2a→3b, CONST={CONST_GROUP1})",
        y_label=Y_LABEL,
        save_path=SAVE_PATH_G1,
        use_log=USE_LOG_SCALE_Y,
        annotate_points=ANNOTATE_POINTS,
        marker=MARKER_STYLE,
        line_width=LINE_WIDTH,
        xtick_wrap_width=XTICK_WRAP_WIDTH,
        grid_alpha=GRID_ALPHA
    )

    # Nhóm 2: 4a -> end (chỉ lấy các x trong X_VALUES_G2)
    labels_g2, _ = slice_series_for_range(labels, a_by_x_all, start_idx=g1_end+1, end_idx=len(labels)-1)
    a_by_x_g2_full = {x: a_by_x_all[x] for x in X_VALUES_G2}
    _, a_by_x_g2 = slice_series_for_range(labels, a_by_x_g2_full, start_idx=g1_end+1, end_idx=len(labels)-1)
    plot_group(
        labels_sub=labels_g2,
        a_by_x_sub=a_by_x_g2,
        title=f"{BASE_TITLE}  (Group2: 4a→end, CONST={CONST_GROUP2})",
        y_label=Y_LABEL,
        save_path=SAVE_PATH_G2,
        use_log=USE_LOG_SCALE_Y,
        annotate_points=ANNOTATE_POINTS,
        marker=MARKER_STYLE,
        line_width=LINE_WIDTH,
        xtick_wrap_width=XTICK_WRAP_WIDTH,
        grid_alpha=GRID_ALPHA
    )
