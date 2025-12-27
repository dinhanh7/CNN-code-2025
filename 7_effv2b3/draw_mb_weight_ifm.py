# filename: plot_ifm_weight_stacked.py
import matplotlib.pyplot as plt
import numpy as np
from textwrap import wrap
from pathlib import Path

# ================== EDIT TẠI ĐÂY ==================
# Mỗi phần tử: ("nhãn layer", IFM_size, WEIGHT_size)
blocks = [
    ("Block 1a",  112*112*32,  3*3*32*16),
    ("Block 2a",  112*112*16,  3*3*16*64),
    ("Block 2b",  56*56*32,    3*3*32*128),
    ("Block 3a",  56*56*32,    3*3*32*128),
    ("Block 3b",  28*28*48,    3*3*48*192),
    ("Block 4a",  28*28*48,    1*1*192*48),
    ("Block 4b",  14*14*96,    1*1*384*96),
    ("Block 5a",  14*14*96,    1*1*576*112),
    ("Block 5b",  14*14*112,   1*1*672*112),
    ("Block 6a",  14*14*112,   1*1*672*192),
    ("Block 6a",  7*7*192,     1*1*1152*192),
]

USE_LOG_SCALE = False
SAVE_PATH = "ifm_weight_stacked.png"
Y_LABEL_UNIT = "elements"
TITLE = "Stacked Comparison of IFM and Weight Sizes"
# ===================================================

def plot_ifm_weight_stacked(blocks, use_log=False, save_path=None,
                            y_unit="elements", title="IFM + Weight per Layer"):
    if not blocks:
        raise ValueError("Danh sách blocks đang rỗng!")

    labels = [b[0] for b in blocks]
    ifm_sizes = np.array([int(b[1]) for b in blocks])
    weight_sizes = np.array([int(b[2]) for b in blocks])

    x = np.arange(len(labels))
    width = 0.5

    fig, ax = plt.subplots(figsize=(10, 6))
    # Cột chồng nhau (stacked bar)
    rects1 = ax.bar(x, ifm_sizes, width, label='IFM')
    rects2 = ax.bar(x, weight_sizes, width, bottom=ifm_sizes, label='Weight')

    ax.set_xlabel('MB Block')
    ax.set_ylabel(f'Size ({y_unit})')
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(['\n'.join(wrap(lbl, width=10)) for lbl in labels])
    ax.legend()

    if use_log:
        ax.set_yscale('log')
        ax.set_ylabel(f"Size ({y_unit}, log scale)")

    # Hiển thị giá trị tổng trên đầu mỗi cột
    for i, (a, b) in enumerate(zip(ifm_sizes, weight_sizes)):
        total = a + b
        ax.text(x[i], total, f'{total:,}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()

    if save_path:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(p, dpi=160, bbox_inches="tight")
        print(f"[INFO] Saved figure to: {p.resolve()}")

    plt.show()


if __name__ == "__main__":
    plot_ifm_weight_stacked(
        blocks=blocks,
        use_log=USE_LOG_SCALE,
        save_path=SAVE_PATH,
        y_unit=Y_LABEL_UNIT,
        title=TITLE
    )
