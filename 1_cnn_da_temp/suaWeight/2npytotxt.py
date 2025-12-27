import numpy as np
import os

src_dir = "weights_dump"
dst_dir = "weights_txt"
os.makedirs(dst_dir, exist_ok=True)

for file in os.listdir(src_dir):
    if file.endswith(".npy"):
        arr = np.load(os.path.join(src_dir, file))
        txt_path = os.path.join(dst_dir, file.replace(".npy", ".txt"))
        np.savetxt(txt_path, arr.reshape(-1), fmt="%.9f")  # xuất dạng số thực 9 chữ số
        print(f"✅ Saved {txt_path}  shape={arr.shape}")
