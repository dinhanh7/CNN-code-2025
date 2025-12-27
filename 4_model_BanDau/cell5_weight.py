import tensorflow as tf
import numpy as np
import os

# ========= CONFIG =========
TFLITE_PATH = "bnless_int8.tflite"     # 👉 thay bằng đường dẫn file thật
OUT_TXT = "weights_dump.txt"     # file xuất ra
MAX_ELEMENTS = 50                # số phần tử đầu tiên mỗi tensor để in ra

# ========= LOAD MODEL =========
interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
interpreter.allocate_tensors()

tensor_details = interpreter.get_tensor_details()

# ========= XUẤT RA FILE =========
with open(OUT_TXT, "w", encoding="utf-8") as f:
    f.write(f"TỔNG SỐ TENSOR: {len(tensor_details)}\n")
    f.write("=" * 100 + "\n\n")

    for d in tensor_details:
        name = d['name']
        idx = d['index']
        dtype = d['dtype']
        shape = d['shape']
        quant = d['quantization_parameters']
        scale = quant.get('scales', [])
        zp = quant.get('zero_points', [])

        # Một số tensor không chứa dữ liệu (ví dụ output, intermediate)
        try:
            data = interpreter.tensor(idx)()
            if data.size == 0:
                continue

            # In ra thông tin
            f.write(f"TENSOR NAME : {name}\n")
            f.write(f"SHAPE       : {shape}\n")
            f.write(f"DTYPE       : {dtype}\n")
            if len(scale) > 0:
                f.write(f"SCALE       : {scale}\n")
                f.write(f"ZERO_POINT  : {zp}\n")
            
            # Giới hạn số phần tử in ra
            flat = data.flatten()
            snippet = flat[:MAX_ELEMENTS]
            f.write(f"DATA SAMPLE ({len(snippet)} elements):\n")
            f.write(" ".join([str(x) for x in snippet]) + "\n")

            f.write("-" * 100 + "\n\n")
        except Exception as e:
            pass

print(f"✅ Đã xuất toàn bộ weights ra file: {os.path.abspath(OUT_TXT)}")
