import tensorflow as tf
import numpy as np

MODEL_PATH = "bnless_int8.tflite"
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

# Lấy toàn bộ tensor details
tensor_details = interpreter.get_tensor_details()

# Tạo folder lưu weight
import os
os.makedirs("tflite_weights_dump", exist_ok=True)

for i, d in enumerate(tensor_details):
    name = d['name'].replace('/', '_')
    try:
        tensor = interpreter.get_tensor(d['index'])
        np.save(f"tflite_weights_dump/{i:03d}_{name}.npy", tensor)
        print(f"✅ Saved {i:03d}_{name}.npy shape={tensor.shape} dtype={tensor.dtype}")
    except Exception as e:
        print(f"⚠️ Cannot read tensor {i}: {name} ({e})")
