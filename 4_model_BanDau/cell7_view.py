import tensorflow as tf
interpreter = tf.lite.Interpreter(model_path="mini_bnless_int8.tflite")
interpreter.allocate_tensors()

# Xem thông tin input/output
print("Input details:", interpreter.get_input_details())
print("Output details:", interpreter.get_output_details())

# Xem tất cả tensor
for t in interpreter.get_tensor_details():
    print(f"{t['index']:3d}: {t['name']}, shape={t['shape']}, dtype={t['dtype']}, quant={t['quantization']}")
