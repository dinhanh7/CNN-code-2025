import time, tensorflow as tf, tensorflow_datasets as tfds

# ===== Load model_h từ file keras đã save =====
print("📂 Loading model_hactiv.keras ...")
model_h = tf.keras.models.load_model(
    "model_hactiv.keras",
    custom_objects={
        "hsigmoid": lambda x: tf.nn.relu6(x + 3.0) / 6.0,
        "hswish":  lambda x: x * (tf.nn.relu6(x + 3.0) / 6.0),
    }
)
print("✅ Loaded model_hactiv.keras")

# ===== Representative dataset: 3000 ảnh ImageNet-V2 =====
IMG_SIZE = (224, 224)

def rep_imagenet():
    ds = tfds.load("imagenet_v2", split="test", as_supervised=True)
    for img, _ in ds.take(200):  # 🔥 dùng 200 ảnh để calibrate
        img = tf.image.resize(img, IMG_SIZE)
        img = tf.cast(img, tf.float32)  # giữ [0..255]
        yield [tf.expand_dims(img, 0).numpy()]

# ===== Convert sang INT8 TFLite =====
t0 = time.time()
converter = tf.lite.TFLiteConverter.from_keras_model(model_h)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = rep_imagenet
# Cho phép per-channel quantization cho Conv weights
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type  = tf.int8
converter.inference_output_type = tf.int8

tflite_model = converter.convert()
t1 = time.time()
print(f"✅ Converted to INT8 TFLite in {t1 - t0:.2f}s")

TFLITE_PATH = "model_hactiv_int8.tflite"
with open(TFLITE_PATH, "wb") as f:
    f.write(tflite_model)
print(f"📦 Saved TFLite: {TFLITE_PATH} (size={len(tflite_model)/1024/1024:.2f} MB)")

# ===== Verify operators =====
interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
interpreter.allocate_tensors()
ops = interpreter._get_ops_details()
op_names = [op.get("op_name","UNKNOWN") for op in ops]
print("\n=== Unique TFLite operators ===")
print(sorted(set(op_names)))
print("LOGISTIC count:", sum(1 for n in op_names if n == "LOGISTIC"))

in_det  = interpreter.get_input_details()[0]
out_det = interpreter.get_output_details()[0]
print("\nInput quantization:", in_det["quantization"], "dtype:", in_det["dtype"])
print("Output quantization:", out_det["quantization"], "dtype:", out_det["dtype"])
