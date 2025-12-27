import numpy as np, tensorflow as tf, tensorflow_datasets as tfds
from New_method.cell2_flow_effnetv2b0_bnless import build_efficientnetv2_b0_full_bnless
import pandas as pd

# ========= 1) Load BN-less float32 (swish/sigmoid) =========
bnless_model = build_efficientnetv2_b0_full_bnless()
bnless_model.load_weights("fused_bnless.weights.h5")
print("✅ Loaded fused_bnless.weights.h5")

# ========= 2) Load H-activation float32 (h-swish/h-sigmoid) =========
print("📂 Loading model_hactiv.keras ...")
model_h = tf.keras.models.load_model(
    "model_hactiv.keras",
    custom_objects={
        "hsigmoid": lambda x: tf.nn.relu6(x + 3.0) / 6.0,
        "hswish":  lambda x: x * (tf.nn.relu6(x + 3.0) / 6.0),
    }
)
print("✅ Loaded model_hactiv.keras")

# ========= 3) Load H-activation INT8 quantized =========
TFLITE_PATH = "model_hactiv_int8.tflite"
interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
interpreter.allocate_tensors()
in_det  = interpreter.get_input_details()[0]
out_det = interpreter.get_output_details()[0]
print(f"✅ Loaded {TFLITE_PATH}")
print("Input:", in_det["shape"], in_det["dtype"], "Quant:", in_det["quantization"])
print("Output:", out_det["shape"], out_det["dtype"], "Quant:", out_det["quantization"])

# ========= 4) Load BN-less INT8 quantized (swish/sigmoid) =========
TFLITE_PATH2 = "bnless_int8.tflite"
interpreter2 = tf.lite.Interpreter(model_path=TFLITE_PATH2)
interpreter2.allocate_tensors()
print(f"✅ Loaded {TFLITE_PATH2}")

# ========= 5) Dataset =========
def get_imagenet_v2_batch(n=300, resize=(224,224)):
    ds = tfds.load("imagenet_v2", split="test", as_supervised=True)
    ds = ds.take(n).map(
        lambda img, lab: (tf.image.resize(img, resize), lab),
        num_parallel_calls=tf.data.AUTOTUNE
    ).batch(n).prefetch(1)
    imgs, labels = next(iter(ds))
    imgs = tf.cast(imgs, tf.float32)  # vì model đã có Rescale + Normalize
    return imgs, labels

def top1_top5_from_logits(logits, labels_np):
    top1 = (np.argmax(logits, axis=-1) == labels_np).mean()
    top5_idx = np.argpartition(logits, -5, axis=1)[:, -5:]
    top5 = np.mean([lbl in row for lbl, row in zip(labels_np, top5_idx)])
    return float(top1), float(top5)

# ========= 6) Run TFLite inference =========
def run_tflite(interpreter, imgs):
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]

    preds = []
    for img in imgs:
        # input float32 [0..255] -> int8 [-128..127]
        x_q = np.round(img.numpy() / in_scale + in_zp).astype(np.int8)
        x_q = np.expand_dims(x_q, 0)
        interpreter.set_tensor(in_det["index"], x_q)
        interpreter.invoke()

        out_q = interpreter.get_tensor(out_det["index"])[0]
        logits = (out_q.astype(np.float32) - out_zp) * out_scale
        preds.append(logits)
    return np.stack(preds, axis=0)

# ========= 7) Evaluate all =========
imgs, labels = get_imagenet_v2_batch(n=300)

print("\n🔹 Evaluate BN-less float32 (swish/sigmoid)")
logits0 = bnless_model.predict(imgs, verbose=0)
t1, t5 = top1_top5_from_logits(logits0, labels.numpy())
print(f"BN-less Float32 → Top-1: {t1*100:.2f}% | Top-5: {t5*100:.2f}%")

print("\n🔹 Evaluate H-activation float32 (h-swish/h-sigmoid)")
logits1 = model_h.predict(imgs, verbose=0)
t1h, t5h = top1_top5_from_logits(logits1, labels.numpy())
print(f"H-activation Float32 → Top-1: {t1h*100:.2f}% | Top-5: {t5h*100:.2f}%")

print("\n🔹 Evaluate H-activation INT8")
logits2 = run_tflite(interpreter, imgs)
t1q, t5q = top1_top5_from_logits(logits2, labels.numpy())
print(f"H-activation INT8 → Top-1: {t1q*100:.2f}% | Top-5: {t5q*100:.2f}%")

print("\n🔹 Evaluate BN-less INT8 (swish/sigmoid)")
logits3 = run_tflite(interpreter2, imgs)
t1b, t5b = top1_top5_from_logits(logits3, labels.numpy())
print(f"BN-less INT8 → Top-1: {t1b*100:.2f}% | Top-5: {t5b*100:.2f}%")

# ========= 8) Summary Table =========
results = pd.DataFrame([
    ["BN-less Float32", t1*100, t5*100],
    ["H-activation Float32", t1h*100, t5h*100],
    ["H-activation INT8", t1q*100, t5q*100],
    ["BN-less INT8", t1b*100, t5b*100],
], columns=["Model", "Top-1 (%)", "Top-5 (%)"])

print("\n📊 Summary Results:")
print(results.to_string(index=False))
