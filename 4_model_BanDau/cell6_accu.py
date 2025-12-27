import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

# === 1) Hàm lấy batch 300 ảnh từ ImageNet-V2 ===
def get_imagenet_v2_batch(n=300, resize=(224, 224)):
    ds = tfds.load('imagenet_v2', split='test', as_supervised=True)
    ds = ds.take(n).map(
        lambda img, lab: (tf.image.resize(img, resize), lab),
        num_parallel_calls=tf.data.AUTOTUNE
    ).batch(n).prefetch(1)
    imgs, labels = next(iter(ds))
    imgs = tf.cast(imgs, tf.float32)  # [0..255]
    return imgs, labels

# === 2) Hàm tính Top-1 và Top-5 accuracy ===
def top1_top5_from_logits(logits, labels_np):
    top1 = (np.argmax(logits, axis=-1) == labels_np).mean()
    top5_idx = np.argpartition(logits, -5, axis=1)[:, -5:]
    top5 = np.mean([lbl in row for lbl, row in zip(labels_np, top5_idx)])
    return float(top1), float(top5)

# === 3) Hàm chạy inference TFLite (tự động handle int8/float) ===
def tflite_predict_all(tflite_path, batch):
    with open(tflite_path, "rb") as f:
        tflite_bytes = f.read()

    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()
    input_info  = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]

    # Resize theo batch thực tế
    interpreter.resize_tensor_input(input_info["index"], batch.shape)
    interpreter.allocate_tensors()
    input_info  = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]

    x = batch.numpy() if hasattr(batch, "numpy") else batch
    if input_info["dtype"] == np.int8:
        scale, zp = input_info["quantization"]
        xq = np.round(x / scale + zp).clip(-128, 127).astype(np.int8)
        interpreter.set_tensor(input_info["index"], xq)
    else:
        interpreter.set_tensor(input_info["index"], x.astype(np.float32))

    interpreter.invoke()
    y = interpreter.get_tensor(output_info["index"])

    if output_info["dtype"] == np.int8:
        oscale, ozp = output_info["quantization"]
        y = (y.astype(np.float32) - ozp) * oscale

    return y.astype(np.float32)

# === 4) Load dữ liệu và test ===
imgs, labels = get_imagenet_v2_batch(n=300)
# imgs, labels = get_imagenet_v2_batch(n=1)
labels_np = labels.numpy()

logits = tflite_predict_all("bnless_int8.tflite", imgs)
t1, t5 = top1_top5_from_logits(logits, labels_np)

print(f"\n🔍 Accuracy của bnless_int8.tflite trên 300 ảnh ImageNet-V2:")
print(f"Top-1: {t1*100:.2f}% | Top-5: {t5*100:.2f}%")
