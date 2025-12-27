# ===== Convert Keras -> TFLite (FP32) + Quantize INT8 và đánh giá Top-1/Top-5 =====
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from New_method.cell2_flow_effnetv2b0_bnless import build_efficientnetv2_b0_full_bnless

# ===== 1) Khởi tạo model BN-less và load trọng số fused =====
target_model = build_efficientnetv2_b0_full_bnless()
target_model.load_weights("fused_bnless.weights.h5")
print("✅ Loaded BN-less model with fused weights")

# ===== 2) Hàm lấy batch ImageNet-V2 để test =====
def get_imagenet_v2_batch(n=300, resize=(224,224)):
    ds = tfds.load('imagenet_v2', split='test', as_supervised=True)
    ds = ds.take(n).map(
        lambda img, lab: (tf.image.resize(img, resize), lab),
        num_parallel_calls=tf.data.AUTOTUNE
    ).batch(n).prefetch(1)
    imgs, labels = next(iter(ds))
    imgs = tf.cast(imgs, tf.float32)  # giữ [0..255], vì model có Rescaling + Normalization bên trong
    return imgs, labels

imgs, labels = get_imagenet_v2_batch()
labels_np = labels.numpy()

# ===== 3) Hàm tính Top-1 / Top-5 =====
def top1_top5_from_logits(logits, labels_np):
    top1 = (np.argmax(logits, axis=-1) == labels_np).mean()
    top5_idx = np.argpartition(logits, -5, axis=1)[:, -5:]
    top5 = np.mean([lbl in row for lbl, row in zip(labels_np, top5_idx)])
    return float(top1), float(top5)

# ===== 4) Convert sang TFLite FP32 =====
converter_fp32 = tf.lite.TFLiteConverter.from_keras_model(target_model)
tflite_fp32_model = converter_fp32.convert()
with open("bnless_fp32.tflite", "wb") as f:
    f.write(tflite_fp32_model)
print("✅ Saved bnless_fp32.tflite")

# ===== 5) Convert sang TFLite INT8 =====
def representative_gen():
    for i in range(min(128, imgs.shape[0])):  # dùng ~128 mẫu để calibrate
        yield [np.expand_dims(imgs[i].numpy(), 0).astype(np.float32)]

converter_int8 = tf.lite.TFLiteConverter.from_keras_model(target_model)
converter_int8.optimizations = [tf.lite.Optimize.DEFAULT]
converter_int8.representative_dataset = representative_gen
converter_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter_int8.inference_input_type = tf.int8
converter_int8.inference_output_type = tf.int8

try:
    tflite_int8_model = converter_int8.convert()
    with open("bnless_int8.tflite", "wb") as f:
        f.write(tflite_int8_model)
    int8_mode = "full-int8"
    print("✅ Saved bnless_int8.tflite")
except Exception as e:
    print("[INT8] Full-int8 thất bại, fallback sang dynamic-range:", e)
    converter_dr = tf.lite.TFLiteConverter.from_keras_model(target_model)
    converter_dr.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_int8_model = converter_dr.convert()
    with open("bnless_dynamic_range.tflite", "wb") as f:
        f.write(tflite_int8_model)
    int8_mode = "dynamic-range"
    print("✅ Saved bnless_dynamic_range.tflite")

# ===== 6) Hàm inference TFLite =====
def tflite_predict_all(tflite_bytes, batch):
    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()
    input_info  = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]

    interpreter.resize_tensor_input(input_info["index"], batch.shape)
    interpreter.allocate_tensors()
    input_info  = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]

    if input_info["dtype"] == np.int8:
        scale, zp = input_info["quantization"]
        xq = np.round(batch / scale + zp).clip(-128,127).astype(np.int8)
        interpreter.set_tensor(input_info["index"], xq)
    else:
        interpreter.set_tensor(input_info["index"], batch.astype(np.float32))

    interpreter.invoke()
    y = interpreter.get_tensor(output_info["index"])

    if output_info["dtype"] == np.int8:
        oscale, ozp = output_info["quantization"]
        y = (y.astype(np.float32) - ozp) * oscale
    return y.astype(np.float32)

# ===== 7) Đánh giá =====
# Keras baseline
logits_keras = target_model.predict(imgs, verbose=0)
t1, t5 = top1_top5_from_logits(logits_keras, labels_np)

# TFLite FP32
logits_tfl_fp32 = tflite_predict_all(tflite_fp32_model, imgs.numpy())
t1_fp32, t5_fp32 = top1_top5_from_logits(logits_tfl_fp32, labels_np)

# TFLite INT8 (hoặc dynamic-range)
logits_tfl_int8 = tflite_predict_all(tflite_int8_model, imgs.numpy())
t1_int8, t5_int8 = top1_top5_from_logits(logits_tfl_int8, labels_np)

print("\n=== Độ chính xác trên 300 ảnh ImageNet-V2 ===")
print(f"[Keras FP32]         Top-1: {t1*100:.2f}% | Top-5: {t5*100:.2f}%")
print(f"[TFLite FP32]        Top-1: {t1_fp32*100:.2f}% | Top-5: {t5_fp32*100:.2f}%")
print(f"[TFLite {int8_mode}] Top-1: {t1_int8*100:.2f}% | Top-5: {t5_int8*100:.2f}%")
