#!/usr/bin/env python3
"""
build_conv1_from_hex.py

Tạo 1-layer Conv2D TFLite từ các file hex (giá trị thập phân).
Đọc:
 - ifm.hex            (int8)
 - ifm_scale.hex      (float)
 - ifm_zp.hex         (int8)
 - weight_01.hex      (int8)  (layout assumed  H W Cin Cout)
 - weight_01_scale.hex (float) (per-channel: length = Cout) OR single value
 - weight_01_zp.hex   (int8)   (per-channel or single)
 - bias_01.hex        (int32)
 - ofm_layer01_scale.hex (float)
 - ofm_layer01_zp.hex (int8)
 -> Sinh conv1_from_hex.tflite và ofm_from_tflite.hex (int8 decimal)

Ghi chú:
 - Các file hex được hiểu là "giá trị thập phân" mỗi dòng 1 giá trị (không phải chuỗi hex "0x...").
 - Weight layout phải match: 3 3 Cin Cout (nếu khác, hãy điều chỉnh khi gọi).
"""

import os
import argparse
import numpy as np
import tensorflow as tf

def read_int8_decimal(path):
    a = np.loadtxt(path, dtype=np.int64)  # read as ints
    # convert to signed int8
    a = a.astype(np.int32)
    # If values are >127 assume decimal representation unsigned -> convert to signed
    a[a > 127] -= 256
    return a.astype(np.int8)

def read_int32_decimal(path):
    return np.loadtxt(path, dtype=np.int32)

def read_float_decimal(path):
    return np.loadtxt(path, dtype=np.float32)

def maybe_read_scalar_float(path):
    v = read_float_decimal(path)
    return float(np.array(v).reshape(-1)[-1])

def maybe_read_scalar_int8(path):
    arr = read_int8_decimal(path)
    return int(arr.reshape(-1)[-1])

def main():
    parser = argparse.ArgumentParser(description="Build 1-layer Conv2D tflite from hex files (decimal values).")
    parser.add_argument("--hex_dir", type=str, default="hex", help="Directory containing hex files")
    parser.add_argument("--ifm_h", type=int, required=True, help="IFM height")
    parser.add_argument("--ifm_w", type=int, required=True, help="IFM width")
    parser.add_argument("--ifm_c", type=int, required=True, help="IFM channels (Cin)")
    parser.add_argument("--filters", type=int, required=True, help="Number of output filters (Cout)")
    parser.add_argument("--kernel_h", type=int, default=3, help="Kernel height")
    parser.add_argument("--kernel_w", type=int, default=3, help="Kernel width")
    parser.add_argument("--stride", type=int, default=1, help="Conv stride")
    parser.add_argument("--padding", type=str, default="same", choices=["same","valid"], help="Padding")
    parser.add_argument("--out_tflite", type=str, default="conv1_from_hex.tflite", help="Output tflite filename")
    parser.add_argument("--out_ofm_hex", type=str, default="hex/ofm_from_tflite.hex", help="Output OFM hex (decimal) filename")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    hex_dir = args.hex_dir
    H = args.ifm_h; W = args.ifm_w; C = args.ifm_c; Cout = args.filters
    KH = args.kernel_h; KW = args.kernel_w
    stride = args.stride
    padding = args.padding

    # --- file paths (expected names) ---
    f_ifm       = os.path.join(hex_dir, "ifm.hex")
    f_ifm_scale = os.path.join(hex_dir, "ifm_scale.hex")
    f_ifm_zp    = os.path.join(hex_dir, "ifm_zp.hex")

    f_w         = os.path.join(hex_dir, "weight_01.hex")
    f_w_scale   = os.path.join(hex_dir, "weight_01_scale.hex")
    f_w_zp      = os.path.join(hex_dir, "weight_01_zp.hex")

    f_bias      = os.path.join(hex_dir, "bias_01.hex")
    f_bias_scale= os.path.join(hex_dir, "bias_01_scale.hex")  # optional
    f_bias_zp   = os.path.join(hex_dir, "bias_01_zp.hex")     # optional

    f_ofm_scale = os.path.join(hex_dir, "ofm_layer01_scale.hex")
    f_ofm_zp    = os.path.join(hex_dir, "ofm_layer01_zp.hex")

    # --- Read files ---
    if not os.path.exists(f_ifm):
        raise FileNotFoundError(f"{f_ifm} not found")
    if not os.path.exists(f_w):
        raise FileNotFoundError(f"{f_w} not found")
    if not os.path.exists(f_bias):
        raise FileNotFoundError(f"{f_bias} not found")

    if args.verbose:
        print("Reading files...")

    # IFM int8 -> shape (H, W, C)
    ifm_int8_flat = read_int8_decimal(f_ifm)
    expected_ifm_len = H * W * C
    if ifm_int8_flat.size != expected_ifm_len:
        raise ValueError(f"IFM length mismatch: got {ifm_int8_flat.size}, expected {expected_ifm_len}")
    ifm_int8 = ifm_int8_flat.reshape((H, W, C))

    # Scales & zps
    if os.path.exists(f_ifm_scale):
        ifm_scale = maybe_read_scalar_float(f_ifm_scale)
    else:
        raise FileNotFoundError(f"{f_ifm_scale} missing")

    if os.path.exists(f_ifm_zp):
        ifm_zp = maybe_read_scalar_int8(f_ifm_zp)
    else:
        # default 0
        ifm_zp = 0

    # Weight
    w_int8_flat = read_int8_decimal(f_w)
    expected_w_len = KH * KW * C * Cout
    if w_int8_flat.size != expected_w_len:
        raise ValueError(f"Weight length mismatch: got {w_int8_flat.size}, expected {expected_w_len} (KH*KW*Cin*Cout)")
    weight_int8 = w_int8_flat.reshape((KH, KW, C, Cout))

    # weight scales may be per-channel (Cout) or single value
    if os.path.exists(f_w_scale):
        w_scale_all = np.loadtxt(f_w_scale, dtype=np.float32)
        # if single value then broadcast
        if w_scale_all.size == 1:
            weight_scale = np.repeat(float(w_scale_all), Cout)
        elif w_scale_all.size == Cout:
            weight_scale = np.array(w_scale_all, dtype=np.float32).reshape((Cout,))
        else:
            raise ValueError(f"weight_01_scale.hex length {w_scale_all.size} not compatible with Cout={Cout}")
    else:
        raise FileNotFoundError(f"{f_w_scale} missing")

    if os.path.exists(f_w_zp):
        w_zp_arr = read_int8_decimal(f_w_zp)
        if w_zp_arr.size == 1:
            weight_zp = np.repeat(int(w_zp_arr[0]), Cout)
        elif w_zp_arr.size == Cout:
            weight_zp = w_zp_arr.astype(np.int8)
        else:
            raise ValueError("weight_01_zp.hex length mismatch")
    else:
        # default zero
        weight_zp = np.zeros((Cout,), dtype=np.int8)

    # Bias
    bias_int32 = read_int32_decimal(f_bias)
    if bias_int32.size != Cout:
        raise ValueError(f"Bias length mismatch: got {bias_int32.size}, expected {Cout}")

    # Optional bias scale/zp - but we'll compute bias_float using ifm_scale * weight_scale
    # Check user provided bias_scale if any - not used directly here
    if os.path.exists(f_bias_scale):
        bias_scale_file = np.loadtxt(f_bias_scale, dtype=np.float32)
    if os.path.exists(f_bias_zp):
        bias_zp_file = read_int8_decimal(f_bias_zp)

    # ofm quant params (we'll read for info)
    ofm_scale = maybe_read_scalar_float(f_ofm_scale) if os.path.exists(f_ofm_scale) else None
    ofm_zp = maybe_read_scalar_int8(f_ofm_zp) if os.path.exists(f_ofm_zp) else 0

    if args.verbose:
        print(f"IFM scale: {ifm_scale}, zp: {ifm_zp}")
        print(f"Weight scale: {weight_scale.shape} (per-channel), weight_zp shape: {weight_zp.shape}")
        print(f"Bias int32 len {bias_int32.shape}, ofm_scale: {ofm_scale}, ofm_zp: {ofm_zp}")

    # --- Dequantize to float (to set Keras weights) ---
    # ifm_float shape (H, W, C)
    ifm_float = (ifm_int8.astype(np.float32) - float(ifm_zp)) * float(ifm_scale)

    # weight_float shape (KH, KW, C, Cout)
    weight_float = np.zeros_like(weight_int8, dtype=np.float32)
    for oc in range(Cout):
        weight_float[..., oc] = (weight_int8[..., oc].astype(np.float32) - float(weight_zp[oc])) * float(weight_scale[oc])

    # bias_float: bias_int32 is usually in accumulator scale: bias_float = bias_int32 * (ifm_scale * weight_scale)
    bias_float = np.zeros((Cout,), dtype=np.float32)
    for oc in range(Cout):
        bias_float[oc] = bias_int32[oc].astype(np.float32) * (ifm_scale * weight_scale[oc])

    if args.verbose:
        print("Dequantization done. Building Keras model...")

    # --- Build Keras model ---
    tf.keras.backend.clear_session()
    inp = tf.keras.Input(shape=(H, W, C), dtype=tf.float32, name="input_layer")
    conv = tf.keras.layers.Conv2D(filters=Cout,
                                  kernel_size=(KH, KW),
                                  strides=(stride, stride),
                                  padding=padding,
                                  use_bias=True,
                                  name="conv_from_hex")(inp)
    model = tf.keras.Model(inputs=inp, outputs=conv)

    # Set weights (float)
    model.layers[1].set_weights([weight_float.astype(np.float32), bias_float.astype(np.float32)])

    if args.verbose:
        print("Model built. Converting to TFLite (INT8 full integer quantization)...")
    # --- TFLite conversion (full integer) ---
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    # Representative dataset yields float inputs similar to training input
    def rep_gen():
        # yield a few samples; we only have one IFM
        arr = ifm_float.astype(np.float32)
        for _ in range(5):
            yield [arr[np.newaxis, ...]]
    converter.representative_dataset = rep_gen

    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    try:
        tflite_model = converter.convert()
    except Exception as e:
        print("Converter failed:", e)
        raise

    # write tflite
    with open(args.out_tflite, "wb") as f:
        f.write(tflite_model)
    print(f"Wrote TFLite model to {args.out_tflite}")

    # --- Run interpreter to get OFM (int8) ---
    interpreter = tf.lite.Interpreter(model_path=args.out_tflite)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    if args.verbose:
        print("Input details:", input_details)
        print("Output details:", output_details)

    # Prepare int8 IFM to feed interpreter: interpreter expects int8 input with proper quant params
    in_index = input_details[0]['index']
    # The IFM provided is int8 already (ifm_int8), but interpreter may expect shape (1,H,W,C)
    in_tensor = ifm_int8.reshape((1, H, W, C)).astype(np.int8)
    # Some TF runtimes expect np.int8, some np.uint8 depending on quantization; input_details dtype tells us
    if input_details[0]['dtype'] == np.int8:
        pass
    elif input_details[0]['dtype'] == np.uint8:
        # convert range: int8 (-128..127) -> uint8 (0..255) by adding 128
        in_tensor = (in_tensor.astype(np.int32) + 128).astype(np.uint8)
    else:
        # fallback: feed dequantized float
        in_tensor = ifm_float[np.newaxis, ...].astype(np.float32)

    interpreter.set_tensor(in_index, in_tensor)
    interpreter.invoke()
    out_index = output_details[0]['index']
    ofm_out = interpreter.get_tensor(out_index)  # shape (1, Hout, Wout, Cout)

    # Convert output to int8 decimal representation for writing
    # If interpreter output dtype is uint8 map back to int8 space
    odtype = output_details[0]['dtype']
    if odtype == np.int8:
        ofm_int8 = ofm_out.reshape(-1).astype(np.int8)
    elif odtype == np.uint8:
        tmp = ofm_out.reshape(-1).astype(np.uint8).astype(np.int32) - 128
        ofm_int8 = tmp.astype(np.int8)
    else:
        # If output is float (shouldn't if full int8), requantize manually using ofm_scale/ofm_zp if available
        if ofm_scale is None:
            raise RuntimeError("Output is float but ofm scale not provided; can't produce int8 hex.")
        ofm_rounded = np.round(ofm_out / ofm_scale + ofm_zp).astype(np.int32)
        ofm_clipped = np.clip(ofm_rounded, -128, 127).astype(np.int8)
        ofm_int8 = ofm_clipped.reshape(-1)

    # Reshape to Hout,Wout,Cout
    Hout = (H - KH + (0 if padding=='valid' else KH-1) + stride) // stride if padding=='same' else (H - KH)//stride + 1
    Wout = (W - KW + (0 if padding=='valid' else KW-1) + stride) // stride if padding=='same' else (W - KW)//stride + 1
    try:
        ofm_int8_reshaped = ofm_int8.reshape((Hout, Wout, Cout))
    except Exception:
        # fallback use interpreter output shape
        ofm_int8_reshaped = ofm_int8.reshape(interpreter.get_tensor(output_details[0]['index']).shape[1:])

    # Write OFM decimal values line by line
    os.makedirs(os.path.dirname(args.out_ofm_hex) or ".", exist_ok=True)
    with open(args.out_ofm_hex, "w") as f:
        flat = ofm_int8_reshaped.flatten()
        for v in flat:
            f.write(f"{int(v)}\n")

    print(f"Wrote OFM int8 decimal to {args.out_ofm_hex}")
    print("Done.")

if __name__ == "__main__":
    main()
