#!/usr/bin/env python3
import numpy as np
import tensorflow as tf
import argparse
import os

# ===============================
# Utils đọc / ghi HEX (thập phân)
# ===============================

def read_int8_decimal(path):
    """
    Đọc file hex chứa số THẬP PHÂN, mỗi dòng 1 giá trị int8
    """
    data = np.loadtxt(path, dtype=np.int32)
    data[data > 127] -= 256
    return data.astype(np.int8)

def write_int8_decimal(path, data):
    """
    Ghi tensor int8 ra file hex dạng THẬP PHÂN
    """
    flat = data.flatten()
    with open(path, "w") as f:
        for v in flat:
            f.write(f"{int(v)}\n")

# ===============================
# Main
# ===============================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to .tflite model")
    parser.add_argument("--ifm_hex", type=str, default="hex/ifm.hex", help="Input IFM hex file (decimal int8)")
    parser.add_argument("--out_hex", type=str, default="hex/ofm.hex", help="Output OFM hex file (decimal int8)")
    parser.add_argument("--ifm_h", type=int, required=True)
    parser.add_argument("--ifm_w", type=int, required=True)
    parser.add_argument("--ifm_c", type=int, required=True)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    # ===============================
    # Load IFM
    # ===============================
    ifm_flat = read_int8_decimal(args.ifm_hex)
    expected_len = args.ifm_h * args.ifm_w * args.ifm_c
    if ifm_flat.size != expected_len:
        raise ValueError(f"IFM size mismatch: got {ifm_flat.size}, expected {expected_len}")

    ifm = ifm_flat.reshape((1, args.ifm_h, args.ifm_w, args.ifm_c))

    # ===============================
    # Load TFLite model
    # ===============================
    interpreter = tf.lite.Interpreter(
        model_path=args.model,
        experimental_preserve_all_tensors=False
    )
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    if args.verbose:
        print("Input details:", input_details)
        print("Output details:", output_details)

    input_index = input_details[0]["index"]
    input_dtype = input_details[0]["dtype"]

    # ===============================
    # Feed IFM
    # ===============================
    if input_dtype == np.int8:
        input_tensor = ifm.astype(np.int8)
    elif input_dtype == np.uint8:
        # map int8 [-128,127] -> uint8 [0,255]
        input_tensor = (ifm.astype(np.int32) + 128).astype(np.uint8)
    else:
        raise RuntimeError(f"Unsupported input dtype: {input_dtype}")

    interpreter.set_tensor(input_index, input_tensor)

    # ===============================
    # Run inference
    # ===============================
    interpreter.invoke()

    # ===============================
    # Get OFM
    # ===============================
    output_index = output_details[0]["index"]
    ofm = interpreter.get_tensor(output_index)
    output_dtype = output_details[0]["dtype"]

    if output_dtype == np.int8:
        ofm_int8 = ofm.astype(np.int8)
    elif output_dtype == np.uint8:
        ofm_int8 = (ofm.astype(np.int32) - 128).astype(np.int8)
    else:
        raise RuntimeError(f"Unsupported output dtype: {output_dtype}")

    # Remove batch dim
    ofm_int8 = ofm_int8.squeeze(axis=0)

    # ===============================
    # Write OFM
    # ===============================
    os.makedirs(os.path.dirname(args.out_hex) or ".", exist_ok=True)
    write_int8_decimal(args.out_hex, ofm_int8)

    print(f"[OK] OFM written to {args.out_hex}")
    print(f"     Shape: {ofm_int8.shape}, dtype: int8")

if __name__ == "__main__":
    main()
