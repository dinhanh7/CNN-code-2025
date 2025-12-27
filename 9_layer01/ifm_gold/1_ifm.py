#!/usr/bin/env python3
"""
Save first CONV_2D IFM from a TFLite model as unsigned HEX bytes (one byte per line, two uppercase hex chars).
Defaults to "bnless_int8.tflite" in the current directory and writes to ./hex/ifm.hex.

Usage:
    python save_ifm_unsigned_hex.py                        # use defaults
    python save_ifm_unsigned_hex.py --model my.tflite --out hex_dir --op-index 0

The script will look for the first CONV_2D op by default; you can also pick a specific CONV_2D occurrence with --op-index.
It saves a small .meta.txt next to the .hex to make debugging easier.
"""
import os
import argparse
import numpy as np
import tensorflow as tf


def qparams_of(td):
    if td is None: return None
    qp = td.get('quantization_parameters', {}) or {}
    s  = qp.get('scales', None)
    zp = qp.get('zero_points', None)
    ax = qp.get('quantized_dimension', None)
    s  = None if s  is None else [float(x) for x in np.array(s).reshape(-1)]
    zp = None if zp is None else [int(x)   for x in np.array(zp).reshape(-1)]
    ax = None if ax is None else int(ax)
    stuple, ztuple = td.get('quantization', (None, None))
    return {
        "scales": s, "zero_points": zp, "axis": ax,
        "scale_tuple": None if stuple is None else float(stuple),
        "zp_tuple": None if ztuple is None else int(ztuple),
    }


def save_ifm_as_unsigned_hex(interpreter, ops, tensor_by_idx, out_dir, filename="ifm.hex", conv_index=0):
    os.makedirs(out_dir, exist_ok=True)
    hex_path = os.path.join(out_dir, filename)
    meta_path = hex_path + ".meta.txt"

    # Collect all CONV_2D ops
    conv_ops = [(i, op) for i, op in enumerate(ops) if op.get('op_name') == 'CONV_2D']
    if not conv_ops:
        raise RuntimeError("No CONV_2D op found in the model")
    if conv_index < 0 or conv_index >= len(conv_ops):
        raise ValueError(f"conv_index out of range: {conv_index} (found {len(conv_ops)} CONV_2D ops)")

    op_id, conv_op = conv_ops[conv_index]
    in_ids = list(conv_op.get('inputs', []))
    if len(in_ids) < 1:
        raise RuntimeError("Selected CONV_2D has no inputs")

    td_ifm0 = tensor_by_idx.get(int(in_ids[0]))
    if td_ifm0 is None:
        raise RuntimeError("Cannot find tensor detail for IFM")

    try:
        arr_ifm = interpreter.get_tensor(td_ifm0['index'])
    except Exception as e:
        raise RuntimeError(f"Unable to read IFM tensor: {e}")

    if arr_ifm is None:
        raise RuntimeError("IFM is empty")

    dtype = getattr(arr_ifm, 'dtype', None)

    # Convert to unsigned bytes (0..255)
    if np.issubdtype(dtype, np.integer):
        arr_bytes = (arr_ifm.astype(np.int64) & 0xFF).astype(np.uint8)
    elif np.issubdtype(dtype, np.floating):
        qi = qparams_of(td_ifm0)
        if qi is not None and qi.get('scale_tuple') is not None and qi.get('zp_tuple') is not None:
            s = float(qi['scale_tuple']); zp = int(qi['zp_tuple'])
            q = np.round(arr_ifm / s + zp).astype(np.int64)
            arr_bytes = (q & 0xFF).astype(np.uint8)
        elif qi is not None and qi.get('scales') and qi.get('zero_points'):
            s = float(qi['scales'][0]); zp = int(qi['zero_points'][0])
            q = np.round(arr_ifm / s + zp).astype(np.int64)
            arr_bytes = (q & 0xFF).astype(np.uint8)
        else:
            q = np.round(arr_ifm).astype(np.int64)
            arr_bytes = np.clip(q, 0, 255).astype(np.uint8)
    else:
        arr_bytes = (arr_ifm.astype(np.int64) & 0xFF).astype(np.uint8)

    flat = arr_bytes.flatten(order='C')

    with open(hex_path, 'w', encoding='utf-8') as hf:
        for v in flat:
            hf.write(f"{int(v):02X}\n")

    with open(meta_path, 'w', encoding='utf-8') as mf:
        mf.write(f"model: {os.path.basename(interpreter._get_model_details()['file_name']) if hasattr(interpreter, '_get_model_details') else 'unknown'}\n")
        mf.write(f"op_id: {op_id}\n")
        mf.write(f"op_name: CONV_2D\n")
        mf.write(f"conv_index_in_model: {conv_index}\n")
        mf.write(f"ifm_tensor_index: {td_ifm0.get('index')}\n")
        mf.write(f"ifm_name: {td_ifm0.get('name')}\n")
        mf.write(f"shape: {list(arr_ifm.shape)}\n")
        mf.write(f"dtype: {str(dtype)}\n")
        mf.write(f"quant: {qparams_of(td_ifm0)}\n")

    return hex_path, meta_path


def main():
    parser = argparse.ArgumentParser(description='Save first CONV_2D IFM as unsigned hex from a TFLite model')
    parser.add_argument('--model', '-m', default='bnless_int8.tflite', help='Path to tflite model (default: bnless_int8.tflite)')
    parser.add_argument('--out', '-o', default='./hex', help='Output directory (default: ./hex)')
    parser.add_argument('--file', '-f', default='ifm.hex', help='Output hex filename (default: ifm.hex)')
    parser.add_argument('--conv-index', '-c', type=int, default=0, help='Which CONV_2D occurrence to use (0 = first)')
    args = parser.parse_args()

    if not os.path.exists(args.model):
        raise SystemExit(f"Model file not found: {args.model}")

    interpreter = tf.lite.Interpreter(model_path=args.model, experimental_preserve_all_tensors=True)
    interpreter.allocate_tensors()

    tensor_details = interpreter.get_tensor_details()
    tensor_by_idx = {t['index']: t for t in tensor_details}
    ops = interpreter._get_ops_details()

    hex_path, meta_path = save_ifm_as_unsigned_hex(interpreter, ops, tensor_by_idx, args.out, filename=args.file, conv_index=args.conv_index)
    print(f"Saved HEX -> {hex_path}")
    print(f"Saved META -> {meta_path}")


if __name__ == '__main__':
    main()
