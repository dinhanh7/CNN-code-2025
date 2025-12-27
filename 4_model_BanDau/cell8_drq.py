#!/usr/bin/env python3
"""
inspect_tflite_quant.py

Usage:
    python3 inspect_tflite_quant.py model.tflite

What it does:
 - Loads a TFLite model with the TFLite Interpreter
 - Lists tensor details and identifies quantized tensors (scales/zero_points)
 - Tries to read op list (interpreter._get_ops_details)
 - For each op, prints inputs/outputs and detects:
     - explicit QUANTIZE/DEQUANTIZE ops
     - transitions: quantized -> float (dequantize), float -> quantized (quantize)
     - quantized -> quantized but different scale/zero_point => likely requantize
"""
import sys
import argparse
import numpy as np

def get_quant_info(t):
    # t: tensor detail dict from interpreter.get_tensor_details()
    # returns (is_quant, dtype, scales, zero_points)
    scales = []
    zero_points = []
    dtype = t.get('dtype', None) or t.get('type', None)
    # TF versions vary: older: 'quantization' tuple (scale, zero_point)
    q = t.get('quantization', None)
    if q and isinstance(q, (list, tuple)) and len(q) >= 1:
        scale = q[0]
        zp = q[1] if len(q) > 1 else 0
        if isinstance(scale, (float,)) and scale != 0.0:
            return True, dtype, [scale], [int(zp)]
    # Newer TF: 'quantization_parameters'
    qp = t.get('quantization_parameters', None)
    if qp:
        scales = list(qp.get('scales', []) or [])
        zero_points = list(qp.get('zero_points', []) or [])
        if len(scales) > 0 and any([s != 0.0 for s in scales]):
            return True, dtype, scales, zero_points
    # fallback: if tensor dtype is int8/uint8 and there is some scale info in name/other
    if dtype is not None and ('int8' in str(dtype).lower() or 'uint8' in str(dtype).lower()):
        # could be quantized but no params (rare). treat as quantized with unknown scale
        return True, dtype, [], []
    return False, dtype, scales, zero_points

def short_quant_str(scales, zps):
    if not scales:
        return "no-scale"
    if len(scales) == 1:
        return f"scale={scales[0]:g}, zp={zps[0] if zps else 'n/a'}"
    return f"per-channel scales={len(scales)}"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", help="Path to .tflite")
    args = p.parse_args()

    # try imports
    Interpreter = None
    try:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
        tf_ver = tf.__version__
    except Exception:
        try:
            import tflite_runtime.interpreter as tflite_runtime
            Interpreter = tflite_runtime.Interpreter
            tf_ver = "tflite-runtime"
        except Exception as e:
            print("Require tensorflow or tflite_runtime. Install one of them.")
            print("Error:", e)
            sys.exit(1)

    print(f"Using Interpreter from {tf_ver}")
    interp = Interpreter(model_path=args.model)
    interp.allocate_tensors()

    tensor_details = interp.get_tensor_details()
    tensor_by_index = {t['index']: t for t in tensor_details}

    print("\n=== Tensor list (quantized tensors marked) ===")
    for t in tensor_details:
        idx = t['index']
        name = t.get('name', '')
        shape = t.get('shape', None)
        is_quant, dtype, scales, zps = get_quant_info(t)
        dtype_str = str(dtype)
        mark = "QUANT" if is_quant else "float"
        qstr = short_quant_str(scales, zps) if is_quant else ""
        print(f"[{idx:3}] {name:40.40} shape={shape} dtype={dtype_str:10} => {mark} {qstr}")

    # Try to get op list (private API exists in many TF versions)
    ops = None
    get_ops = getattr(interp, "_get_ops_details", None)
    if callable(get_ops):
        try:
            ops = get_ops()
        except Exception:
            ops = None

    if ops is None:
        print("\nWARNING: interpreter._get_ops_details() not available on this runtime.")
        print("You can still inspect tensors above; consider using Netron or the flatbuffer schema to list operators.")
        return

    print("\n=== Ops (and detected quant/float transitions) ===")
    for i, op in enumerate(ops):
        op_name = op.get('op_name', op.get('builtin_code', 'UNK'))
        inputs = op.get('inputs', []) or op.get('input_tensors', [])
        outputs = op.get('outputs', []) or op.get('output_tensors', [])
        print(f"\nOp#{i:03} : {op_name}")
        # print inputs
        for j, ti in enumerate(inputs):
            t = tensor_by_index.get(ti)
            if t is None:
                print(f"   in[{j}] idx={ti}  (not found in tensor list)")
                continue
            is_q, dtype, scales, zps = get_quant_info(t)
            print(f"   in[{j}] idx={ti:3} name={t.get('name','')[:40]:40} dtype={dtype} quant={is_q} {short_quant_str(scales,zps)}")
        # print outputs
        for j, to in enumerate(outputs):
            t = tensor_by_index.get(to)
            if t is None:
                print(f"   out[{j}] idx={to}  (not found in tensor list)")
                continue
            is_q, dtype, scales, zps = get_quant_info(t)
            print(f"   out[{j}] idx={to:3} name={t.get('name','')[:40]:40} dtype={dtype} quant={is_q} {short_quant_str(scales,zps)}")

        # Detect transitions:
        # - any input quantized and any output float -> dequantize
        any_in_quant = False
        any_out_quant = False
        in_scales = []
        out_scales = []
        for ti in inputs:
            t = tensor_by_index.get(ti)
            if t:
                is_q, _, s, _ = get_quant_info(t)
                if is_q:
                    any_in_quant = True
                    in_scales.append(tuple(s))
        for to in outputs:
            t = tensor_by_index.get(to)
            if t:
                is_q, _, s, _ = get_quant_info(t)
                if is_q:
                    any_out_quant = True
                    out_scales.append(tuple(s))

        if any_in_quant and not any_out_quant:
            print("   >>> Transition detected: quantized input -> float output  => DEQUANTIZE (explicit or implicit)")
        if not any_in_quant and any_out_quant:
            print("   >>> Transition detected: float input -> quantized output  => QUANTIZE")
        if any_in_quant and any_out_quant:
            # if quant->quant but scales differ => requantize likely
            # compare first scale lists (if per-tensor)
            need_requant = False
            for ins in in_scales:
                for outs in out_scales:
                    if ins != outs:
                        need_requant = True
            if need_requant:
                print("   >>> Transition detected: quantized input -> quantized output but different scale/zero_point => REQUANTIZE (or internal rescale)")

        # Also explicitly call out QUANTIZE/DEQUANTIZE ops:
        if str(op_name).upper().find("DEQUANT") >= 0:
            print("   >>> This op is an explicit DEQUANTIZE op.")
        if str(op_name).upper().find("QUANT") >= 0 and str(op_name).upper().find("DEQUANT") < 0:
            print("   >>> This op is an explicit QUANTIZE op.")

if __name__ == "__main__":
    main()
