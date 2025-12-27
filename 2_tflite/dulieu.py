#!/usr/bin/env python3
"""
inspect_tflite.py

- Load a .tflite model (default: mini_bnless_int8.tflite)
- allocate_tensors(), optionally create dummy input and invoke()
- List tensor metadata
- Dump tensors that have values to .npy files (dequantized to float if applicable)
- Save a safe JSON metadata file for each dumped tensor
- Optional: show process RSS memory if psutil installed
"""

import os
import numpy as np
import tensorflow as tf
import argparse
import json

# Optional psutil for memory reporting
try:
    import psutil
except Exception:
    psutil = None

# -----------------------
# Utility: safe conversion for JSON
# -----------------------
def to_python(x):
    """
    Convert numpy types / ndarrays and other non-JSON-native objects into JSON-serializable Python types.
    - ndarray -> list
    - numpy scalar -> python scalar via .item()
    - tuple -> list
    - list/dict -> normalized recursively
    - fallback -> str(x)
    """
    if x is None:
        return None
    # native python types
    if isinstance(x, (bool, int, float, str)):
        return x
    # numpy types
    try:
        import numpy as _np
        if isinstance(x, _np.generic):
            return x.item()
        if isinstance(x, _np.ndarray):
            return x.tolist()
    except Exception:
        pass
    # tuple/list/dict recursive
    if isinstance(x, tuple):
        return [to_python(v) for v in x]
    if isinstance(x, list):
        return [to_python(v) for v in x]
    if isinstance(x, dict):
        return {str(k): to_python(v) for k, v in x.items()}
    # fallback to string
    try:
        return str(x)
    except Exception:
        return None

# -----------------------
# TFLite helpers
# -----------------------
def load_interpreter(tflite_path, use_delegate=None):
    with open(tflite_path, "rb") as f:
        model_bytes = f.read()
    # Create interpreter; user can supply delegate logic if desired in future
    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    return interpreter

def get_all_tensor_details(interpreter):
    return interpreter.get_tensor_details()

def pretty_print_tensor_meta(t):
    name = t.get("name")
    idx = t.get("index")
    shape = t.get("shape")
    dtype = t.get("dtype")
    quant = t.get("quantization")
    print(f"- idx: {idx:3d} | name: {name:50s} | shape: {str(shape):14s} | dtype: {str(dtype):8s} | quant: {quant}")

def print_model_summary(interpreter):
    print("=== Model summary ===")
    try:
        inputs = interpreter.get_input_details()
        outputs = interpreter.get_output_details()
        print("Inputs:")
        for i in inputs:
            print(" ", i["name"], "| index:", i["index"], "| shape:", i["shape"], "| dtype:", i["dtype"], "| quant:", i.get("quantization"))
        print("Outputs:")
        for o in outputs:
            print(" ", o["name"], "| index:", o["index"], "| shape:", o["shape"], "| dtype:", o["dtype"], "| quant:", o.get("quantization"))
    except Exception as e:
        print("Không lấy được input/output details:", e)

def dequantize_if_needed(arr, quant):
    """
    If quant is (scale, zero_point), convert integer arr to float:
      float = (int - zp) * scale
    Otherwise just cast to float32.
    """
    if quant is None:
        return arr.astype(np.float32)
    scale, zp = quant
    # handle None/0 scale
    try:
        if scale is None or float(scale) == 0.0:
            return arr.astype(np.float32)
    except Exception:
        return arr.astype(np.float32)
    return (arr.astype(np.float32) - zp) * scale

def get_tensor_by_index_safe(interpreter, index):
    """
    get_tensor may raise if tensor has no backing buffer (varies by TF version).
    Return None on failure.
    """
    try:
        arr = interpreter.get_tensor(index)
        return arr
    except Exception:
        return None

def find_tensor_index_by_name(interpreter, name_substr):
    for t in interpreter.get_tensor_details():
        if name_substr in t.get("name"):
            return t.get("index")
    return None

# -----------------------
# Core: dump tensors safely
# -----------------------
def dump_all_tensors(interpreter, out_dir="tensor_dump"):
    os.makedirs(out_dir, exist_ok=True)
    details = interpreter.get_tensor_details()
    for t in details:
        idx = t["index"]
        # sanitize name for filename
        name = t["name"].replace("/", "__").replace(":", "_")
        arr = get_tensor_by_index_safe(interpreter, idx)
        if arr is None:
            print(f"[WARN] Tensor idx {idx} ({t['name']}) has no value yet (skipping).")
            continue
        quant = t.get("quantization")
        try:
            arr_float = dequantize_if_needed(arr, quant)
        except Exception as e:
            print(f"[WARN] Dequantize failed for tensor idx {idx} ({t['name']}): {e}. Using raw array cast.")
            arr_float = arr.astype(np.float32)
        out_path = os.path.join(out_dir, f"tensor_{idx:03d}__{name}.npy")
        try:
            np.save(out_path, arr_float)
        except Exception as e:
            print(f"[ERROR] Failed saving {out_path}: {e}. Skipping.")
            continue

        # Build JSON-serializable metadata
        meta = {
            "index": int(idx),
            "name": t.get("name"),
            "shape": to_python(t.get("shape")),
            "dtype": str(t.get("dtype")),
            "quantization": to_python(t.get("quantization"))
        }
        meta_path = out_path + ".meta.json"
        try:
            with open(meta_path, "w") as jf:
                json.dump(meta, jf, indent=2)
        except TypeError:
            # fallback: stringify entries
            safe_meta = {k: str(v) for k, v in meta.items()}
            with open(meta_path, "w") as jf:
                json.dump(safe_meta, jf, indent=2)
        print(f"Saved tensor {idx} -> {out_path} (dequantized to float)")

# -----------------------
# Show single tensor
# -----------------------
def show_tensor(interpreter, idx_or_name, max_elems=10):
    if isinstance(idx_or_name, int):
        idx = idx_or_name
    else:
        idx = find_tensor_index_by_name(interpreter, idx_or_name)
        if idx is None:
            print(f"No tensor found with name containing '{idx_or_name}'")
            return
    meta = None
    for t in interpreter.get_tensor_details():
        if t["index"] == idx:
            meta = t
            break
    if meta is None:
        print(f"No tensor meta for index {idx}")
        return
    arr = get_tensor_by_index_safe(interpreter, idx)
    if arr is None:
        print(f"Tensor index {idx} ({meta['name']}) has no value yet. (Try after interpreter.invoke())")
        return
    arr_f = dequantize_if_needed(arr, meta.get("quantization"))
    print(f"Tensor idx={idx} name='{meta['name']}' shape={arr.shape} dtype={arr.dtype} quant={meta.get('quantization')}")
    flat = arr_f.ravel()
    n = min(len(flat), max_elems)
    print("First", n, "elements (as float):", flat[:n])
    print("min, max, mean, std:", float(flat.min()), float(flat.max()), float(flat.mean()), float(flat.std()))

# -----------------------
# Memory report
# -----------------------
def show_process_memory():
    if psutil is None:
        print("psutil không được cài. Cài bằng: pip install psutil (tuỳ chọn).")
        return
    p = psutil.Process(os.getpid())
    mem = p.memory_info().rss / 1024**2
    print(f"RAM resident set size (RSS) của tiến trình hiện tại: {mem:.2f} MB")

# -----------------------
# Dummy input creator
# -----------------------
def make_dummy_input_for_input_detail(in_det):
    """
    Create a reasonable dummy input (float values in range [0,255]).
    Unknown dims (<=0) are replaced by 1.
    """
    shp = in_det["shape"]
    dtype = in_det["dtype"]
    # Normalize shape: replace <=0 dims with 1
    shp = [1 if (not isinstance(s, (int, np.integer)) or int(s) <= 0) else int(s) for s in shp]
    # Create float inputs in [0..255]
    x = (np.random.rand(*shp).astype(np.float32) * 255.0)
    return x

# -----------------------
# Main example run
# -----------------------
def example_run(tflite_path, input_batch=None, dump_dir="tensor_dump", auto_dummy=True):
    itp = load_interpreter(tflite_path)
    print_model_summary(itp)
    print("\n-- Gọi allocate_tensors() --")
    itp.allocate_tensors()
    print("Tổng số tensor (meta):", len(itp.get_tensor_details()))

    in_det = None
    try:
        in_det = itp.get_input_details()[0]
    except Exception:
        in_det = None

    # Decide whether to set input & invoke
    if input_batch is not None or (input_batch is None and auto_dummy and in_det is not None):
        if input_batch is None:
            sample = make_dummy_input_for_input_detail(in_det)
            print(f"→ Tạo dummy input shape {sample.shape} (float)")
        else:
            sample = input_batch
            print(f"→ Sử dụng sample-batch provided shape {sample.shape}")

        # Try resizing input to sample shape
        try:
            itp.resize_tensor_input(in_det["index"], sample.shape)
            itp.allocate_tensors()
            in_det = itp.get_input_details()[0]
            print("Input detail sau resize:", in_det)
        except Exception as e:
            print("Không thể resize input (bỏ qua nếu không cần):", e)

        # Prepare and set tensor (quantize if necessary)
        if in_det["dtype"] in (np.int8, np.uint8, np.int16):
            scale, zp = in_det.get("quantization", (None, None))
            if scale is None or float(scale) == 0.0:
                xq = sample.astype(in_det["dtype"])
            else:
                xq = np.round(sample / scale + zp)
                if in_det["dtype"] == np.int8:
                    xq = xq.clip(-128, 127).astype(np.int8)
                elif in_det["dtype"] == np.uint8:
                    xq = xq.clip(0, 255).astype(np.uint8)
                elif in_det["dtype"] == np.int16:
                    xq = xq.clip(-32768, 32767).astype(np.int16)
                else:
                    xq = xq.astype(in_det["dtype"])
            itp.set_tensor(in_det["index"], xq)
        else:
            itp.set_tensor(in_det["index"], sample.astype(np.float32))

        print("\n-- Gọi interpreter.invoke() --")
        try:
            itp.invoke()
            print("invoke() hoàn tất.")
        except Exception as e:
            print("invoke() thất bại:", e)
    else:
        print("\n(Chú ý) Không có input batch và auto_dummy bị tắt -> bỏ qua invoke().")

    # Print some tensor meta summary
    print("\n--- Một vài tensor meta (dạng summary) ---")
    for t in itp.get_tensor_details()[:30]:
        pretty_print_tensor_meta(t)

    # Dump tensors which have values
    print("\n--- Dump tất cả tensor (chỉ những tensor có giá trị) ra folder:", dump_dir, "---")
    dump_all_tensors(itp, out_dir=dump_dir)

    # Show example input & output tensors if present
    print("\n--- Ví dụ show tensor input/output ---")
    try:
        if in_det is not None:
            show_tensor(itp, in_det["index"])
        outs = itp.get_output_details()
        if len(outs):
            show_tensor(itp, outs[0]["index"])
    except Exception:
        pass

    # Memory usage
    show_process_memory()
    return itp

# -----------------------
# CLI
# -----------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect TFLite interpreter tensors and memory")
    parser.add_argument("tflite", nargs="?", default="mini_bnless_int8.tflite", help=".tflite model file path (default: mini_bnless_int8.tflite)")
    parser.add_argument("--dump-dir", default="tensor_dump", help="folder to save .npy tensors")
    parser.add_argument("--sample-batch", default=None, help="path to a .npy file containing input batch (optional). If provided, will set as input and invoke the model.")
    parser.add_argument("--no-dummy", action="store_true", help="If set, do NOT create a dummy input automatically when sample-batch is not provided.")
    args = parser.parse_args()

    sample_batch = None
    if args.sample_batch is not None:
        sample_batch = np.load(args.sample_batch)

    if not os.path.exists(args.tflite):
        print(f"Error: model file '{args.tflite}' không tồn tại trong thư mục hiện tại.")
        print("Bạn có thể đặt file mini_bnless_int8.tflite ở đây hoặc chạy: python inspect_tflite.py <path/to/model.tflite>")
    else:
        example_run(args.tflite, input_batch=sample_batch, dump_dir=args.dump_dir, auto_dummy=not args.no_dummy)
