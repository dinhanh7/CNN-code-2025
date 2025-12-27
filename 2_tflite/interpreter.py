# dump_tflite_interpreter.py
import argparse
import json
import sys
import tensorflow as tf
import numpy as np

def jdump(obj):
    return json.dumps(obj, indent=2, ensure_ascii=False)

def fmt_quant(q):
    if isinstance(q, tuple) and len(q) == 2:
        scale, zp = q
        if scale in ((), 0.0, 0) or scale is None:
            return None
        try:
            zp = int(zp)
        except Exception:
            pass
        return {"scale": float(scale), "zero_point": zp}
    return None

def fmt_qparams(qp):
    if not qp:
        return None
    scales = qp.get("scales")
    zps = qp.get("zero_points")
    qdim = qp.get("quantized_dimension")
    if scales is None or len(scales) == 0:
        return None
    def tolist(x):
        try:
            return x.tolist()
        except Exception:
            return list(x)
    out = {
        "per_channel": (len(scales) > 1),
        "scales": tolist(scales),
        "zero_points": tolist(zps) if zps is not None else None,
        "quantized_dimension": int(qdim) if qdim is not None else None,
    }
    return out

def summarize_io(details):
    rows = []
    for d in details:
        rows.append({
            "name": d.get("name"),
            "index": d.get("index"),
            "shape": d.get("shape").tolist() if hasattr(d.get("shape"), "tolist") else d.get("shape"),
            "dtype": str(d.get("dtype")),
            "quantization": fmt_quant(d.get("quantization")),
            "sparsity": bool(d.get("sparsity_parameters")) if "sparsity_parameters" in d else False,
        })
    return rows

def dump(model_path, out_path, verbose=False):
    lines = []
    p = lines.append

    p(f"== TensorFlow version: {tf.__version__}")
    p(f"== Model: {model_path}")

    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()

    # Signatures
    try:
        sigs = interpreter.get_signature_list()
    except Exception:
        sigs = {}
    p("\n== Signatures ==")
    p(jdump(sigs if sigs else {}))

    # IO
    in_details = interpreter.get_input_details()
    out_details = interpreter.get_output_details()
    p("\n== Inputs ==")
    p(jdump(summarize_io(in_details)))
    p("\n== Outputs ==")
    p(jdump(summarize_io(out_details)))

    # All tensors
    tds = interpreter.get_tensor_details()
    p(f"\n== All Tensors == (count={len(tds)})")
    limit = len(tds) if verbose else min(50, len(tds))  # mặc định in tối đa 50 tensor
    for i, t in enumerate(tds[:limit]):
        rec = {
            "i": i,
            "name": t.get("name"),
            "index": t.get("index"),
            "shape": t.get("shape").tolist() if hasattr(t.get("shape"), "tolist") else t.get("shape"),
            "dtype": str(t.get("dtype")),
            "is_variable": bool(t.get("is_variable")),
            "quantization": fmt_quant(t.get("quantization")),
            "quantization_parameters": fmt_qparams(t.get("quantization_parameters")),
            "buffer": int(t.get("buffer")) if t.get("buffer") is not None else None,
        }
        p(jdump(rec))
    if not verbose and len(tds) > limit:
        p(f"... (ẩn {len(tds)-limit} tensors, thêm --verbose để in đầy đủ)")

    # Ops (private API – có thể không tồn tại)
    p("\n== Ops (private API; có thể thay đổi giữa các bản TF) ==")
    if hasattr(interpreter, "_get_ops_details"):
        try:
            ops = interpreter._get_ops_details()
            clean = []
            for op in ops:
                clean.append({
                    "op_name": op.get("op_name"),
                    "inputs": [x.get("name") for x in op.get("inputs", [])],
                    "outputs": [x.get("name") for x in op.get("outputs", [])],
                    # "builtin_op_code": op.get("builtin_op_code"),
                    # "version": op.get("version"),
                })
            p(jdump(clean))
        except Exception as e:
            p(f"(Không thể lấy ops: {e})")
    else:
        p("(Phiên bản TensorFlow này không có _get_ops_details)")

    # Gợi ý chạy thử signature runner (chỉ ghi chú, không chạy)
    p("\n== Notes ==")
    p("- Muốn chạy theo signature: runner = interpreter.get_signature_runner('<signature_name>')")

    # Ghi file
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return out_path

def main():
    ap = argparse.ArgumentParser(description="Dump thông tin TFLite Interpreter ra .txt")
    ap.add_argument("model", help="Đường dẫn file .tflite")
    ap.add_argument("-o", "--out", default="tflite_interpreter_dump.txt", help="Đường dẫn file txt xuất ra")
    ap.add_argument("--verbose", action="store_true", help="In đầy đủ mọi tensor")
    args = ap.parse_args()
    out_file = dump(args.model, args.out, args.verbose)
    print(f"Đã ghi thông tin vào: {out_file}")

if __name__ == "__main__":
    main()
