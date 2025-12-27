# dump_tflite_to_txt.py
import argparse, json
import numpy as np
import tensorflow as tf

def as_list(x):
    try:
        return x.tolist()
    except Exception:
        return list(x) if x is not None else None

def get_qparams(detail):
    qp = detail.get("quantization_parameters") or {}
    scales = as_list(qp.get("scales"))
    zps    = as_list(qp.get("zero_points"))
    qdim   = qp.get("quantized_dimension")
    qdim   = int(qdim) if qdim is not None else None
    ptq    = detail.get("quantization") or (None, None)  # (scale, zp) per-tensor
    return scales, zps, qdim, ptq

def is_conv2d_kernel(name, dtype, shape):
    return name.endswith("/Conv2D") and dtype == np.int8 and shape is not None and len(shape) == 4

def is_bias_tensor(name, dtype, shape):
    return (dtype == np.int32) and (
        name.endswith("/BiasAdd/ReadVariableOp") or name.endswith("/bias") or name.endswith("/bias0")
    )

def arr_to_str(arr, full=True, max_elems=None):
    """
    full=True  -> in toàn bộ phần tử (có thể rất lớn)
    full=False -> rút gọn (NumPy sẽ chèn '...')
    max_elems  -> nếu đặt, ép threshold=min(size, max_elems)
    """
    if full:
        threshold = arr.size
    else:
        threshold = (min(arr.size, max_elems) if max_elems is not None else 256)
    return np.array2string(arr, separator=", ", max_line_width=120, threshold=threshold)

def dequantize_array(w_q, scales, ptq, qdim):
    # Ưu tiên per-channel nếu có nhiều scale
    if scales is not None and len(scales) > 1:
        s = np.asarray(scales, dtype=np.float32)
        axis = qdim if qdim is not None else 0
        shape = [1] * w_q.ndim
        shape[axis] = s.shape[0]
        return w_q.astype(np.float32) * s.reshape(shape)
    # fallback per-tensor
    scale = ptq[0] if ptq and len(ptq) == 2 and ptq[0] else 1.0
    return w_q.astype(np.float32) * float(scale)

def dump(model_path, out_txt_path, summary=False, include_all=False, all_max_bytes=None):
    lines = []
    P = lines.append

    P(f"== TensorFlow version: {tf.__version__}")
    P(f"== Model: {model_path}")

    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()

    # Signatures
    try:
        sigs = interpreter.get_signature_list()
    except Exception:
        sigs = {}
    P("\n== Signatures ==")
    P(json.dumps(sigs if sigs else {}, indent=2, ensure_ascii=False))

    # IO
    in_details  = interpreter.get_input_details()
    out_details = interpreter.get_output_details()

    def summarize_io(details):
        out = []
        for d in details:
            out.append({
                "name": d.get("name"),
                "index": d.get("index"),
                "shape": as_list(d.get("shape")),
                "dtype": str(d.get("dtype")),
                "quantization": {
                    "per_tensor_scale": (d.get("quantization") or (None, None))[0],
                    "zero_point":       (d.get("quantization") or (None, None))[1],
                }
            })
        return out

    P("\n== Inputs ==")
    P(json.dumps(summarize_io(in_details), indent=2, ensure_ascii=False))
    P("\n== Outputs ==")
    P(json.dumps(summarize_io(out_details), indent=2, ensure_ascii=False))

    # Tất cả tensor details
    details = interpreter.get_tensor_details()

    # --- Conv2D kernels & Bias ---
    conv_count, bias_count = 0, 0
    P("\n== Conv2D Kernels & Bias ==")
    for t in details:
        name  = t.get("name") or ""
        idx   = t.get("index")
        dtype = t.get("dtype")
        shape = as_list(t.get("shape"))

        if is_conv2d_kernel(name, dtype, shape):
            conv_count += 1
            P(f"\n-- Conv2D kernel #{conv_count} --")
            P(f"name   : {name}")
            P(f"index  : {idx}")
            P(f"shape  : {shape}")
            P(f"dtype  : {dtype}")
            scales, zps, qdim, ptq = get_qparams(t)
            P(f"quant  : per_channel_scales={None if scales is None else len(scales)} "
              f"qdim={qdim} per_tensor_scale={ptq[0] if ptq else None} zp={ptq[1] if ptq else None}")

            # int8 values
            w_q = interpreter.get_tensor(idx)  # int8
            P("values_int8:")
            P(arr_to_str(w_q, full=(not summary)))

            # dequantized float32
            w_f = dequantize_array(w_q, scales, ptq, qdim)
            P("values_float32:")
            P(arr_to_str(w_f, full=(not summary)))

        if is_bias_tensor(name, dtype, shape):
            bias_count += 1
            P(f"\n-- Bias #{bias_count} --")
            P(f"name   : {name}")
            P(f"index  : {idx}")
            P(f"shape  : {shape}")
            P(f"dtype  : {dtype}")
            b = interpreter.get_tensor(idx)  # int32
            P("values_int32:")
            P(arr_to_str(b, full=(not summary)))

    if conv_count == 0:
        P("\n(Warning) Không tìm thấy Conv2D int8 kernels — model có thể là float hoặc tên tensor khác convention.")

    # --- (Tuỳ chọn) dump mọi tensor hằng số khác ---
    if include_all:
        P("\n== All Constant Tensors (best-effort) ==")
        total = 0
        for t in details:
            name  = t.get("name") or ""
            idx   = t.get("index")
            dtype = t.get("dtype")
            shape = as_list(t.get("shape"))
            # Bỏ qua các tensor đã in ở trên (conv/bias) để đỡ lặp
            if is_conv2d_kernel(name, dtype, shape) or is_bias_tensor(name, dtype, shape):
                continue
            # Thử đọc: nếu runtime-only sẽ ném lỗi
            try:
                arr = interpreter.get_tensor(idx)
            except Exception:
                continue
            if arr is None:
                continue
            if all_max_bytes is not None and arr.nbytes > all_max_bytes:
                continue
            total += 1
            P(f"\n-- Const Tensor #{total} --")
            P(f"name   : {name}")
            P(f"index  : {idx}")
            P(f"shape  : {shape}")
            P(f"dtype  : {dtype}")
            P("values:")
            P(arr_to_str(arr, full=(not summary)))
        P(f"\n(Tổng const tensors in thêm: {total})")

    # Ghi file txt
    with open(out_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return conv_count, bias_count

def main():
    ap = argparse.ArgumentParser(description="Gộp toàn bộ thông tin & GIÁ TRỊ WEIGHT vào 1 file .txt từ .tflite")
    ap.add_argument("model", nargs="?", default="mini_bnless_int8.tflite",
                    help="Đường dẫn .tflite (mặc định: mini_bnless_int8.tflite)")
    ap.add_argument("-o", "--out", default="tflite_full_dump.txt",
                    help="File .txt xuất ra (mặc định: tflite_full_dump.txt)")
    ap.add_argument("--summary", action="store_true",
                    help="Rút gọn giá trị (NumPy sẽ chèn '...'). Mặc định in TẤT CẢ phần tử.")
    ap.add_argument("--all-const", action="store_true",
                    help="In thêm tất cả tensor hằng số khác vào cùng .txt (có thể rất lớn).")
    ap.add_argument("--all-max-bytes", type=int, default=None,
                    help="Khi dùng --all-const, chỉ in các tensor có kích thước ≤ giá trị này (byte).")
    args = ap.parse_args()

    conv_n, bias_n = dump(
        args.model, args.out,
        summary=args.summary,
        include_all=args.all_const,
        all_max_bytes=args.all_max_bytes
    )
    print(f"✓ Conv2D kernels: {conv_n}")
    print(f"✓ Bias tensors  : {bias_n}")
    print(f"→ Đã ghi: {args.out}")

if __name__ == "__main__":
    main()
