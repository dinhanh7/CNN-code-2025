# -*- coding: utf-8 -*-
import os, json, numpy as np, tensorflow as tf

MODEL_PATH = "bnless_int8.tflite"
OUT_ROOT   = "./ops_dump_csv"
INPUT_DIR  = "./inputs"     # nếu có file input để nạp, đặt tại đây
FILL_ZERO_IF_NO_INPUT = False  # True: nếu không có file input thì gán 0; False: giữ nguyên (nếu model có default)

os.makedirs(OUT_ROOT, exist_ok=True)
assert os.path.exists(MODEL_PATH), f"Không thấy file: {MODEL_PATH}"

def to_list_float(x):
    if x is None: return None
    arr = np.array(x).reshape(-1).astype(np.float64)
    return arr.tolist() if arr.size > 0 else None

def to_list_int(x):
    if x is None: return None
    arr = np.array(x).reshape(-1).astype(np.int64)
    return arr.tolist() if arr.size > 0 else None

def get_qparams(td):
    if td is None:
        return None
    qp = td.get("quantization_parameters", {}) or {}
    scales = qp.get("scales", None)
    zps    = qp.get("zero_points", None)
    qdim   = qp.get("quantized_dimension", None)
    stuple, ztuple = td.get("quantization", (None, None))

    if stuple is not None: s_list = [float(stuple)]
    else:                  s_list = to_list_float(scales)

    if ztuple is not None: zp_list = [int(ztuple)]
    else:                  zp_list = to_list_int(zps)

    return {"scales": s_list, "zero_points": zp_list, "axis": int(qdim) if qdim is not None else None}

def get_tensor(interpreter, td):
    if td is None:
        return None
    try:
        return interpreter.get_tensor(int(td["index"]))
    except Exception:
        return None

def write_number_list(path, arr_like, force_int=False):
    if arr_like is None:
        return False
    arr = np.array(arr_like)
    if arr.size == 0:
        return False
    arr = arr.ravel(order="C")
    if force_int:
        arr = arr.astype(np.int64, copy=False)
        s = ",".join(str(int(x)) for x in arr.tolist())
    else:
        # giữ gọn, không thêm khoảng trắng
        s = ",".join(format(float(x), ".10g") for x in arr.tolist())
    with open(path, "w", encoding="utf-8") as f:
        f.write(s)
    return True

def write_shape_file(op_dir, tag_prefix, tensor_detail):
    """Ghi <tag>_shape.txt; scalar [] => '1'."""
    if tensor_detail is None:
        return False
    shp = tensor_detail.get("shape", None)
    if shp is None:
        return False
    if hasattr(shp, "tolist"):
        shp = shp.tolist()
    else:
        shp = list(shp)
    s = "1" if len(shp) == 0 else ", ".join(str(int(x)) for x in shp)
    path = os.path.join(op_dir, f"{tag_prefix}_shape.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(s)
    return True

def dump_tensor_triplet(op_dir, tag_prefix, tensor_detail, interpreter):
    # shape
    write_shape_file(op_dir, tag_prefix, tensor_detail)

    # quant
    q = get_qparams(tensor_detail) if tensor_detail is not None else None
    scales = None if (q is None or q.get("scales") is None) else np.array(q["scales"], dtype=np.float64)
    zps    = None if (q is None or q.get("zero_points") is None) else np.array(q["zero_points"], dtype=np.int64)
    write_number_list(os.path.join(op_dir, f"{tag_prefix}_scales.txt"), scales, force_int=False)
    write_number_list(os.path.join(op_dir, f"{tag_prefix}_zero_points.txt"), zps, force_int=True)

    # values(int)
    arr = get_tensor(interpreter, tensor_detail)
    write_number_list(os.path.join(op_dir, f"{tag_prefix}_values(int).txt"), arr, force_int=True)

def try_load_input_from_file(name, shape, dtype):
    """
    Cố gắng nạp input từ file theo 2 kiểu tên:
      1) <clean_name>_values(int).txt (loại bỏ ký tự không an toàn khỏi name)
      2) input0_values(int).txt, input1_values(int).txt, ...
    Trả về ndarray phù hợp shape, dtype hoặc None nếu không có.
    """
    os.makedirs(INPUT_DIR, exist_ok=True)

    def clean_fn(s):
        # tên file gọn gàng từ tensor name
        keep = "._-@#%+=()[]{}"
        return "".join(ch if ch.isalnum() or ch in keep else "_" for ch in s)

    candidates = []
    if name:
        candidates.append(os.path.join(INPUT_DIR, f"{clean_fn(name)}_values(int).txt"))
    # thêm các tên tổng quát theo thứ tự input
    candidates.append(os.path.join(INPUT_DIR, "input_values(int).txt"))

    for p in candidates:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                content = f.read().strip()
            if content == "":
                continue
            # parse CSV về int64 (vì model int8/uint8, sau ép lại)
            vals = [int(x) for x in content.split(",")]
            arr = np.array(vals, dtype=np.int64)
            # reshape theo shape
            numel = int(np.prod(shape)) if len(shape) > 0 else 1
            if arr.size != numel:
                raise ValueError(f"Input file {p} có {arr.size} phần tử, nhưng tensor cần {numel} theo shape {tuple(shape)}")
            if len(shape) == 0:
                arr = np.array(arr.reshape(()), dtype=dtype)
            else:
                arr = arr.reshape(tuple(shape))
                arr = arr.astype(dtype, copy=False)
            return arr
    return None

# ===== Load & (tuỳ) set input =====
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH, experimental_preserve_all_tensors=True)
interpreter.allocate_tensors()

# nạp input: ưu tiên từ file; nếu không có & FILL_ZERO_IF_NO_INPUT=True thì gán 0; ngược lại giữ nguyên
input_details = interpreter.get_input_details()
for i, din in enumerate(input_details):
    shape, dt = din["shape"], din["dtype"]
    # thử load theo name
    arr = try_load_input_from_file(din.get("name", f"input{i}"), shape, dt)
    if arr is not None:
        interpreter.set_tensor(din["index"], arr)
    elif FILL_ZERO_IF_NO_INPUT:
        if dt == np.int8:
            interpreter.set_tensor(din["index"], np.zeros(shape, dtype=np.int8))
        elif dt == np.uint8:
            interpreter.set_tensor(din["index"], np.zeros(shape, dtype=np.uint8))
        elif dt == np.float16:
            interpreter.set_tensor(din["index"], np.zeros(shape, dtype=np.float16))
        else:
            interpreter.set_tensor(din["index"], np.zeros(shape, dtype=np.float32))
    # nếu không gán gì, giữ nguyên buffer hiện tại

# chạy
interpreter.invoke()

# dump
tensor_details = interpreter.get_tensor_details()
tensor_by_idx = {int(t["index"]): t for t in tensor_details}

try:
    ops = interpreter._get_ops_details()  # API nội bộ: liệt kê op_name + inputs/outputs id
except Exception as e:
    raise RuntimeError(f"Không lấy được _get_ops_details: {e}")

for op_id, op in enumerate(ops):
    op_name = op.get("op_name", "UNKNOWN")
    up = op_name.upper()
    if up.startswith("DELEGATE") or up.startswith("CUSTOM") or up.startswith("SELECT_"):
        continue

    in_ids  = list(op.get("inputs", []))
    out_ids = list(op.get("outputs", []))

    td0 = tensor_by_idx.get(int(in_ids[0])) if len(in_ids) >= 1 else None
    td1 = tensor_by_idx.get(int(in_ids[1])) if len(in_ids) >= 2 else None
    td2 = tensor_by_idx.get(int(in_ids[2])) if len(in_ids) >= 3 else None
    tdo = tensor_by_idx.get(int(out_ids[0])) if len(out_ids) >= 1 else None

    op_tag = f"op{op_id:03d}_{op_name}"
    op_dir = os.path.join(OUT_ROOT, op_tag)
    os.makedirs(op_dir, exist_ok=True)

    # tóm tắt op
    op_summary = {
        "op_id": op_id,
        "op_name": op_name,
        "inputs": [int(x) for x in in_ids],
        "outputs": [int(x) for x in out_ids],
    }
    with open(os.path.join(op_dir, "op_summary.json"), "w", encoding="utf-8") as f:
        json.dump(op_summary, f, ensure_ascii=False, indent=2)

    if op_name in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"):
        dump_tensor_triplet(op_dir, f"{op_tag}_IFM",     td0, interpreter)
        dump_tensor_triplet(op_dir, f"{op_tag}_WEIGHTS", td1, interpreter)
        dump_tensor_triplet(op_dir, f"{op_tag}_BIAS",    td2, interpreter)
        dump_tensor_triplet(op_dir, f"{op_tag}_OFM",     tdo, interpreter)
    else:
        dump_tensor_triplet(op_dir, f"{op_tag}_INPUT0", td0, interpreter)
        dump_tensor_triplet(op_dir, f"{op_tag}_INPUT1", td1, interpreter)
        dump_tensor_triplet(op_dir, f"{op_tag}_BIAS",   td2, interpreter)
        dump_tensor_triplet(op_dir, f"{op_tag}_OFM",    tdo, interpreter)

print("Hoàn tất dump. Lưu ý: để có giá trị đúng như kỳ vọng, hãy nạp input từ file trong thư mục ./inputs.")
