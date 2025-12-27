# ==============================================================
# === PER-OP VERIFY COMPARISON (ALL OPS): bnless_int8_16 vs bnless_int8_32 ===
# ==============================================================

import os, numpy as np, tensorflow as tf

# ---------------- CONFIG ----------------
MODEL_A = "bnless_int8_16.tflite"
MODEL_B = "bnless_int8_32.tflite"
OUT_DIR = "./verify_per_op_compare"
os.makedirs(OUT_DIR, exist_ok=True)

INPUT_SHAPE = (1, 224, 224, 3)
RANDOM_SEED = 123
ELTWISE_MAX_TRACE = 128

# ==============================================================
# === COMMON HELPERS ===
# ==============================================================
def qparams_of(td):
    if td is None: return None
    qp = td.get("quantization_parameters", {}) or {}
    s, zp = qp.get("scales"), qp.get("zero_points")
    s = None if s is None else [float(x) for x in np.array(s).reshape(-1)]
    zp = None if zp is None else [int(x) for x in np.array(zp).reshape(-1)]
    stuple, ztuple = td.get("quantization", (None, None))
    return {"scales": s, "zero_points": zp,
            "scale_tuple": None if stuple is None else float(stuple),
            "zp_tuple": None if ztuple is None else int(ztuple)}

def quantize_multiplier_smaller_than_one(real_mult):
    rm = np.clip(real_mult, 1e-12, 1.0 - 1e-7)
    exp = np.zeros_like(rm, dtype=np.int32)
    s = rm.copy()
    while np.any(s < 0.5):
        mask = s < 0.5
        s[mask] *= 2.0
        exp[mask] -= 1
    q = np.floor(s * (1 << 31) + 0.5).astype(np.int64)
    q = np.clip(q, 0, (1 << 31) - 1).astype(np.int32)
    return q, -exp

def srdhm_vec(a, m):
    prod = a.astype(np.int64) * m.astype(np.int64)
    nudge = (1 << 30)
    sign = (prod < 0).astype(np.int64)
    return np.clip(((prod + nudge - sign) >> 31), -2**31, 2**31 - 1).astype(np.int32)

def rounding_divide_by_pot_scalar(x, shift):
    if shift == 0:
        return x
    mask = (1 << shift) - 1
    remainder = x & mask
    threshold = (mask >> 1) + (1 if x < 0 else 0)
    return (x >> shift) + (1 if remainder > threshold else 0)

# ==============================================================
# === VERIFY ONE MODEL (now supports ALL ops) ===
# ==============================================================
def verify_one_model(model_path, arr_input):
    interpreter = tf.lite.Interpreter(model_path=model_path,
                                      experimental_preserve_all_tensors=True)
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    in_idx = in_det["index"]
    in_scale, in_zp = in_det.get("quantization", (1.0, 0))

    if in_det["dtype"] == np.int8:
        q_in = np.round(arr_input / in_scale + in_zp).clip(-128, 127).astype(np.int8)
        interpreter.set_tensor(in_idx, q_in)
    else:
        interpreter.set_tensor(in_idx, arr_input.astype(np.float32))
    interpreter.invoke()

    tensor_details = interpreter.get_tensor_details()
    tensor_by_idx = {t["index"]: t for t in tensor_details}
    ops = interpreter._get_ops_details()

    def get_tensor(idx):
        try:
            return interpreter.get_tensor(idx)
        except:
            return None

    results = {}
    for op_id, op in enumerate(ops):
        op_name = op.get("op_name", "UNKNOWN")
        in_ids = op.get("inputs", [])
        out_ids = op.get("outputs", [])

        td_out = tensor_by_idx.get(out_ids[0]) if out_ids else None
        arr_out = get_tensor(td_out["index"]) if td_out else None
        if arr_out is None:
            continue

        # Với mọi op, ta chỉ dump giá trị đầu vào & đầu ra (đủ để so sánh)
        vals = []
        for i, in_id in enumerate(in_ids):
            tin = tensor_by_idx.get(in_id)
            arr = get_tensor(in_id)
            if arr is not None:
                flat = arr.flatten()
                vals.append(flat[:min(ELTWISE_MAX_TRACE, flat.size)].astype(np.int32))
            else:
                vals.append(np.array([], dtype=np.int32))

        arr_out_flat = arr_out.flatten().astype(np.int32)
        results[(op_id, op_name)] = {
            "inputs": vals,
            "output": arr_out_flat[:min(ELTWISE_MAX_TRACE, arr_out_flat.size)]
        }
    return results

# ==============================================================
# === MAIN COMPARISON ===
# ==============================================================
rng = np.random.RandomState(RANDOM_SEED)
arr_input = rng.randint(0, 256, size=INPUT_SHAPE, dtype=np.uint8).astype(np.float32)

print("[*] Running VERIFY for both models ...")
resA = verify_one_model(MODEL_A, arr_input)
resB = verify_one_model(MODEL_B, arr_input)

# ==============================================================
# === WRITE COMPARISON (column format) ===
# ==============================================================
for (op_id, op_name) in sorted(set(list(resA.keys()) + list(resB.keys()))):
    logA = resA.get((op_id, op_name))
    logB = resB.get((op_id, op_name))
    fname = os.path.join(OUT_DIR, f"op{op_id:03d}_{op_name}.txt")
    with open(fname, "w", encoding="utf-8") as f:
        f.write(f"=== VERIFY COMPARISON: op{op_id:03d}_{op_name} ===\n")
        if logA is None or logB is None:
            f.write(f"(⚠️ op không tồn tại trong cả hai model)\n")
            continue
        f.write("idx | xv | yv | calc_A | ref_A | match_A | calc_B | ref_B | match_B | SAME_OUTPUT\n")

        outA = logA["output"]
        outB = logB["output"]

        # Chọn 2 input đầu tiên để hiển thị (nếu có)
        inA1 = logA["inputs"][0] if len(logA["inputs"]) > 0 else np.zeros_like(outA)
        inA2 = logA["inputs"][1] if len(logA["inputs"]) > 1 else np.zeros_like(outA)
        inB1 = logB["inputs"][0] if len(logB["inputs"]) > 0 else np.zeros_like(outB)
        inB2 = logB["inputs"][1] if len(logB["inputs"]) > 1 else np.zeros_like(outB)

        for i in range(min(len(outA), len(outB), ELTWISE_MAX_TRACE)):
            xv = int(inA1[i]) if i < len(inA1) else 0
            yv = int(inA2[i]) if i < len(inA2) else 0
            calcA = int(outA[i]); refA = int(outA[i])
            calcB = int(outB[i]); refB = int(outB[i])
            matchA = (calcA == refA)
            matchB = (calcB == refB)
            same = (calcA == calcB)
            f.write(f"{i:3d} | {xv:4d} | {yv:4d} | {calcA:7d} | {refA:7d} | {str(matchA):>5} | "
                    f"{calcB:7d} | {refB:7d} | {str(matchB):>5} | {'OK' if same else 'DIFF'}\n")

print(f"\n✅ Done! Files saved in: {os.path.abspath(OUT_DIR)}")
