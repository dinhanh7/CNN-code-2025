# ==============================================================
# === PER-OP VERIFY COMPARISON: bnless_int8_16 vs bnless_int8_32 ===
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
# === VERIFY ONE MODEL ===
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
        if op_name not in ("MUL", "ADD", "SUB"): continue

        in_ids = op.get("inputs", [])
        out_ids = op.get("outputs", [])
        td_in1 = tensor_by_idx.get(in_ids[0])
        td_in2 = tensor_by_idx.get(in_ids[1])
        td_out = tensor_by_idx.get(out_ids[0])
        arr_in1 = get_tensor(td_in1["index"]) if td_in1 else None
        arr_in2 = get_tensor(td_in2["index"]) if td_in2 else None
        arr_out = get_tensor(td_out["index"]) if td_out else None
        if any(a is None for a in [arr_in1, arr_in2, arr_out]): continue

        qx, qy, qz = qparams_of(td_in1), qparams_of(td_in2), qparams_of(td_out)
        if not all([qx, qy, qz]): continue
        if any(q.get("scale_tuple") is None for q in [qx, qy, qz]): continue

        s_x, zp_x = float(qx["scale_tuple"]), int(qx["zp_tuple"])
        s_y, zp_y = float(qy["scale_tuple"]), int(qy["zp_tuple"])
        s_z, zp_z = float(qz["scale_tuple"]), int(qz["zp_tuple"])

        if op_name == "MUL":
            rm = (s_x * s_y) / s_z
            M, n = quantize_multiplier_smaller_than_one(np.array([rm]))
            M, n = int(M[0]), int(n[0])
        else:
            rm_x, rm_y = s_x / s_z, s_y / s_z
            Mx, nx = quantize_multiplier_smaller_than_one(np.array([rm_x]))
            My, ny = quantize_multiplier_smaller_than_one(np.array([rm_y]))
            Mx, nx, My, ny = int(Mx[0]), int(nx[0]), int(My[0]), int(ny[0])

        idxs = list(np.ndindex(arr_out.shape))
        verify_log = []
        for idx in idxs[:ELTWISE_MAX_TRACE]:
            xv = int(arr_in1[idx]) if arr_in1.size > 1 else int(arr_in1.item())
            # nếu input2 là scalar → dùng item(), ngược lại index theo idx
            if arr_in2.size == 1:
                yv = int(arr_in2.item())
            else:
                # Nếu shape broadcast (1,1,1,1) → flatten để tránh lỗi
                try:
                    yv = int(arr_in2[idx])
                except Exception:
                    yv = int(arr_in2.reshape(-1)[0])
            yref = int(arr_out[idx])
            x_ = xv - zp_x
            y_ = yv - zp_y

            if op_name == "MUL":
                prod = x_ * y_
                mul = srdhm_vec(np.array([prod], dtype=np.int32), np.array([M], dtype=np.int32))[0]
                rq = rounding_divide_by_pot_scalar(int(mul), n)
                ycalc = int(np.clip(zp_z + rq, -128, 127))
            else:
                mulx = srdhm_vec(np.array([x_], dtype=np.int32), np.array([Mx], dtype=np.int32))[0]
                x_s = rounding_divide_by_pot_scalar(int(mulx), nx)
                muly = srdhm_vec(np.array([y_], dtype=np.int32), np.array([My], dtype=np.int32))[0]
                y_s = rounding_divide_by_pot_scalar(int(muly), ny)
                sum_int = x_s + y_s if op_name == "ADD" else x_s - y_s
                ycalc = int(np.clip(zp_z + sum_int, -128, 127))

            ok = (ycalc == yref)
            verify_log.append((idx, xv, yv, ycalc, yref, ok))

        results[f"{op_name}#{op_id}"] = verify_log
    return results

# ==============================================================
# === MAIN COMPARISON ===
# ==============================================================
rng = np.random.RandomState(RANDOM_SEED)
arr_input = rng.randint(0, 256, size=INPUT_SHAPE, dtype=np.uint8).astype(np.float32)

print("[*] Running VERIFY for both models ...")
resA = verify_one_model(MODEL_A, arr_input)
resB = verify_one_model(MODEL_B, arr_input)

for op_key in sorted(set(list(resA.keys()) + list(resB.keys()))):
    logA = resA.get(op_key)
    logB = resB.get(op_key)
    fname = os.path.join(OUT_DIR, f"compare_{op_key}.txt")
    with open(fname, "w", encoding="utf-8") as f:
        f.write(f"=== VERIFY COMPARISON for {op_key} ===\n")
        if logA is None or logB is None:
            f.write(f"(⚠️ op không tồn tại trong cả hai model)\n")
            continue
        f.write("idx | xv | yv | calc_A | ref_A | match_A | calc_B | ref_B | match_B | SAME_OUTPUT\n")
        total_okA = total_okB = total_same = 0
        for i in range(min(len(logA), len(logB))):
            idxA, xvA, yvA, calcA, refA, okA = logA[i]
            _, xvB, yvB, calcB, refB, okB = logB[i]
            same = (calcA == calcB)
            if okA: total_okA += 1
            if okB: total_okB += 1
            if same: total_same += 1
            f.write(f"{idxA} | {xvA:4d} | {yvA:4d} | {calcA:4d} | {refA:4d} | {str(okA):>5} | "
                    f"{calcB:4d} | {refB:4d} | {str(okB):>5} | {'OK' if same else 'DIFF'}\n")
        f.write(f"\nSummary: ModelA_OK={total_okA}/{len(logA)}, "
                f"ModelB_OK={total_okB}/{len(logB)}, SAME_OUTPUT={total_same}/{len(logA)}\n")

print(f"\n✅ Done! Detailed per-op compare saved in: {os.path.abspath(OUT_DIR)}")
