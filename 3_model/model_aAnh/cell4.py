# === TXT DUMP + REQUANT VERIFY (CONV/DW + MUL/ADD/SUB) ===
# Tự động dùng các .tflite đã tạo ở cell trước; input xác định (zeros/fixed/file).
import os, numpy as np, tensorflow as tf
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# # ========= CONFIG =========
# CANDIDATES = [
#     "bnless_int8.tflite",
#     "bnless_dynamic_range.tflite",
#     "bnless_int8_iofloat.tflite",
#     "bnless_fp16.tflite",
#     "bnless_fp32.tflite",
# ]
# TFLITE_PATH = None
# for p in CANDIDATES:
#     if os.path.exists(p):
#         TFLITE_PATH = p
#         break
# assert TFLITE_PATH is not None, "Không tìm thấy file .tflite nào. Hãy chạy cell convert trước."

# OUT_DIR = "./DUMP/txt_dump_with_requant_convcheck_fixed"
# os.makedirs(OUT_DIR, exist_ok=True)

# ========= CONFIG =========
TFLITE_PATH = "bnless_int8.tflite"
assert os.path.exists(TFLITE_PATH), f"Không tìm thấy file: {TFLITE_PATH}"

OUT_DIR = "./DUMP_Hactive/txt_dump_model_hactiv_int8"
os.makedirs(OUT_DIR, exist_ok=True)

# Input deterministic
INPUT_SOURCE = "fixed"             # "zeros" | "fixed" | "file"
INPUT_SHAPE  = (1, 224, 224, 3)
RANDOM_SEED  = 123
FIXED_NPY    = os.path.join(OUT_DIR, "fixed_input_uint8.npy")  # lưu ngay trong OUT_DIR

PRINT_DEQUANT_VALUES = False
NUM_VERIFY_CHANNELS = 6
GRID_H, GRID_W = 5, 5
DEBUG_FULL_TRACE_MAX = 4   # số điểm đầu tiên của conv sẽ in full tích nhân

# Với MUL/ADD/SUB: số phần tử sẽ log chi tiết
ELTWISE_MAX_TRACE = 64     # tối đa bao nhiêu phần tử in chi tiết (tránh file to)

# ========= HELPERS =========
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

def basic_of(td):
    if td is None: return None
    shp = td.get('shape', None)
    if shp is not None:
        shp = [int(v) for v in list(shp)]
    return {
        "name": td.get('name'),
        "index": int(td.get('index')) if td.get('index') is not None else None,
        "shape": shp,
        "dtype": str(td.get('dtype', "")),
    }

def dequantize(arr, qinfo):
    if arr is None or qinfo is None: return None
    s = qinfo.get("scale_tuple", None)
    zp = qinfo.get("zp_tuple", None)
    if s is not None and zp is not None:
        return (arr.astype(np.float32) - zp) * s
    if qinfo.get("scales") and qinfo.get("zero_points"):
        return (arr.astype(np.float32) - qinfo["zero_points"][0]) * qinfo["scales"][0]
    return arr.astype(np.float32)

def write_tensor_block(f, title, td, arr):
    f.write(f"\n=== {title} ===\n")
    if td is None:
        f.write("N/A\n"); return
    info = basic_of(td); qinf = qparams_of(td)
    f.write(f"name    : {info['name']}\n")
    f.write(f"index   : {info['index']}\n")
    f.write(f"shape   : {info['shape']}\n")
    f.write(f"dtype   : {info['dtype']}\n")
    f.write(f"quant   : {qinf}\n")
    if arr is None:
        f.write("values  : (N/A)\n"); return
    f.write("values(int):\n")
    f.write(np.array2string(arr, threshold=arr.size, max_line_width=120) + "\n")
    if PRINT_DEQUANT_VALUES:
        dq = dequantize(arr, qinf)
        if dq is not None:
            f.write("values(dequant float):\n")
            f.write(np.array2string(dq, threshold=dq.size, max_line_width=120) + "\n")

def broadcast_param(list_or_none, N, default_val):
    if list_or_none is None or len(list_or_none)==0:
        return np.full((N,), default_val)
    if len(list_or_none)==1:
        return np.full((N,), list_or_none[0])
    arr = np.array(list_or_none)
    if arr.size != N:
        arr = np.resize(arr, N)
    return arr

def quantize_multiplier_smaller_than_one(real_mult):
    rm = np.clip(real_mult, 1e-12, 1.0-1e-7)
    exp = np.zeros_like(rm, dtype=np.int32)
    s = rm.copy()
    while True:
        mask = s < 0.5
        if not np.any(mask): break
        s[mask] *= 2.0
        exp[mask] -= 1
    q = np.floor(s * (1 << 31) + 0.5).astype(np.int64)
    q = np.clip(q, 0, (1 << 31) - 1).astype(np.int32)
    rshift = -exp
    return q, rshift

def srdhm_vec(a, m):
    prod = a.astype(np.int64) * m.astype(np.int64)
    nudge = (1 << 30)
    sign = (prod < 0).astype(np.int64)
    return np.clip(((prod + nudge - sign) >> 31), -2**31, 2**31-1).astype(np.int32)

def rounding_divide_by_pot_scalar(x, shift):
    if shift == 0: return x
    mask = (1 << shift) - 1
    remainder = x & mask
    threshold = (mask >> 1) + (1 if x < 0 else 0)
    return (x >> shift) + (1 if remainder > threshold else 0)

# ====== CONV helpers ======
def infer_conv_hyperparams(ifm_shape, ofm_shape):
    if ifm_shape is None or ofm_shape is None: return None
    if len(ifm_shape)!=4 or len(ofm_shape)!=4: return None
    H, W = ifm_shape[1], ifm_shape[2]
    Ho, Wo = ofm_shape[1], ofm_shape[2]
    for s in [1,2,3,4]:
        ho_same = (H + s - 1) // s
        wo_same = (W + s - 1) // s
        if ho_same == Ho and wo_same == Wo:
            return {"stride": (s,s), "padding": "SAME"}
    return {"stride": (1,1), "padding": "VALID"}

def detect_conv_layout_and_kernel(w, Cin, Cout):
    assert w.ndim == 4, f"Conv weights must be 4D, got {w.shape}"
    if w.shape[2] == Cin and w.shape[3] == Cout:
        return "HWIO", int(w.shape[0]), int(w.shape[1])
    if w.shape[0] == Cout and w.shape[3] == Cin:
        return "OHWI", int(w.shape[1]), int(w.shape[2])
    if w.shape[-1] == Cout and w.shape[2] == Cin:
        return "HWIO", int(w.shape[0]), int(w.shape[1])
    if w.shape[0] == Cout and w.shape[-1] == Cin:
        return "OHWI", int(w.shape[1]), int(w.shape[2])
    return "HWIO", int(w.shape[0]), int(w.shape[1])

def conv_point_acc_int32_debug(flog, ifm, w, b, h_out, w_out, co, stride, padding, zp_in, zp_w, depthwise, layout, Kh, Kw):
    H, W, Cin = ifm.shape[1], ifm.shape[2], ifm.shape[3]
    sH, sW = stride
    if padding == "SAME":
        Ho = (H + sH - 1) // sH
        Wo = (W + sW - 1) // sW
        pad_h = max((Ho - 1) * sH + Kh - H, 0)
        pad_w = max((Wo - 1) * sW + Kw - W, 0)
        pad_top  = pad_h // 2
        pad_left = pad_w // 2
    else:
        pad_top = pad_left = 0
    zpw_c = int(zp_w[co]) if np.ndim(zp_w) != 0 else int(zp_w)
    sum_xw = np.int64(0); sum_x = np.int64(0); sum_w = np.int64(0)
    flog.write(f"\n--- DEBUG ACC for (h={h_out}, w={w_out}, ch={co}) ---\n")
    if depthwise:
        depth_mult = w.shape[3]
        ci = co // depth_mult
        dm = co % depth_mult
        for kh in range(Kh):
            in_h = h_out * sH + kh - pad_top
            if in_h < 0 or in_h >= H: continue
            for kw in range(Kw):
                in_w = w_out * sW + kw - pad_left
                if in_w < 0 or in_w >= W: continue
                x  = int(ifm[0, in_h, in_w, ci])
                ww = int(w[kh, kw, ci, dm])
                prod = x * ww
                flog.write(f"x[{in_h},{in_w},{ci}]={x} * w[{kh},{kw},{ci},{dm}]={ww} => {prod}\n")
                sum_xw += prod; sum_x += x; sum_w += ww
        K = Kh * Kw
    else:
        for kh in range(Kh):
            in_h = h_out * sH + kh - pad_top
            if in_h < 0 or in_h >= H: continue
            for kw in range(Kw):
                in_w = w_out * sW + kw - pad_left
                if in_w < 0 or in_w >= W: continue
                x_vec = ifm[0, in_h, in_w, :].astype(np.int32)
                if layout == "OHWI":
                    w_vec = w[co, kh, kw, :].astype(np.int32)
                    for ci in range(Cin):
                        prod = int(x_vec[ci]) * int(w_vec[ci])
                        flog.write(f"x[{in_h},{in_w},{ci}]={int(x_vec[ci])} * w[{co},{kh},{kw},{ci}]={int(w_vec[ci])} => {prod}\n")
                else:
                    w_vec = w[kh, kw, :, co].astype(np.int32)
                    for ci in range(Cin):
                        prod = int(x_vec[ci]) * int(w_vec[ci])
                        flog.write(f"x[{in_h},{in_w},{ci}]={int(x_vec[ci])} * w[{kh},{kw},{ci},{co}]={int(w_vec[ci])} => {prod}\n")
                sum_xw += np.int64((x_vec * w_vec).sum())
                sum_x  += np.int64(x_vec.sum())
                sum_w  += np.int64(w_vec.sum())
        K = Kh * Kw * Cin
    term_xw = sum_xw
    term_zin = - np.int64(zp_in) * sum_w
    zpw_c = int(zp_w[co]) if np.ndim(zp_w) != 0 else int(zp_w)
    term_zw  = - np.int64(zpw_c) * sum_x
    term_const = np.int64(K) * np.int64(zp_in) * np.int64(zpw_c)
    flog.write(f"sum_xw={term_xw}, sum_x={sum_x}, sum_w={sum_w}\n")
    flog.write(f"-zp_in*sum_w={term_zin}, -zp_w*sum_x={term_zw}, +K*zp_in*zp_w={term_const}\n")
    acc64 = term_xw + term_zin + term_zw + term_const
    if b is not None:
        acc64 += np.int64(int(b[co])); flog.write(f"+bias={int(b[co])}\n")
    flog.write(f"acc(before clip)={acc64}\n")
    return np.int32(np.clip(acc64, -2**31, 2**31-1))

def conv_point_acc_int32_fast(ifm, w, b, h_out, w_out, co, stride, padding, zp_in, zp_w, depthwise, layout, Kh, Kw):
    H, W, Cin = ifm.shape[1], ifm.shape[2], ifm.shape[3]
    sH, sW = stride
    if padding == "SAME":
        Ho = (H + sH - 1) // sH
        Wo = (W + sW - 1) // sW
        pad_h = max((Ho - 1) * sH + Kh - H, 0)
        pad_w = max((Wo - 1) * sW + Kw - W, 0)
        pad_top  = pad_h // 2
        pad_left = pad_w // 2
    else:
        pad_top = pad_left = 0
    zpw_c = int(zp_w[co]) if np.ndim(zp_w) != 0 else int(zp_w)
    sum_xw = np.int64(0); sum_x = np.int64(0); sum_w = np.int64(0)
    if depthwise:
        depth_mult = w.shape[3]
        ci = co // depth_mult
        dm = co % depth_mult
        for kh in range(Kh):
            in_h = h_out * sH + kh - pad_top
            if in_h < 0 or in_h >= H: continue
            for kw in range(Kw):
                in_w = w_out * sW + kw - pad_left
                if in_w < 0 or in_w >= W: continue
                x  = int(ifm[0, in_h, in_w, ci])
                ww = int(w[kh, kw, ci, dm])
                sum_xw += np.int64(x) * np.int64(ww)
                sum_x  += np.int64(x)
                sum_w  += np.int64(ww)
        K = Kh * Kw
    else:
        for kh in range(Kh):
            in_h = h_out * sH + kh - pad_top
            if in_h < 0 or in_h >= H: continue
            for kw in range(Kw):
                in_w = w_out * sW + kw - pad_left
                if in_w < 0 or in_w >= W: continue
                x_vec = ifm[0, in_h, in_w, :].astype(np.int32)
                if layout == "OHWI":
                    w_vec = w[co, kh, kw, :].astype(np.int32)
                else:
                    w_vec = w[kh, kw, :, co].astype(np.int32)
                sum_xw += np.int64((x_vec * w_vec).sum())
                sum_x  += np.int64(x_vec.sum())
                sum_w  += np.int64(w_vec.sum())
        K = Kh * Kw * Cin
    acc64 = sum_xw - np.int64(zp_in) * sum_w - np.int64(zpw_c) * sum_x + np.int64(K) * np.int64(zp_in) * np.int64(zpw_c)
    if b is not None: acc64 += np.int64(int(b[co]))
    return np.int32(np.clip(acc64, -2**31, 2**31-1))

# ====== Elementwise helpers (MUL / ADD / SUB) ======
def pick_eltwise_indices(shape, max_items=ELTWISE_MAX_TRACE):
    size = int(np.prod(shape))
    items = min(size, max_items)
    idxs = []
    if len(shape) == 4:
        N,H,W,C = shape
        hs = np.linspace(0, H-1, num=min(4,H), dtype=int)
        ws = np.linspace(0, W-1, num=min(4,W), dtype=int)
        cs = np.arange(min(C, min(items, 8)))
        for h in hs:
            for w in ws:
                for c in cs:
                    idxs.append((0,int(h),int(w),int(c)))
                    if len(idxs) >= items: return idxs
    it = np.ndindex(shape)
    for _ in range(items - len(idxs)):
        try:
            idxs.append(next(it))
        except StopIteration:
            break
    return idxs

def broadcast_index(idx_out, in_shape, out_shape):
    in_nd = len(in_shape); out_nd = len(out_shape)
    off = out_nd - in_nd
    idx_in = [0]*in_nd
    for i in range(in_nd):
        dim_in  = in_shape[i]
        dim_out = out_shape[i+off]
        val_out = idx_out[i+off]
        idx_in[i] = 0 if dim_in == 1 else val_out
    return tuple(idx_in)

def eltwise_mul_debug(f, x, y, z, qx, qy, qz):
    s_x, zp_x = float(qx["scale_tuple"]), int(qx["zp_tuple"])
    s_y, zp_y = float(qy["scale_tuple"]), int(qy["zp_tuple"])
    s_z, zp_z = float(qz["scale_tuple"]), int(qz["zp_tuple"])
    rm = (s_x * s_y) / s_z
    M, n = quantize_multiplier_smaller_than_one(np.array([rm], dtype=np.float64))
    M, n = int(M[0]), int(n[0])

    out_shape = z.shape
    in0_shape = x.shape
    in1_shape = y.shape

    f.write("\n--- VERIFY MUL (elementwise) ---\n")
    f.write(f"real_mult=(s_x*s_y)/s_z={rm:.12g} -> M={M}, n={n}\n")
    f.write("idx | x | y | (x-zpx) | (y-zpy) | prod | SRDHM(prod,M) | Rshift | y_calc | y_ref | match\n")

    for idx in pick_eltwise_indices(out_shape, ELTWISE_MAX_TRACE):
        idx0 = broadcast_index(idx, in0_shape, out_shape)
        idx1 = broadcast_index(idx, in1_shape, out_shape)
        xv = int(x[idx0]); yv = int(y[idx1]); yref = int(z[idx])
        x_ = xv - zp_x
        y_ = yv - zp_y
        prod = int(np.int64(x_) * np.int64(y_))
        mul = srdhm_vec(np.array([prod],dtype=np.int32), np.array([M],dtype=np.int32))[0]
        rq  = rounding_divide_by_pot_scalar(int(mul), int(n))
        ycalc = int(np.clip(zp_z + rq, -128, 127))
        ok = "OK" if ycalc == yref else "DIFF"
        f.write(f"{idx} | {xv} | {yv} | {x_} | {y_} | {prod} | {int(mul)} | >>{n} | {ycalc} | {yref} | {ok}\n")

def eltwise_addsub_debug(f, x, y, z, qx, qy, qz, op_name):
    s_x, zp_x = float(qx["scale_tuple"]), int(qx["zp_tuple"])
    s_y, zp_y = float(qy["scale_tuple"]), int(qy["zp_tuple"])
    s_z, zp_z = float(qz["scale_tuple"]), int(qz["zp_tuple"])
    rm_x = s_x / s_z
    rm_y = s_y / s_z
    Mx, nx = quantize_multiplier_smaller_than_one(np.array([rm_x], dtype=np.float64))
    My, ny = quantize_multiplier_smaller_than_one(np.array([rm_y], dtype=np.float64))
    Mx, nx = int(Mx[0]), int(nx[0])
    My, ny = int(My[0]), int(ny[0])

    out_shape = z.shape
    in0_shape = x.shape
    in1_shape = y.shape

    f.write(f"\n--- VERIFY {op_name} (elementwise) ---\n")
    f.write(f"real_mult_x=sx/sz={rm_x:.12g} -> Mx={Mx}, nx={nx}; real_mult_y=sy/sz={rm_y:.12g} -> My={My}, ny={ny}\n")
    f.write("idx | x | y | (x-zpx) | (y-zpy) | x_scl | y_scl | sum/sub | y_calc | y_ref | match\n")

    for idx in pick_eltwise_indices(out_shape, ELTWISE_MAX_TRACE):
        idx0 = broadcast_index(idx, in0_shape, out_shape)
        idx1 = broadcast_index(idx, in1_shape, out_shape)
        xv = int(x[idx0]); yv = int(y[idx1]); yref = int(z[idx])
        x_ = xv - zp_x
        y_ = yv - zp_y
        mulx = srdhm_vec(np.array([int(x_)],dtype=np.int32), np.array([Mx],dtype=np.int32))[0]
        x_s = rounding_divide_by_pot_scalar(int(mulx), int(nx))
        muly = srdhm_vec(np.array([int(y_)],dtype=np.int32), np.array([My],dtype=np.int32))[0]
        y_s = rounding_divide_by_pot_scalar(int(muly), int(ny))
        sum_int = x_s + y_s if op_name == "ADD" else x_s - y_s
        ycalc = int(np.clip(zp_z + sum_int, -128, 127))
        ok = "OK" if ycalc == yref else "DIFF"
        f.write(f"{idx} | {xv} | {yv} | {x_} | {y_} | {x_s} | {y_s} | {sum_int} | {ycalc} | {yref} | {ok}\n")

# ========= LOAD & INVOKE (INPUT DETERMINISTIC) =========
print("[*] Using model:", TFLITE_PATH)
interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH, experimental_preserve_all_tensors=True)
interpreter.allocate_tensors()

in_det = interpreter.get_input_details()[0]
in_idx = in_det["index"]
in_scale, in_zp = in_det.get("quantization", (1.0, 0))

# ====== Lấy input ======
def get_one_imagenet(resize=(224,224)):
    try:
        import tensorflow_datasets as tfds
        ds = tfds.load("imagenet_v2", split="test", as_supervised=True)
        img, label = next(iter(ds.take(1)))
        img = tf.image.resize(img, resize)
        img = tf.cast(img, tf.float32)
        return img.numpy(), int(label)
    except Exception as e:
        print("[WARN] Không load được TFDS ImageNetV2, fallback random. Err:", e)
        return None, None

if INPUT_SOURCE == "zeros":
    real = np.zeros(INPUT_SHAPE, np.float32)

elif INPUT_SOURCE == "fixed":
    # thử dùng ImageNet trước
    img, label = get_one_imagenet((224,224))
    if img is not None:
        real = np.expand_dims(img, 0)  # thêm batch
        np.save(FIXED_NPY, real.astype(np.uint8))
        print(f"✅ Saved ImageNet sample to {FIXED_NPY}, label={label}")
    else:
        rng = np.random.RandomState(RANDOM_SEED)
        arr_uint8 = rng.randint(0, 256, size=INPUT_SHAPE, dtype=np.uint8)
        np.save(FIXED_NPY, arr_uint8)
        print(f"⚠️ Fallback random. Saved random input to {FIXED_NPY}")
        real = arr_uint8.astype(np.float32)

elif INPUT_SOURCE == "file":
    assert os.path.exists(FIXED_NPY), f"Không thấy file: {FIXED_NPY}"
    arr = np.load(FIXED_NPY)
    assert tuple(arr.shape) == INPUT_SHAPE, f"Shape {arr.shape} != {INPUT_SHAPE}"
    real = arr.astype(np.float32) if arr.dtype != np.float32 else arr

else:
    raise ValueError("INPUT_SOURCE phải là 'zeros' | 'fixed' | 'file'")

np.save(os.path.join(OUT_DIR, "input_used.npy"), real.astype(np.float32))

# ====== Nạp input (tự lượng tử hoá nếu đầu vào là int8) ======
if in_det["dtype"] == np.int8:
    q_in = np.round(real / float(in_scale) + float(in_zp)).clip(-128,127).astype(np.int8)
    interpreter.set_tensor(in_idx, q_in)
else:
    interpreter.set_tensor(in_idx, real.astype(np.float32))

interpreter.invoke()

tensor_details = interpreter.get_tensor_details()
tensor_by_idx = {t["index"]: t for t in tensor_details}
ops = interpreter._get_ops_details()

def try_get_tensor(idx):
    try: return interpreter.get_tensor(idx)
    except: return None

# ========= DUMP + VERIFY =========
for op_id, op in enumerate(ops):
    op_name = op.get("op_name", "UNKNOWN")
    in_ids = list(op.get("inputs", []))
    out_ids = list(op.get("outputs", []))

    td_ifm0 = tensor_by_idx.get(int(in_ids[0])) if len(in_ids) >= 1 else None
    td_ifm1 = tensor_by_idx.get(int(in_ids[1])) if len(in_ids) >= 2 else None
    td_b    = tensor_by_idx.get(int(in_ids[2])) if len(in_ids) >= 3 else None
    td_ofm  = tensor_by_idx.get(int(out_ids[0])) if len(out_ids) >= 1 else None

    arr_ifm0 = try_get_tensor(td_ifm0["index"]) if td_ifm0 else None
    arr_ifm1 = try_get_tensor(td_ifm1["index"]) if td_ifm1 else None
    arr_b    = try_get_tensor(td_b["index"])    if td_b    else None
    arr_ofm  = try_get_tensor(td_ofm["index"])  if td_ofm  else None

    fname = os.path.join(OUT_DIR, f"op{op_id:03d}_{op_name}.txt")
    with open(fname, "w", encoding="utf-8") as f:
        f.write(f"MODEL : {os.path.basename(TFLITE_PATH)}\n")
        f.write(f"OP #{op_id}: {op_name}\n")

        if op_name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            write_tensor_block(f, "IFM",     td_ifm0, arr_ifm0)
            write_tensor_block(f, "WEIGHTS", td_ifm1, arr_ifm1)
            write_tensor_block(f, "BIAS",    td_b,    arr_b)
            write_tensor_block(f, "OFM",     td_ofm,  arr_ofm)
        elif op_name in ("MUL", "ADD", "SUB"):
            write_tensor_block(f, "INPUT0", td_ifm0, arr_ifm0)
            write_tensor_block(f, "INPUT1", td_ifm1, arr_ifm1)
            write_tensor_block(f, "OFM",    td_ofm,  arr_ofm)
        else:
            write_tensor_block(f, "IFM0", td_ifm0, arr_ifm0)
            write_tensor_block(f, "IFM1", td_ifm1, arr_ifm1)
            write_tensor_block(f, "BIAS", td_b,    arr_b)
            write_tensor_block(f, "OFM",  td_ofm,  arr_ofm)

        # ===== REQUANT INFO + VERIFY (CONV/DW/FC) =====
        if op_name in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"):
            qi, qw, qo = qparams_of(td_ifm0), qparams_of(td_ifm1), qparams_of(td_ofm)
            s_in  = qi["scale_tuple"] if qi else None
            zp_in = qi["zp_tuple"] if qi else None

            # N (channels out)
            N = None
            if arr_ofm is not None and getattr(arr_ofm, "ndim", 0) >= 1:
                N = int(arr_ofm.shape[-1])
            elif td_ofm and td_ofm.get("shape") is not None and len(td_ofm["shape"]) >= 1:
                N = int(td_ofm["shape"][-1])
            if N is None and arr_ifm1 is not None and arr_ifm1.ndim == 4:
                N = int(arr_ifm1.shape[3])
            if N is None: 
                N = 1

            if qw is not None:
                s_w  = broadcast_param(qw["scales"] or [1.0], N, 1.0).astype(np.float64)
                zp_w = broadcast_param(qw["zero_points"] or [0], N, 0).astype(np.int32)
            else:
                s_w = None; zp_w = None

            if qo is not None:
                if qo["scale_tuple"] is not None:
                    s_out  = np.full((N,), float(qo["scale_tuple"]), dtype=np.float64)
                    zp_out = np.full((N,), int(qo["zp_tuple"] or 0), dtype=np.int32)
                else:
                    s_out  = broadcast_param(qo.get("scales") or [1.0], N, 1.0).astype(np.float64)
                    zp_out = broadcast_param(qo.get("zero_points") or [0], N, 0).astype(np.int32)
            else:
                s_out = None; zp_out = None

            f.write("\n=== REQUANT (computed) ===\n")
            f.write(f"s_in: {s_in}, zp_in: {zp_in}\n")
            f.write(f"s_w[0:8]: {None if s_w is None else s_w[:8].tolist()}\n")
            f.write(f"zp_w[0:8]: {None if zp_w is None else zp_w[:8].tolist()}\n")
            f.write(f"s_out[0:8]: {None if s_out is None else s_out[:8].tolist()}\n")
            f.write(f"zp_out[0:8]: {None if zp_out is None else zp_out[:8].tolist()}\n")

            M = rshift = None
            if s_in is not None and s_w is not None and s_out is not None:
                rm = (float(s_in) * s_w) / s_out
                M, rshift = quantize_multiplier_smaller_than_one(rm)
                f.write(f"M[0:8]: {M[:8].tolist()}\n")
                f.write(f"n[0:8]: {rshift[:8].tolist()}\n")
            else:
                f.write("Không đủ tham số để tính (M, n).\n")

            # VERIFY CONV/DEPTHWISE
            if op_name in ("CONV_2D","DEPTHWISE_CONV_2D") and arr_ifm0 is not None and arr_ofm is not None and arr_ifm1 is not None and (M is not None):
                try:
                    ifm_shape = list(arr_ifm0.shape)
                    ofm_shape = list(arr_ofm.shape)
                    hyp = infer_conv_hyperparams(ifm_shape, ofm_shape)
                    sH, sW = hyp["stride"]; padding = hyp["padding"]
                    Hout, Wout = ofm_shape[1], ofm_shape[2]
                    b = arr_b.reshape(-1).astype(np.int32) if arr_b is not None else None
                    Cin = arr_ifm0.shape[3]
                    layout, Kh, Kw = ("HWIO",1,1)
                    if op_name == "CONV_2D":
                        layout, Kh, Kw = detect_conv_layout_and_kernel(arr_ifm1, Cin=Cin, Cout=arr_ofm.shape[-1])
                    else:
                        Kh, Kw = int(arr_ifm1.shape[0]), int(arr_ifm1.shape[1])

                    hs = np.linspace(0, Hout-1, num=min(GRID_H, Hout), dtype=int)
                    ws = np.linspace(0, Wout-1, num=min(GRID_W, Wout), dtype=int)
                    positions = [(int(h), int(w)) for h in hs for w in ws]

                    f.write("\n--- VERIFY SAMPLE OUTPUTS (CONV family, grid) ---\n")
                    f.write(f"stride={(sH,sW)}, padding={padding}, kernel=({Kh},{Kw}), grid={len(hs)}x{len(ws)} points\n")
                    f.write("pos(h,w),ch | acc | M | n | zp_out | y_calc | y_ref | match\n")

                    tested = 0
                    for idx_pos, (hh, ww) in enumerate(positions):
                        for c in range(min(arr_ofm.shape[-1], NUM_VERIFY_CHANNELS)):
                            if idx_pos < DEBUG_FULL_TRACE_MAX:
                                acc = conv_point_acc_int32_debug(
                                    f, arr_ifm0, arr_ifm1, b, hh, ww, c,
                                    (sH,sW), padding, int(zp_in), zp_w,
                                    depthwise=(op_name=="DEPTHWISE_CONV_2D"),
                                    layout=layout, Kh=Kh, Kw=Kw
                                )
                            else:
                                acc = conv_point_acc_int32_fast(
                                    arr_ifm0, arr_ifm1, b, hh, ww, c,
                                    (sH,sW), padding, int(zp_in), zp_w,
                                    depthwise=(op_name=="DEPTHWISE_CONV_2D"),
                                    layout=layout, Kh=Kh, Kw=Kw
                                )
                            mul = srdhm_vec(np.array([acc],dtype=np.int32), np.array([int(M[c])],dtype=np.int32))[0]
                            rq  = rounding_divide_by_pot_scalar(int(mul), int(rshift[c]))
                            y_calc = int(np.clip(int(zp_out[c]) + rq, -128, 127))
                            y_ref  = int(arr_ofm[0, hh, ww, c])
                            ok = "OK" if y_calc == y_ref else "DIFF"
                            f.write(f"({hh},{ww}),{c} | {int(acc)} | {int(M[c])} | {int(rshift[c])} | {int(zp_out[c])} | {y_calc} | {y_ref} | {ok}\n")
                            tested += 1
                    if tested == 0:
                        f.write("(Không có vị trí hợp lệ để kiểm tra)\n")
                except Exception as e:
                    f.write(f"(Verification skipped due to error: {e})\n")

        # ===== VERIFY: MUL / ADD / SUB =====
        if op_name in ("MUL","ADD","SUB") and (arr_ifm0 is not None) and (arr_ifm1 is not None) and (arr_ofm is not None):
            qx = qparams_of(td_ifm0)
            qy = qparams_of(td_ifm1)
            qz = qparams_of(td_ofm)
            if any(q is None or q.get("scale_tuple") is None or q.get("zp_tuple") is None for q in [qx, qy, qz]):
                f.write("\n(Skip eltwise verify: thiếu quant per-tensor)\n")
            else:
                try:
                    if op_name == "MUL":
                        eltwise_mul_debug(f, arr_ifm0, arr_ifm1, arr_ofm, qx, qy, qz)
                    else:
                        eltwise_addsub_debug(f, arr_ifm0, arr_ifm1, arr_ofm, qx, qy, qz, op_name)
                except Exception as e:
                    f.write(f"\n(Eltwise verification error: {e})\n")

        # ===== EXTRA: nếu là Softmax cuối thì dequantize ra xác suất =====
                # ===== EXTRA: nếu là Softmax cuối thì dequantize ra xác suất =====
        if op_name == "SOFTMAX" and arr_ofm is not None:
            qz = qparams_of(td_ofm)
            if qz and qz.get("scale_tuple") is not None and qz.get("zp_tuple") is not None:
                s_out = float(qz["scale_tuple"])
                zp_out = int(qz["zp_tuple"])

                f.write("\n=== DEQUANT FORMULA ===\n")
                f.write(f"prob = (val_int8 - zp) * scale = (val_int8 - ({zp_out})) * {s_out}\n")

                # Dequant toàn bộ vector
                probs = (arr_ofm.astype(np.int32) - zp_out) * s_out
                probs = np.squeeze(probs)  # [1000]

                f.write("\n=== OFM values (int8 → float) ===\n")
                for i, (v_int, v_float) in enumerate(zip(arr_ofm.flatten(), probs)):
                    f.write(f"class {i:4d}: int8={int(v_int):4d}  →  prob={v_float:.6f}\n")

                # Top-5 prediction
                topk = probs.argsort()[-5:][::-1]
                f.write("\n=== TOP-5 PREDICT ===\n")
                for i in topk:
                    f.write(f"class {i}: prob={probs[i]:.6f}\n")


    print(f"✅ Wrote: {fname}")


print(f"\nInput mode: {INPUT_SOURCE}. Copy of input saved to {os.path.join(OUT_DIR,'input_used.npy')}")
print("Hoàn tất. Thư mục chứa file .txt theo lớp (đã thêm mô phỏng chi tiết MUL/ADD/SUB):")
print(os.path.abspath(OUT_DIR))
