"""
convert_mini_model_int8.py
- Xây model "mini BN-less" gồm các layer bạn yêu cầu.
- Gán weights từ EfficientNetV2B0 (ImageNet) nếu có thể (fuse BN -> conv).
- Convert sang TFLite FP32 và thử quantize full-integer INT8 (fallback sang dynamic-range nếu cần).
- Lưu file 'mini_bnless_fp32.tflite' và 'mini_bnless_int8.tflite' (hoặc dynamic-range file).
"""

import re, sys, numpy as np, tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetV2B0

# -----------------------
# 1) Build minimal model
# -----------------------
def build_mini_bnless():
    inputs = layers.Input(shape=(224,224,3), name='input_layer')
    x = layers.Rescaling(1./255, name='rescaling')(inputs)
    # fixed normalization (mean/std). Using variance = std^2 (same as your file)
    normalizer = layers.Normalization(axis=-1,
                                      mean=[0.485,0.456,0.406],
                                      variance=[0.229**2,0.224**2,0.225**2],
                                      name='normalization')
    x = normalizer(x)

    x = layers.Conv2D(32, 3, strides=2, padding='same', use_bias=True, name='stem_conv')(x)
    x = layers.Activation('swish', name='stem_activation')(x)

    x = layers.Conv2D(16, 3, padding='same', use_bias=True, name='block1a_project_conv')(x)
    x = layers.Activation('swish', name='block1a_project_activation')(x)

    # block2a
    x = layers.Conv2D(64, 3, strides=2, padding='same', use_bias=True, name='block2a_expand_conv')(x)
    x = layers.Activation('swish', name='block2a_expand_activation')(x)
    x = layers.Conv2D(32, 1, padding='same', use_bias=True, name='block2a_project_conv')(x)

    # block2b (residual)
    x_skip = x
    x = layers.Conv2D(128, 3, padding='same', use_bias=True, name='block2b_expand_conv')(x)
    x = layers.Activation('swish', name='block2b_expand_activation')(x)
    x = layers.Conv2D(32, 1, padding='same', use_bias=True, name='block2b_project_conv')(x)
    x = layers.Dropout(0.0, name='block2b_drop')(x)
    x = layers.Add(name='block2b_add')([x, x_skip])

    # (for tflite classification head, add global avg + dense 1000)
    x = layers.GlobalAveragePooling2D(name='avg_pool')(x)
    outputs = layers.Dense(1000, activation='softmax', name='predictions')(x)

    model = models.Model(inputs, outputs, name='mini_efficientnetv2_bnless')
    # lock normalization
    for l in model.layers:
        if isinstance(l, layers.Normalization):
            l.trainable = False
    return model

# -----------------------
# 2) Helper: matching & fuse BN
# -----------------------
def block_tag_from_name(name: str) -> str:
    m = re.match(r'^(block\d+[a-h])_', name)
    return m.group(1) if m else ""

def get_conv_weights_with_bias(layer):
    w = layer.get_weights()
    if not w:
        raise ValueError(f"{layer.name} has no weights")
    W = w[0]
    if isinstance(layer, layers.DepthwiseConv2D):
        out_ch = W.shape[2] * W.shape[3]
    else:
        out_ch = W.shape[-1]
    b = w[1] if len(w) >= 2 else np.zeros(out_ch, dtype=W.dtype)
    return W, b

def fuse_conv_or_depthwise_with_bn(conv_layer, bn_layer):
    W, b = get_conv_weights_with_bias(conv_layer)
    gamma, beta, mean, var = bn_layer.get_weights()
    eps = bn_layer.epsilon
    scale = gamma / np.sqrt(var + eps)
    if isinstance(conv_layer, layers.DepthwiseConv2D):
        in_c, depth_mult = W.shape[2], W.shape[3]
        Wf = W * scale.reshape(1,1,in_c,depth_mult)
    else:
        out_c = W.shape[-1]
        Wf = W * scale.reshape(1,1,1,out_c)
    bf = beta + (b - mean) * scale
    return [Wf, bf]

# -----------------------
# 3) Try load reference and copy/fuse weights
# -----------------------
def copy_and_fuse_weights_to_mini(mini_model, verbose=True):
    # load reference model with imagenet weights (may download ~20-90MB)
    ref_model = EfficientNetV2B0(weights="imagenet", include_top=True)
    ref_layers_by_name = {l.name: l for l in ref_model.layers}
    ref_layers_seq = list(ref_model.layers)
    # index depthwise + bn by block tag
    depthwise_by_block = {}
    for l in ref_layers_seq:
        if isinstance(l, layers.DepthwiseConv2D):
            tag = block_tag_from_name(l.name)
            if tag: depthwise_by_block[tag] = l
    bn_after_by_block = {}
    name_to_idx = {l.name: i for i,l in enumerate(ref_layers_seq)}
    for tag, dw in depthwise_by_block.items():
        i = name_to_idx[dw.name]
        bn_layer = None
        for j in range(i+1, min(i+10, len(ref_layers_seq))):
            cand = ref_layers_seq[j]
            if isinstance(cand, layers.BatchNormalization) and block_tag_from_name(cand.name) == tag:
                bn_layer = cand; break
        if bn_layer is None:
            for j in range(i+1, len(ref_layers_seq)):
                cand = ref_layers_seq[j]
                if isinstance(cand, layers.BatchNormalization) and block_tag_from_name(cand.name) == tag:
                    bn_layer = cand; break
        if bn_layer is not None:
            bn_after_by_block[tag] = bn_layer

    ref_layers = {l.name: l for l in ref_model.layers}
    tgt_layers = {l.name: l for l in mini_model.layers}

    num_fused = num_direct = 0
    missing = []

    for name, layer in tgt_layers.items():
        # skip Normalization etc
        if isinstance(layer, layers.DepthwiseConv2D):
            tag = block_tag_from_name(name)
            ref_dw = depthwise_by_block.get(tag, None)
            ref_bn = bn_after_by_block.get(tag, None)
            if ref_dw is not None and ref_bn is not None:
                Wf, bf = fuse_conv_or_depthwise_with_bn(ref_dw, ref_bn)
                layer.set_weights([Wf, bf]); num_fused += 1
            elif ref_dw is not None:
                W, b = get_conv_weights_with_bias(ref_dw)
                layer.set_weights([W, b]); num_direct += 1
            else:
                missing.append((name, f"no depthwise found in ref for {tag}"))
            continue

        if isinstance(layer, layers.Conv2D):
            ref_conv = ref_layers.get(name, None)
            # some conv names match exactly, some don't -> fallback search by block tag
            if ref_conv is None:
                # search candidates with same block tag and similar shape
                tag = block_tag_from_name(name)
                candidates = [l for l in ref_layers_seq if isinstance(l, layers.Conv2D) and block_tag_from_name(l.name)==tag]
                if candidates:
                    # pick first candidate (best-effort)
                    ref_conv = candidates[0]

            if isinstance(ref_conv, layers.Conv2D):
                # try to find bn after this conv
                bn_name_guess = None
                if ref_conv.name.endswith('_conv'):
                    bn_name_guess = ref_conv.name.replace('_conv', '_bn')
                ref_bn = ref_layers.get(bn_name_guess, None) if bn_name_guess else None

                if ref_bn is None:
                    tag = block_tag_from_name(ref_conv.name)
                    idx = [i for i,l in enumerate(ref_layers_seq) if l.name == ref_conv.name]
                    if idx:
                        start = idx[0]
                        for j in range(start+1, min(start+10, len(ref_layers_seq))):
                            cand = ref_layers_seq[j]
                            if isinstance(cand, layers.BatchNormalization) and block_tag_from_name(cand.name) == tag:
                                ref_bn = cand; break

                if isinstance(ref_bn, layers.BatchNormalization):
                    Wf, bf = fuse_conv_or_depthwise_with_bn(ref_conv, ref_bn)
                    layer.set_weights([Wf, bf]); num_fused += 1
                else:
                    # direct copy
                    W, b = get_conv_weights_with_bias(ref_conv)
                    layer.set_weights([W, b]); num_direct += 1
            else:
                missing.append((name, "no matching ref conv"))
            continue

        if isinstance(layer, layers.Dense) and layer.name == 'predictions':
            # get last dense from ref
            ref_dense = ref_layers.get('predictions', None)
            if ref_dense is None:
                ref_dense = [l for l in ref_model.layers if isinstance(l, layers.Dense)][-1]
            layer.set_weights(ref_dense.get_weights()); num_direct += 1
            continue

    if verbose:
        print(f"Fused convs: {num_fused} | Direct-copied: {num_direct} | Missing: {len(missing)}")
        if missing:
            for n, why in missing:
                print(" -", n, "→", why)
    return

# -----------------------
# 4) Representative dataset helper
# -----------------------
def get_imagenet_v2_batch(n=300, resize=(224,224)):
    # attempt to load ImageNetV2 via tensorflow_datasets (may download)
    try:
        import tensorflow_datasets as tfds
        ds = tfds.load('imagenet_v2', split='test', as_supervised=True)
        ds = ds.take(n).map(lambda img, lab: (tf.image.resize(img, resize), lab),
                            num_parallel_calls=tf.data.AUTOTUNE).batch(n).prefetch(1)
        imgs, labels = next(iter(ds))
        imgs = tf.cast(imgs, tf.float32)  # [0..255]
        return imgs, labels
    except Exception as e:
        print("[WARN] Không thể tải ImageNet-V2 tự động:", e)
        raise

# -----------------------
# 5) Convert to TFLite (FP32 + INT8)
# -----------------------
def convert_and_save_tflite(mini_model, imgs_for_rep=None, out_prefix="mini_bnless"):
    # # FP32 first
    # converter_fp32 = tf.lite.TFLiteConverter.from_keras_model(mini_model)
    # tflite_fp32_model = converter_fp32.convert()
    # fp32_path = f"{out_prefix}_fp32.tflite"
    # with open(fp32_path, "wb") as f:
    #     f.write(tflite_fp32_model)
    # print("Saved FP32 tflite:", fp32_path)

    # INT8
    def representative_gen():
        if imgs_for_rep is None:
            raise RuntimeError("Representative images not supplied for full-int8 conversion")
        # imgs_for_rep: tensor or numpy array in float32 [0..255]
        arr = imgs_for_rep.numpy() if hasattr(imgs_for_rep, "numpy") else np.array(imgs_for_rep)
        # yield up to 128 samples single-batch
        for i in range(min(128, arr.shape[0])):
            yield [np.expand_dims(arr[i], 0).astype(np.float32)]

    converter_int8 = tf.lite.TFLiteConverter.from_keras_model(mini_model)
    converter_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    converter_int8.representative_dataset = representative_gen
    # try full-integer
    converter_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter_int8.inference_input_type = tf.int8
    converter_int8.inference_output_type = tf.int8

    try:
        tflite_int8 = converter_int8.convert()
        int8_path = f"{out_prefix}_int8.tflite"
        with open(int8_path, "wb") as f:
            f.write(tflite_int8)
        print("Saved INT8 (full-integer) tflite:", int8_path)
        int8_mode = "full-int8"
    except Exception as e:
        print("[INT8] Full-integer failed, fallback to dynamic-range. Error:", e)
        converter_dr = tf.lite.TFLiteConverter.from_keras_model(mini_model)
        converter_dr.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_dr = converter_dr.convert()
        dr_path = f"{out_prefix}_dynamic_range.tflite"
        with open(dr_path, "wb") as f:
            f.write(tflite_dr)
        print("Saved dynamic-range tflite:", dr_path)
        int8_mode = "dynamic-range"
    return

# -----------------------
# 6) Main orchestration
# -----------------------
if __name__ == "__main__":
    print("Build mini model...")
    mini = build_mini_bnless()
    mini.summary()

    print("\nAttempt to copy/fuse weights from EfficientNetV2B0 ImageNet...")
    try:
        copy_and_fuse_weights_to_mini(mini, verbose=True)
    except Exception as e:
        print("Warning: failed to copy/fuse automatically:", e)
        print("Proceeding with random-initialized conv weights (you can set weights manually).")

    # load representative images (try ImageNet-V2)
    imgs = None
    try:
        imgs, labels = get_imagenet_v2_batch(n=300)
        print("Got representative imgs from ImageNet-V2.")
    except Exception as e:
        print("Could not get ImageNet-V2. You should provide a representative dataset (numpy array) or modify code.")
        print("Exiting to let user provide images.")
        sys.exit(1)

    # convert and save
    convert_and_save_tflite(mini, imgs_for_rep=imgs, out_prefix="mini_bnless")

    print("Done.")
