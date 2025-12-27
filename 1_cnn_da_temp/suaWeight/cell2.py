import math, re, numpy as np, tensorflow as tf, tensorflow_datasets as tfds
from tensorflow.keras import layers, models

# ========= 1) Kiến trúc BN-less (không BN) =========
def build_efficientnetv2_b0_full_bnless():
    inputs = layers.Input(shape=(224, 224, 3), name='input_layer_36')
    x = layers.Rescaling(1./255, name='rescaling_14')(inputs)
    normalizer = layers.Normalization(
        axis=-1,
        mean=[0.485, 0.456, 0.406],
        variance=[0.229**2, 0.224**2, 0.225**2],
        name='normalization_14'
    )
    x = normalizer(x)

    x = layers.Conv2D(32, 3, strides=2, padding='same', use_bias=True, name='stem_conv')(x)
    x = layers.Activation('swish', name='stem_activation')(x)

    x = layers.Conv2D(16, 3, padding='same', use_bias=True, name='block1a_project_conv')(x)
    x = layers.Activation('swish', name='block1a_project_activation')(x)

    # block2a
    x = layers.Conv2D(64, 3, strides=2, padding='same', use_bias=True, name='block2a_expand_conv')(x)
    x = layers.Activation('swish', name='block2a_expand_activation')(x)
    x = layers.Conv2D(32, 1, padding='same', use_bias=True, name='block2a_project_conv')(x)

    # block2b
    x_skip = x
    x = layers.Conv2D(128, 3, padding='same', use_bias=True, name='block2b_expand_conv')(x)
    x = layers.Activation('swish', name='block2b_expand_activation')(x)
    x = layers.Conv2D(32, 1, padding='same', use_bias=True, name='block2b_project_conv')(x)
    x = layers.Dropout(0.0, name='block2b_drop')(x)
    x = layers.Add(name='block2b_add')([x, x_skip])

    # block3a
    x = layers.Conv2D(128, 3, strides=2, padding='same', use_bias=True, name='block3a_expand_conv')(x)
    x = layers.Activation('swish', name='block3a_expand_activation')(x)
    x = layers.Conv2D(48, 1, padding='same', use_bias=True, name='block3a_project_conv')(x)

    # block3b
    x_skip = x
    x = layers.Conv2D(192, 3, padding='same', use_bias=True, name='block3b_expand_conv')(x)
    x = layers.Activation('swish', name='block3b_expand_activation')(x)
    x = layers.Conv2D(48, 1, padding='same', use_bias=True, name='block3b_project_conv')(x)
    x = layers.Dropout(0.0, name='block3b_drop')(x)
    x = layers.Add(name='block3b_add')([x, x_skip])

    # block4a (stride 2)
    x = layers.Conv2D(192, 1, padding='same', use_bias=True, name='block4a_expand_conv')(x)
    x = layers.Activation('swish', name='block4a_expand_activation')(x)
    x = layers.DepthwiseConv2D(3, strides=2, padding='same', use_bias=True, name='block4a_dwconv2')(x)
    x = layers.Activation('swish', name='block4a_activation')(x)
    se = layers.GlobalAveragePooling2D(name='block4a_se_squeeze')(x)
    se = layers.Reshape((1, 1, 192), name='block4a_se_reshape')(se)
    se = layers.Conv2D(12, 1, activation='swish', name='block4a_se_reduce')(se)
    se = layers.Conv2D(192, 1, activation='sigmoid', name='block4a_se_expand')(se)
    x = layers.Multiply(name='block4a_se_excite')([x, se])
    x = layers.Conv2D(96, 1, padding='same', use_bias=True, name='block4a_project_conv')(x)

    # block4b
    x_skip = x
    x = layers.Conv2D(384, 1, padding='same', use_bias=True, name='block4b_expand_conv')(x)
    x = layers.Activation('swish', name='block4b_expand_activation')(x)
    x = layers.DepthwiseConv2D(3, strides=1, padding='same', use_bias=True, name='block4b_dwconv2')(x)
    x = layers.Activation('swish', name='block4b_activation')(x)
    se = layers.GlobalAveragePooling2D(name='block4b_se_squeeze')(x)
    se = layers.Reshape((1, 1, 384), name='block4b_se_reshape')(se)
    se = layers.Conv2D(24, 1, activation='swish', name='block4b_se_reduce')(se)
    se = layers.Conv2D(384, 1, activation='sigmoid', name='block4b_se_expand')(se)
    x = layers.Multiply(name='block4b_se_excite')([x, se])
    x = layers.Conv2D(96, 1, padding='same', use_bias=True, name='block4b_project_conv')(x)
    x = layers.Dropout(0.0, name='block4b_drop')(x)
    x = layers.Add(name='block4b_add')([x, x_skip])

    # block4c
    x_skip = x
    x = layers.Conv2D(384, 1, padding='same', use_bias=True, name='block4c_expand_conv')(x)
    x = layers.Activation('swish', name='block4c_expand_activation')(x)
    x = layers.DepthwiseConv2D(3, strides=1, padding='same', use_bias=True, name='block4c_dwconv2')(x)
    x = layers.Activation('swish', name='block4c_activation')(x)
    se = layers.GlobalAveragePooling2D(name='block4c_se_squeeze')(x)
    se = layers.Reshape((1, 1, 384), name='block4c_se_reshape')(se)
    se = layers.Conv2D(24, 1, activation='swish', name='block4c_se_reduce')(se)
    se = layers.Conv2D(384, 1, activation='sigmoid', name='block4c_se_expand')(se)
    x = layers.Multiply(name='block4c_se_excite')([x, se])
    x = layers.Conv2D(96, 1, padding='same', use_bias=True, name='block4c_project_conv')(x)
    x = layers.Dropout(0.0, name='block4c_drop')(x)
    x = layers.Add(name='block4c_add')([x, x_skip])

    # block5a
    x = layers.Conv2D(576, 1, padding='same', use_bias=True, name='block5a_expand_conv')(x)
    x = layers.Activation('swish', name='block5a_expand_activation')(x)
    x = layers.DepthwiseConv2D(3, strides=1, padding='same', use_bias=True, name='block5a_dwconv2')(x)
    x = layers.Activation('swish', name='block5a_activation')(x)
    se = layers.GlobalAveragePooling2D(name='block5a_se_squeeze')(x)
    se = layers.Reshape((1, 1, 576), name='block5a_se_reshape')(se)
    se = layers.Conv2D(24, 1, activation='swish', name='block5a_se_reduce')(se)
    se = layers.Conv2D(576, 1, activation='sigmoid', name='block5a_se_expand')(se)
    x = layers.Multiply(name='block5a_se_excite')([x, se])
    x = layers.Conv2D(112, 1, padding='same', use_bias=True, name='block5a_project_conv')(x)

    # block5b
    x_skip = x
    x = layers.Conv2D(672, 1, padding='same', use_bias=True, name='block5b_expand_conv')(x)
    x = layers.Activation('swish', name='block5b_expand_activation')(x)
    x = layers.DepthwiseConv2D(3, strides=1, padding='same', use_bias=True, name='block5b_dwconv2')(x)
    x = layers.Activation('swish', name='block5b_activation')(x)
    se = layers.GlobalAveragePooling2D(name='block5b_se_squeeze')(x)
    se = layers.Reshape((1, 1, 672), name='block5b_se_reshape')(se)
    se = layers.Conv2D(28, 1, activation='swish', name='block5b_se_reduce')(se)
    se = layers.Conv2D(672, 1, activation='sigmoid', name='block5b_se_expand')(se)
    x = layers.Multiply(name='block5b_se_excite')([x, se])
    x = layers.Conv2D(112, 1, padding='same', use_bias=True, name='block5b_project_conv')(x)
    x = layers.Dropout(0.0, name='block5b_drop')(x)
    x = layers.Add(name='block5b_add')([x, x_skip])

    # block5c
    x_skip = x
    x = layers.Conv2D(672, 1, padding='same', use_bias=True, name='block5c_expand_conv')(x)
    x = layers.Activation('swish', name='block5c_expand_activation')(x)
    x = layers.DepthwiseConv2D(3, strides=1, padding='same', use_bias=True, name='block5c_dwconv2')(x)
    x = layers.Activation('swish', name='block5c_activation')(x)
    se = layers.GlobalAveragePooling2D(name='block5c_se_squeeze')(x)
    se = layers.Reshape((1, 1, 672), name='block5c_se_reshape')(se)
    se = layers.Conv2D(28, 1, activation='swish', name='block5c_se_reduce')(se)
    se = layers.Conv2D(672, 1, activation='sigmoid', name='block5c_se_expand')(se)
    x = layers.Multiply(name='block5c_se_excite')([x, se])
    x = layers.Conv2D(112, 1, padding='same', use_bias=True, name='block5c_project_conv')(x)
    x = layers.Dropout(0.0, name='block5c_drop')(x)
    x = layers.Add(name='block5c_add')([x, x_skip])

    # block5d
    x_skip = x
    x = layers.Conv2D(672, 1, padding='same', use_bias=True, name='block5d_expand_conv')(x)
    x = layers.Activation('swish', name='block5d_expand_activation')(x)
    x = layers.DepthwiseConv2D(3, strides=1, padding='same', use_bias=True, name='block5d_dwconv2')(x)
    x = layers.Activation('swish', name='block5d_activation')(x)
    se = layers.GlobalAveragePooling2D(name='block5d_se_squeeze')(x)
    se = layers.Reshape((1, 1, 672), name='block5d_se_reshape')(se)
    se = layers.Conv2D(28, 1, activation='swish', name='block5d_se_reduce')(se)
    se = layers.Conv2D(672, 1, activation='sigmoid', name='block5d_se_expand')(se)
    x = layers.Multiply(name='block5d_se_excite')([x, se])
    x = layers.Conv2D(112, 1, padding='same', use_bias=True, name='block5d_project_conv')(x)
    x = layers.Dropout(0.0, name='block5d_drop')(x)
    x = layers.Add(name='block5d_add')([x, x_skip])

    # block5e
    x_skip = x
    x = layers.Conv2D(672, 1, padding='same', use_bias=True, name='block5e_expand_conv')(x)
    x = layers.Activation('swish', name='block5e_expand_activation')(x)
    x = layers.DepthwiseConv2D(3, strides=1, padding='same', use_bias=True, name='block5e_dwconv2')(x)
    x = layers.Activation('swish', name='block5e_activation')(x)
    se = layers.GlobalAveragePooling2D(name='block5e_se_squeeze')(x)
    se = layers.Reshape((1, 1, 672), name='block5e_se_reshape')(se)
    se = layers.Conv2D(28, 1, activation='swish', name='block5e_se_reduce')(se)
    se = layers.Conv2D(672, 1, activation='sigmoid', name='block5e_se_expand')(se)
    x = layers.Multiply(name='block5e_se_excite')([x, se])
    x = layers.Conv2D(112, 1, padding='same', use_bias=True, name='block5e_project_conv')(x)
    x = layers.Dropout(0.0, name='block5e_drop')(x)
    x = layers.Add(name='block5e_add')([x, x_skip])

    # block6a
    x = layers.Conv2D(672, 1, padding='same', use_bias=True, name='block6a_expand_conv')(x)
    x = layers.Activation('swish', name='block6a_expand_activation')(x)
    x = layers.DepthwiseConv2D(3, strides=2, padding='same', use_bias=True, name='block6a_dwconv2')(x)
    x = layers.Activation('swish', name='block6a_activation')(x)
    se = layers.GlobalAveragePooling2D(name='block6a_se_squeeze')(x)
    se = layers.Reshape((1, 1, 672), name='block6a_se_reshape')(se)
    se = layers.Conv2D(28, 1, activation='swish', name='block6a_se_reduce')(se)
    se = layers.Conv2D(672, 1, activation='sigmoid', name='block6a_se_expand')(se)
    x = layers.Multiply(name='block6a_se_excite')([x, se])
    x = layers.Conv2D(192, 1, padding='same', use_bias=True, name='block6a_project_conv')(x)

    # block6b
    x_skip = x
    x = layers.Conv2D(1152, 1, padding='same', use_bias=True, name='block6b_expand_conv')(x)
    x = layers.Activation('swish', name='block6b_expand_activation')(x)
    x = layers.DepthwiseConv2D(3, strides=1, padding='same', use_bias=True, name='block6b_dwconv2')(x)
    x = layers.Activation('swish', name='block6b_activation')(x)
    se = layers.GlobalAveragePooling2D(name='block6b_se_squeeze')(x)
    se = layers.Reshape((1, 1, 1152), name='block6b_se_reshape')(se)
    se = layers.Conv2D(48, 1, activation='swish', name='block6b_se_reduce')(se)
    se = layers.Conv2D(1152, 1, activation='sigmoid', name='block6b_se_expand')(se)
    x = layers.Multiply(name='block6b_se_excite')([x, se])
    x = layers.Conv2D(192, 1, padding='same', use_bias=True, name='block6b_project_conv')(x)
    x = layers.Dropout(0.0, name='block6b_drop')(x)
    x = layers.Add(name='block6b_add')([x, x_skip])

    # block6c
    x_skip = x
    x = layers.Conv2D(1152, 1, padding='same', use_bias=True, name='block6c_expand_conv')(x)
    x = layers.Activation('swish', name='block6c_expand_activation')(x)
    x = layers.DepthwiseConv2D(3, strides=1, padding='same', use_bias=True, name='block6c_dwconv2')(x)
    x = layers.Activation('swish', name='block6c_activation')(x)
    se = layers.GlobalAveragePooling2D(name='block6c_se_squeeze')(x)
    se = layers.Reshape((1, 1, 1152), name='block6c_se_reshape')(se)
    se = layers.Conv2D(48, 1, activation='swish', name='block6c_se_reduce')(se)
    se = layers.Conv2D(1152, 1, activation='sigmoid', name='block6c_se_expand')(se)
    x = layers.Multiply(name='block6c_se_excite')([x, se])
    x = layers.Conv2D(192, 1, padding='same', use_bias=True, name='block6c_project_conv')(x)
    x = layers.Dropout(0.0, name='block6c_drop')(x)
    x = layers.Add(name='block6c_add')([x, x_skip])

    # block6d
    x_skip = x
    x = layers.Conv2D(1152, 1, padding='same', use_bias=True, name='block6d_expand_conv')(x)
    x = layers.Activation('swish', name='block6d_expand_activation')(x)
    x = layers.DepthwiseConv2D(3, strides=1, padding='same', use_bias=True, name='block6d_dwconv2')(x)
    x = layers.Activation('swish', name='block6d_activation')(x)
    se = layers.GlobalAveragePooling2D(name='block6d_se_squeeze')(x)
    se = layers.Reshape((1, 1, 1152), name='block6d_se_reshape')(se)
    se = layers.Conv2D(48, 1, activation='swish', name='block6d_se_reduce')(se)
    se = layers.Conv2D(1152, 1, activation='sigmoid', name='block6d_se_expand')(se)
    x = layers.Multiply(name='block6d_se_excite')([x, se])
    x = layers.Conv2D(192, 1, padding='same', use_bias=True, name='block6d_project_conv')(x)
    x = layers.Dropout(0.0, name='block6d_drop')(x)
    x = layers.Add(name='block6d_add')([x, x_skip])

    # block6e
    x_skip = x
    x = layers.Conv2D(1152, 1, padding='same', use_bias=True, name='block6e_expand_conv')(x)
    x = layers.Activation('swish', name='block6e_expand_activation')(x)
    x = layers.DepthwiseConv2D(3, strides=1, padding='same', use_bias=True, name='block6e_dwconv2')(x)
    x = layers.Activation('swish', name='block6e_activation')(x)
    se = layers.GlobalAveragePooling2D(name='block6e_se_squeeze')(x)
    se = layers.Reshape((1, 1, 1152), name='block6e_se_reshape')(se)
    se = layers.Conv2D(48, 1, activation='swish', name='block6e_se_reduce')(se)
    se = layers.Conv2D(1152, 1, activation='sigmoid', name='block6e_se_expand')(se)
    x = layers.Multiply(name='block6e_se_excite')([x, se])
    x = layers.Conv2D(192, 1, padding='same', use_bias=True, name='block6e_project_conv')(x)
    x = layers.Dropout(0.0, name='block6e_drop')(x)
    x = layers.Add(name='block6e_add')([x, x_skip])

    # block6f
    x_skip = x
    x = layers.Conv2D(1152, 1, padding='same', use_bias=True, name='block6f_expand_conv')(x)
    x = layers.Activation('swish', name='block6f_expand_activation')(x)
    x = layers.DepthwiseConv2D(3, strides=1, padding='same', use_bias=True, name='block6f_dwconv2')(x)
    x = layers.Activation('swish', name='block6f_activation')(x)
    se = layers.GlobalAveragePooling2D(name='block6f_se_squeeze')(x)
    se = layers.Reshape((1, 1, 1152), name='block6f_se_reshape')(se)
    se = layers.Conv2D(48, 1, activation='swish', name='block6f_se_reduce')(se)
    se = layers.Conv2D(1152, 1, activation='sigmoid', name='block6f_se_expand')(se)
    x = layers.Multiply(name='block6f_se_excite')([x, se])
    x = layers.Conv2D(192, 1, padding='same', use_bias=True, name='block6f_project_conv')(x)
    x = layers.Dropout(0.0, name='block6f_drop')(x)
    x = layers.Add(name='block6f_add')([x, x_skip])

    # block6g
    x_skip = x
    x = layers.Conv2D(1152, 1, padding='same', use_bias=True, name='block6g_expand_conv')(x)
    x = layers.Activation('swish', name='block6g_expand_activation')(x)
    x = layers.DepthwiseConv2D(3, strides=1, padding='same', use_bias=True, name='block6g_dwconv2')(x)
    x = layers.Activation('swish', name='block6g_activation')(x)
    se = layers.GlobalAveragePooling2D(name='block6g_se_squeeze')(x)
    se = layers.Reshape((1, 1, 1152), name='block6g_se_reshape')(se)
    se = layers.Conv2D(48, 1, activation='swish', name='block6g_se_reduce')(se)
    se = layers.Conv2D(1152, 1, activation='sigmoid', name='block6g_se_expand')(se)
    x = layers.Multiply(name='block6g_se_excite')([x, se])
    x = layers.Conv2D(192, 1, padding='same', use_bias=True, name='block6g_project_conv')(x)
    x = layers.Dropout(0.0, name='block6g_drop')(x)
    x = layers.Add(name='block6g_add')([x, x_skip])

    # block6h
    x_skip = x
    x = layers.Conv2D(1152, 1, padding='same', use_bias=True, name='block6h_expand_conv')(x)
    x = layers.Activation('swish', name='block6h_expand_activation')(x)
    x = layers.DepthwiseConv2D(3, strides=1, padding='same', use_bias=True, name='block6h_dwconv2')(x)
    x = layers.Activation('swish', name='block6h_activation')(x)
    se = layers.GlobalAveragePooling2D(name='block6h_se_squeeze')(x)
    se = layers.Reshape((1, 1, 1152), name='block6h_se_reshape')(se)
    se = layers.Conv2D(48, 1, activation='swish', name='block6h_se_reduce')(se)
    se = layers.Conv2D(1152, 1, activation='sigmoid', name='block6h_se_expand')(se)
    x = layers.Multiply(name='block6h_se_excite')([x, se])
    x = layers.Conv2D(192, 1, padding='same', use_bias=True, name='block6h_project_conv')(x)
    x = layers.Dropout(0.0, name='block6h_drop')(x)
    x = layers.Add(name='block6h_add')([x, x_skip])

    x = layers.Conv2D(1280, 1, padding='same', use_bias=True, name='top_conv')(x)
    x = layers.Activation('swish', name='top_activation')(x)
    x = layers.GlobalAveragePooling2D(name='avg_pool')(x)
    x = layers.Dropout(0.2, name='top_dropout')(x)
    outputs = layers.Dense(1000, activation='softmax', name='predictions')(x)
    return models.Model(inputs, outputs, name='build_efficientnetv2_b0_full_bnless')

target_model = build_efficientnetv2_b0_full_bnless()
print("Target (BN-less) layers:", len(target_model.layers))

# ========= 2) Tải model tham chiếu (có BN, ImageNet) =========
from tensorflow.keras.applications import EfficientNetV2B0
ref_model = EfficientNetV2B0(weights="imagenet", include_top=True)

# ========= 3) Index depthwise và BN theo block =========
def block_tag_from_name(name: str) -> str:
    m = re.match(r'^(block\d+[a-h])_', name)
    return m.group(1) if m else ""

def build_ref_depthwise_bn_index(ref_model):
    ref_layers_by_name = {l.name: l for l in ref_model.layers}
    ref_layers_seq = list(ref_model.layers)
    depthwise_by_block = {}
    for l in ref_layers_seq:
        if isinstance(l, layers.DepthwiseConv2D):
            tag = block_tag_from_name(l.name)
            if tag:
                depthwise_by_block[tag] = l
    bn_after_by_block = {}
    name_to_idx = {l.name: i for i, l in enumerate(ref_layers_seq)}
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
    return ref_layers_by_name, ref_layers_seq, depthwise_by_block, bn_after_by_block

ref_layers_by_name, ref_layers_seq, depthwise_by_block, bn_after_by_block = build_ref_depthwise_bn_index(ref_model)

# ========= 4) Fuse conv/depthwise với BN =========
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

ref_layers = {l.name: l for l in ref_model.layers}
tgt_layers = {l.name: l for l in target_model.layers}

num_fused = num_direct = 0
missing = []

for name, layer in tgt_layers.items():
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
        if ('se_reduce' in name) or ('se_expand' in name):
            if isinstance(ref_conv, layers.Conv2D):
                layer.set_weights(ref_conv.get_weights()); num_direct += 1
            else:
                missing.append((name, "SE conv no match"))
            continue

        if isinstance(ref_conv, layers.Conv2D):
            bn_name_guess = name.replace('_conv', '_bn') if name.endswith('_conv') else None
            ref_bn = ref_layers.get(bn_name_guess, None) if bn_name_guess else None
            if ref_bn is None:
                tag = block_tag_from_name(name)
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
                W, b = get_conv_weights_with_bias(ref_conv)
                layer.set_weights([W, b]); num_direct += 1
        else:
            missing.append((name, "no matching ref conv"))
        continue

    if isinstance(layer, layers.Dense) and layer.name == 'predictions':
        ref_dense = ref_layers.get('predictions', None)
        if ref_dense is None:
            ref_dense = [l for l in ref_model.layers if isinstance(l, layers.Dense)][-1]
        layer.set_weights(ref_dense.get_weights()); num_direct += 1
        continue

print(f"Fused convs: {num_fused} | Direct-copied: {num_direct} | Missing: {len(missing)}")
if missing:
    for n, why in missing[:20]:
        print(" -", n, "→", why)
    if len(missing) > 20:
        print(f" ... and {len(missing)-20} more")

# Khóa Normalization layer (mean/std là hằng)
for l in target_model.layers:
    if isinstance(l, layers.Normalization):
        l.trainable = False

# (Tuỳ chọn) lưu trọng số fused
target_model.save_weights("fused_bnless.weights.h5")
print("Saved weights to fused_bnless.weights.h5")

# ========= 5) ĐÁNH GIÁ trên 300 ảnh ImageNet-V2 =========
def get_imagenet_v2_batch(n=300, resize=(224, 224)):
    ds = tfds.load('imagenet_v2', split='test', as_supervised=True)
    ds = ds.take(n).map(
        lambda img, lab: (tf.image.resize(img, resize), lab),
        num_parallel_calls=tf.data.AUTOTUNE
    ).batch(n).prefetch(1)
    imgs, labels = next(iter(ds))
    imgs = tf.cast(imgs, tf.float32)  # [0..255], vì model đã có Rescaling+Normalization
    return imgs, labels

def top1_top5_from_logits(logits, labels_np):
    top1 = (np.argmax(logits, axis=-1) == labels_np).mean()
    top5_idx = np.argpartition(logits, -5, axis=1)[:, -5:]
    top5 = np.mean([lbl in row for lbl, row in zip(labels_np, top5_idx)])
    return float(top1), float(top5)

# chạy đánh giá cho model BN-less đã fuse
imgs, labels = get_imagenet_v2_batch(n=300)
logits = target_model.predict(imgs, verbose=0)
t1, t5 = top1_top5_from_logits(logits, labels.numpy())
print(f"\nFUSED(BN-less) on 300 ImageNet-V2 images → Top-1: {t1*100:.2f}% | Top-5: {t5*100:.2f}%")

# # (Tuỳ chọn) baseline tham chiếu — bật nếu muốn so sánh:
# ref_logits = ref_model.predict(imgs, verbose=0)
# rt1, rt5 = top1_top5_from_logits(ref_logits, labels.numpy())
# print(f"REF(With BN) on same 300 → Top-1: {rt1*100:.2f}% | Top-5: {rt5*100:.2f}%")
# rt1, rt5 = top1_top5_from_logits(ref_logits, labels.numpy())
# print(f"REF(With BN) on same 300 → Top-1: {rt1*100:.2f}% | Top-5: {rt5*100:.2f}%")
