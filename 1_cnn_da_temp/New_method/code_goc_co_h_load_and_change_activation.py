
import re, numpy as np, tensorflow as tf, tensorflow_datasets as tfds
from tensorflow.keras import layers, models

print("TensorFlow:", tf.__version__)

# ========= 1) Định nghĩa EfficientNetV2-B0 BN-less =========
def build_efficientnetv2_b0_full_bnless():
    inputs = layers.Input(shape=(224, 224, 3), name='input_layer')
    x = layers.Rescaling(1./255, name='rescaling')(inputs)
    x = layers.Normalization(
        axis=-1,
        mean=[0.485, 0.456, 0.406],
        variance=[0.229**2, 0.224**2, 0.225**2],
        name='normalization'
    )(x)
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
# ========= 2) Load BN-less weights =========
target_model = build_efficientnetv2_b0_full_bnless()
target_model.load_weights("fused_bnless.weights.h5")
print("✅ Loaded fused_bnless.weights.h5")
print("Model BN-less layers:", len(target_model.layers))


# ========= 3) Định nghĩa h-sigmoid & h-swish =========
@tf.function
def hsigmoid(x):
    return tf.nn.relu6(x + 3.0) / 6.0

@tf.function
def hswish(x):
    return x * hsigmoid(x)


# ========= 4) Clone model với h-activation =========
def clone_swap_activation(layer):
    # Activation layer riêng
    if isinstance(layer, tf.keras.layers.Activation):
        name = getattr(layer.activation, '__name__', '')
        if name in ('silu', 'swish'):
            return tf.keras.layers.Activation(hswish, name=layer.name)
        if name == 'sigmoid':
            return tf.keras.layers.Activation(hsigmoid, name=layer.name)
        return layer

    # Các layer có config 'activation'
    if hasattr(layer, 'get_config'):
        cfg = layer.get_config()
        if 'activation' in cfg:
            act = cfg.get('activation')
            if isinstance(act, str):
                if act.lower() in ('silu', 'swish'):
                    cfg['activation'] = hswish
                    return layer.__class__.from_config(cfg)
                elif act.lower() == 'sigmoid':
                    cfg['activation'] = hsigmoid
                    return layer.__class__.from_config(cfg)
            elif callable(act):
                act_name = getattr(act, '__name__', '')
                if act_name in ('silu', 'swish'):
                    cfg['activation'] = hswish
                    return layer.__class__.from_config(cfg)
                elif act_name == 'sigmoid':
                    cfg['activation'] = hsigmoid
                    return layer.__class__.from_config(cfg)
    return layer

with tf.keras.utils.custom_object_scope({'hsigmoid': hsigmoid, 'hswish': hswish}):
    model_h = tf.keras.models.clone_model(target_model, clone_function=clone_swap_activation)
model_h.set_weights(target_model.get_weights())
print("✅ Swapped activations → h-swish / h-sigmoid")


# ========= 5) Hàm đánh giá nhanh (Top-1 / Top-5) =========
def get_imagenet_v2_batch(n=1000, resize=(224, 224)):
    ds = tfds.load('imagenet_v2', split='test', as_supervised=True)
    ds = ds.take(n).map(
        lambda img, lab: (tf.image.resize(img, resize), lab),
        num_parallel_calls=tf.data.AUTOTUNE
    ).batch(n).prefetch(1)
    imgs, labels = next(iter(ds))
    imgs = tf.cast(imgs, tf.float32)  # vì model đã có Rescaling + Normalization
    return imgs, labels

def top1_top5_from_logits(logits, labels_np):
    top1 = (np.argmax(logits, axis=-1) == labels_np).mean()
    top5_idx = np.argpartition(logits, -5, axis=1)[:, -5:]
    top5 = np.mean([lbl in row for lbl, row in zip(labels_np, top5_idx)])
    return float(top1), float(top5)


# ========= 6) Evaluate trước và sau khi đổi activation =========
imgs, labels = get_imagenet_v2_batch(n=1000)

print("\n🔹 Evaluate model BN-less (swish/sigmoid)")
logits0 = target_model.predict(imgs, verbose=0)
t1, t5 = top1_top5_from_logits(logits0, labels.numpy())
print(f"BN-less Top-1: {t1*100:.2f}% | Top-5: {t5*100:.2f}%")

print("\n🔹 Evaluate model h-activation (h-swish/h-sigmoid)")
logits1 = model_h.predict(imgs, verbose=0)
t1h, t5h = top1_top5_from_logits(logits1, labels.numpy())
print(f"H-activation Top-1: {t1h*100:.2f}% | Top-5: {t5h*100:.2f}%")

# ========= 7) Lưu model h-activation =========
model_h.save("model_hactiv.keras")
print("📁 Saved h-activation model → model_hactiv.keras")