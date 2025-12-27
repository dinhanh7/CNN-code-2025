import math, re, numpy as np, tensorflow as tf, tensorflow_datasets as tfds
from tensorflow.keras import layers, models

# ========= 1) Kiến trúc BN-less (rút gọn, chỉ giữ phần đầu & top) =========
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

    # stem
    x = layers.Conv2D(32, 3, strides=2, padding='same', use_bias=True, name='stem_conv')(x)
    x = layers.Activation('swish', name='stem_activation')(x)

    # block1a
    x = layers.Conv2D(16, 3, padding='same', use_bias=True, name='block1a_project_conv')(x)
    x = layers.Activation('swish', name='block1a_project_activation')(x)

    # (Đã xóa toàn bộ block2a → block6h)
    # Nối trực tiếp phần top
    x = layers.Conv2D(1280, 1, padding='same', use_bias=True, name='top_conv')(x)
    x = layers.Activation('swish', name='top_activation')(x)
    x = layers.GlobalAveragePooling2D(name='avg_pool')(x)
    x = layers.Dropout(0.2, name='top_dropout')(x)
    outputs = layers.Dense(1000, activation='softmax', name='predictions')(x)

    return models.Model(inputs, outputs, name='efficientnetv2_b0_bnless_reduced')

# kiểm tra
target_model = build_efficientnetv2_b0_full_bnless()
print("✅ Model rút gọn còn:", len(target_model.layers), "layers")
target_model.summary()
