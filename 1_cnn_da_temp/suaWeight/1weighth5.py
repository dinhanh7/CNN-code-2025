import os
import tensorflow as tf
import numpy as np
from cell2 import build_efficientnetv2_b0_full_bnless  # import kiến trúc

# Load lại kiến trúc BN-less
model = build_efficientnetv2_b0_full_bnless()

# Load trọng số hiện tại
model.load_weights("fused_bnless.weights.h5")
print("✅ Loaded fused_bnless.weights.h5")
os.makedirs("weights_dump", exist_ok=True)

for layer in model.layers:
    weights = layer.get_weights()
    if weights:
        for i, w in enumerate(weights):
            np.save(f"weights_dump/{layer.name}_w{i}.npy", w)
            print(f"✅ {layer.name}_w{i}.npy saved, shape={w.shape}")