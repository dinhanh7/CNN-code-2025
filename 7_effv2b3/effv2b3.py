import tensorflow as tf
import numpy as np

# instantiate model (no top so we can inspect conv features easily)
model = tf.keras.applications.EfficientNetV2B3(weights='imagenet', include_top=False, input_shape=(224,224,3))

# helper to print candidate conv layers with types, shapes, strides
for i, layer in enumerate(model.layers):
    cls = layer.__class__.__name__
    # some conv-like layers have attributes kernel_size, strides, filters, groups
    k = getattr(layer, 'kernel_size', None)
    s = getattr(layer, 'strides', None)
    f = getattr(layer, 'filters', None)
    groups = getattr(layer, 'groups', None)
    print(f"{i:03d} | {layer.name:40s} | {cls:20s} | kernel={k} strides={s} filters={f} groups={groups}")

# heuristic: find first pointwise conv (kernel 1) that increases channels (expand)
pwc_layer = None
dwc_layer = None

for layer in model.layers:
    k = getattr(layer, 'kernel_size', None)
    groups = getattr(layer, 'groups', None)
    f = getattr(layer, 'filters', None)
    # pointwise conv: kernel (1,1) or (1,)
    if k is not None and (k == (1,1) or k == 1):
        # choose first pw that increases channels significantly (expand)
        if pwc_layer is None:
            pwc_layer = layer
    # depthwise conv: groups == in_channels OR class name contains 'Depthwise'
    cls = layer.__class__.__name__.lower()
    if ('depthwise' in cls) or (groups is not None and groups not in (1, None) and getattr(layer, 'filters', None) is None):
        if dwc_layer is None:
            dwc_layer = layer

print("\nFound candidates:")
print("PWC:", pwc_layer.name if pwc_layer else None, getattr(pwc_layer, 'kernel_size', None), getattr(pwc_layer, 'filters', None))
print("DWC:", dwc_layer.name if dwc_layer else None, getattr(dwc_layer, 'kernel_size', None), getattr(dwc_layer, 'strides', None))

# To compute MACs we need H,W and channel counts. We can run a dummy input to get shapes:
from tensorflow.keras import Model
# make a small model that outputs the layers of interest if found
outputs = []
if pwc_layer is not None:
    outputs.append(pwc_layer.output)
if dwc_layer is not None:
    outputs.append(dwc_layer.output)

probe_model = Model(inputs=model.input, outputs=outputs)
dummy = np.zeros((1,224,224,3), dtype=np.float32)
outs = probe_model.predict(dummy)

# outs is list: [pwc_out, dwc_out] or similar. We need shapes BEFORE conv:
# We can inspect inbound node shapes via layer.input_shape if available
def input_shape_of(layer):
    s = getattr(layer, 'input_shape', None)
    if s is None:
        # try inbound nodes
        try:
            return layer._inbound_nodes[0].input_shapes
        except Exception:
            return None
    return s

pwc_in_shape = input_shape_of(pwc_layer)
dwc_in_shape = input_shape_of(dwc_layer)
print("pwc input shape:", pwc_in_shape)
print("dwc input shape:", dwc_in_shape)

# If you get H,W,Cin and Cout, compute MACs:
def macs_pointwise(H,W,Cin,Cout):
    return H * W * Cin * Cout

def macs_depthwise(H,W,C,k):
    return H * W * C * (k*k)

# Example (if you find e.g. pwc: input (None,28,28,64) -> filters 256)
# then:
# H,W = 28,28
# Cin = 64
# Cout = 256
# print("pwc MACs:", macs_pointwise(H,W,Cin,Cout))
# For dwc:
# print("dwc MACs:", macs_depthwise(H,W,Cout,3))

