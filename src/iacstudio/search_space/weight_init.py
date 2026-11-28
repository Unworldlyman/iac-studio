"""Weight initialisation of the cells, shared with the TensorFlow backend.

``glorot_uniform`` is the Keras default used by the reference TF code (kernels Glorot-uniform, biases zero; the TF cell
operations set no initialiser). Fans follow the Keras convention: for depthwise convolutions Keras counts the input
channels in fan-in, PyTorch does not. ``he_normal`` is Kaiming / He initialisation (truncated normal on fan-in, as
``tf.keras.initializers.HeNormal``). ``pytorch`` keeps the PyTorch layer defaults.
"""

from __future__ import annotations

import math

import torch
from torch import nn

WEIGHT_INITS = ("glorot_uniform", "he_normal", "pytorch")
_LAYERS = (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d, nn.Linear)


def keras_fans(layer: nn.Module) -> tuple[int, int]:
    w = layer.weight
    receptive = math.prod(w.shape[2:]) if w.dim() > 2 else 1
    if isinstance(layer, nn.Linear):
        return w.shape[1], w.shape[0]
    if isinstance(layer, (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
        return w.shape[1] * receptive, w.shape[0] * receptive
    groups = layer.groups
    if groups > 1 and groups == layer.in_channels:  # depthwise: Keras kernel (k, k, C_in, multiplier)
        return layer.in_channels * receptive, (layer.out_channels // groups) * receptive
    return w.shape[1] * receptive, w.shape[0] * receptive


@torch.no_grad()
def init_weights(module: nn.Module, scheme: str) -> nn.Module:
    if scheme not in WEIGHT_INITS:
        raise ValueError(f"unknown weight_init {scheme!r} (choose from {WEIGHT_INITS})")
    if scheme == "pytorch":
        return module
    for m in module.modules():
        if not isinstance(m, _LAYERS):
            continue
        fan_in, fan_out = keras_fans(m)
        if scheme == "glorot_uniform":
            bound = math.sqrt(6.0 / (fan_in + fan_out))
            m.weight.uniform_(-bound, bound)
        else:  # he_normal: Keras VarianceScaling(2, fan_in, truncated_normal), cut at 2 std
            std = math.sqrt(2.0 / fan_in) / 0.87962566103423978
            nn.init.trunc_normal_(m.weight, std=std, a=-2 * std, b=2 * std)
        if m.bias is not None:
            m.bias.zero_()
    return module
