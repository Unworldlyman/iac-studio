import math

import torch
from torch import nn

from iacstudio.search_space.weight_init import init_weights, keras_fans


def test_keras_fans_regular_depthwise_pointwise():
    assert keras_fans(nn.Conv2d(8, 16, 3)) == (8 * 9, 16 * 9)
    # Keras DepthwiseConv2D kernel (3, 3, C, 1): fan_in counts the input channels, PyTorch's does not
    assert keras_fans(nn.Conv2d(8, 8, 3, groups=8)) == (8 * 9, 9)
    assert keras_fans(nn.Conv2d(8, 4, 1)) == (8, 4)
    assert keras_fans(nn.ConvTranspose2d(8, 4, 2)) == (4 * 4, 8 * 4)


def test_glorot_and_he_ranges_and_zero_bias():
    torch.manual_seed(0)
    conv = nn.Conv2d(64, 64, 3)
    init_weights(conv, "glorot_uniform")
    bound = math.sqrt(6 / (2 * 64 * 9))
    assert conv.weight.abs().max() <= bound + 1e-7 and conv.weight.abs().max() > 0.95 * bound
    assert torch.count_nonzero(conv.bias) == 0
    init_weights(conv, "he_normal")
    std = math.sqrt(2 / (64 * 9)) / 0.87962566103423978
    assert conv.weight.abs().max() <= 2 * std + 1e-7
    assert abs(float(conv.weight.std()) - math.sqrt(2 / (64 * 9))) < 0.05 * math.sqrt(2 / (64 * 9))


def test_pytorch_scheme_keeps_weights():
    conv = nn.Conv2d(4, 4, 3)
    before = conv.weight.clone()
    init_weights(conv, "pytorch")
    assert torch.equal(before, conv.weight)
