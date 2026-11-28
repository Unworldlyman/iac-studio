"""Candidate operations used on IAC edges.

The definitions follow the TensorFlow reference implementation used in the IAC / IAC-LTH studies:

* 2D (``OpStyle.TF2D``): ``sep_conv_kxk`` and ``dil_conv_kxk`` are a single depthwise-separable
  convolution followed by ReLU (Keras ``SeparableConv2D(activation='relu')``); pooling has no
  normalisation.
* 3D (``OpStyle.TF3D``): ``sep_conv_kxk`` / ``dil_conv_kxk`` are a *full* 3D convolution followed by
  BatchNorm and ReLU (the 3D reference code used full convolutions under the same names); pooling is
  followed by BatchNorm.
* DARTS order (``OpStyle.DARTS``, common NAS practice: ReLU -> conv -> BN, Liu et al. 2019): ``sep_conv_kxk`` /
  ``dil_conv_kxk`` are ReLU, one depthwise-separable convolution and BatchNorm (same weights as TF2D plus BN);
  pooling is followed by BatchNorm.

All operations preserve the number of channels and the spatial size (stride 1, "same" padding).
"""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum

import torch
from torch import nn

DEFAULT_PRIMITIVES: tuple[str, ...] = (
    "skip_connect",
    "max_pool_3x3",
    "avg_pool_3x3",
    "dil_conv_3x3",
    "dil_conv_5x5",
    "sep_conv_3x3",
    "sep_conv_5x5",
)

# Keras BatchNormalization defaults (momentum=0.99 -> PyTorch momentum=0.01, epsilon=1e-3).
_BN_MOMENTUM = 0.01
_BN_EPS = 1e-3


class OpStyle(str, Enum):
    """Operation family definitions."""

    TF2D = "tf2d"  # separable convolutions, pooling without BN (2D reference code)
    TF3D = "tf3d"  # full convolutions + BN + ReLU, pooling + BN (3D reference code)
    DARTS = "darts"  # ReLU -> separable conv -> BN, pooling + BN (DARTS order)

    @classmethod
    def default_for(cls, ndim: int) -> OpStyle:
        return cls.TF2D if ndim == 2 else cls.TF3D


def conv_nd(ndim: int) -> type[nn.Module]:
    return {2: nn.Conv2d, 3: nn.Conv3d}[ndim]


def batch_norm_nd(ndim: int, channels: int) -> nn.Module:
    cls = {2: nn.BatchNorm2d, 3: nn.BatchNorm3d}[ndim]
    return cls(channels, momentum=_BN_MOMENTUM, eps=_BN_EPS)


class Identity(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class SameAvgPool(nn.Module):
    """3x3(x3) average pooling with Keras "same" semantics (padded values excluded from the mean).

    Implemented with explicit zero padding so that it also works on feature maps smaller than the kernel
    (deepest skip connections of 3D networks), where ``nn.AvgPool3d(padding=1)`` raises an error.
    """

    def __init__(self, ndim: int):
        super().__init__()
        self.ndim = ndim
        self.pool = {2: nn.functional.avg_pool2d, 3: nn.functional.avg_pool3d}[ndim]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad = [1, 1] * self.ndim
        s = self.pool(nn.functional.pad(x, pad), kernel_size=3, stride=1)
        ones = torch.ones((1, 1, *x.shape[2:]), dtype=x.dtype, device=x.device)
        count = self.pool(nn.functional.pad(ones, pad), kernel_size=3, stride=1)
        return s / count


class Pool(nn.Module):
    def __init__(self, mode: str, ndim: int, channels: int, with_bn: bool):
        super().__init__()
        if mode == "max":
            self.pool = {2: nn.MaxPool2d, 3: nn.MaxPool3d}[ndim](kernel_size=3, stride=1, padding=1)
        else:
            self.pool = SameAvgPool(ndim)
        self.norm = batch_norm_nd(ndim, channels) if with_bn else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.pool(x))


class SeparableConvReLU(nn.Module):
    """Depthwise k x k (optionally dilated) convolution, pointwise convolution, ReLU."""

    def __init__(self, ndim: int, channels: int, kernel_size: int, dilation: int = 1):
        super().__init__()
        conv = conv_nd(ndim)
        padding = dilation * (kernel_size - 1) // 2
        self.depthwise = conv(
            channels, channels, kernel_size, padding=padding, dilation=dilation, groups=channels, bias=False
        )
        self.pointwise = conv(channels, channels, 1, bias=False)
        self.act = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.pointwise(self.depthwise(x)))


class ReLUSeparableConvBN(nn.Module):
    """ReLU, depthwise k x k (optionally dilated) convolution, pointwise convolution, BatchNorm (DARTS order)."""

    def __init__(self, ndim: int, channels: int, kernel_size: int, dilation: int = 1):
        super().__init__()
        conv = conv_nd(ndim)
        padding = dilation * (kernel_size - 1) // 2
        self.act = nn.ReLU(inplace=False)
        self.depthwise = conv(
            channels, channels, kernel_size, padding=padding, dilation=dilation, groups=channels, bias=False
        )
        self.pointwise = conv(channels, channels, 1, bias=False)
        self.norm = batch_norm_nd(ndim, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.pointwise(self.depthwise(self.act(x))))


class ConvBNReLU(nn.Module):
    """Full k x k convolution (optionally dilated), BatchNorm, ReLU."""

    def __init__(self, ndim: int, channels: int, kernel_size: int, dilation: int = 1):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.conv = conv_nd(ndim)(channels, channels, kernel_size, padding=padding, dilation=dilation, bias=False)
        self.norm = batch_norm_nd(ndim, channels)
        self.act = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


def _conv_factory(kernel: int, dilation: int) -> Callable[[int, int, OpStyle], nn.Module]:
    def build(ndim: int, channels: int, style: OpStyle) -> nn.Module:
        if style == OpStyle.TF2D:
            return SeparableConvReLU(ndim, channels, kernel, dilation)
        if style == OpStyle.DARTS:
            return ReLUSeparableConvBN(ndim, channels, kernel, dilation)
        return ConvBNReLU(ndim, channels, kernel, dilation)

    return build


def _pool_factory(mode: str) -> Callable[[int, int, OpStyle], nn.Module]:
    def build(ndim: int, channels: int, style: OpStyle) -> nn.Module:
        return Pool(mode, ndim, channels, with_bn=(style != OpStyle.TF2D))

    return build


OPS: dict[str, Callable[[int, int, OpStyle], nn.Module]] = {
    "skip_connect": lambda ndim, channels, style: Identity(),
    "max_pool_3x3": _pool_factory("max"),
    "avg_pool_3x3": _pool_factory("avg"),
    "dil_conv_3x3": _conv_factory(3, 2),
    "dil_conv_5x5": _conv_factory(5, 2),
    "sep_conv_3x3": _conv_factory(3, 1),
    "sep_conv_5x5": _conv_factory(5, 1),
}

AVAILABLE_PRIMITIVES: tuple[str, ...] = tuple(OPS)

# Coarse families used by budget-matched random controls and reporting.
OPERATION_FAMILIES: dict[str, str] = {
    "skip_connect": "skip",
    "max_pool_3x3": "pool",
    "avg_pool_3x3": "pool",
    "dil_conv_3x3": "conv_3x3",
    "sep_conv_3x3": "conv_3x3",
    "dil_conv_5x5": "conv_5x5",
    "sep_conv_5x5": "conv_5x5",
}


def build_op(name: str, ndim: int, channels: int, style: OpStyle | str | None = None) -> nn.Module:
    """Instantiate a candidate operation."""
    if name not in OPS:
        raise KeyError(f"Unknown primitive {name!r}. Available: {', '.join(AVAILABLE_PRIMITIVES)}")
    style = OpStyle(style) if style is not None else OpStyle.default_for(ndim)
    return OPS[name](ndim, channels, style)
