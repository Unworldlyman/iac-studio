"""PyTorch port of the plain nnU-Net-style 2D/3D networks used in the IAC / IAC-LTH studies.

Architecture (identical for 2D and 3D apart from the convolution type):

* encoder stage ``i``: ``n_conv`` x [conv k x k (bias) -> InstanceNorm (affine, eps=1e-5) -> LeakyReLU(0.01)],
  the first convolution of the stage carries the stage stride;
* decoder stage: transposed convolution (k=2, s=2) -> [center crop/pad to the skip] -> fusion
  (concatenation by default, an IAC when implanted) -> ``n_conv`` conv blocks;
* deep supervision: 1x1 heads on the last ``num_ds_heads`` decoder stages.

Presets reproduce the TensorFlow reference: ``tf2d`` = features (32, 64, 128, 256, 512, 512) with input
128x128; ``tf3d`` = features (32, 64, 128, 256, 320, 320)[:n] where ``n = max(5, min(6, bit_length(min(patch))))``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn

from iacstudio.models.base import SkipPoint, SkipUNet, fuse
from iacstudio.models.fusion import match_spatial


def _tuple(v, ndim: int) -> tuple[int, ...]:
    return tuple(v) if isinstance(v, (list, tuple)) else (int(v),) * ndim


class ConvNormAct(nn.Module):
    def __init__(self, ndim: int, cin: int, cout: int, kernel, stride):
        super().__init__()
        conv = {2: nn.Conv2d, 3: nn.Conv3d}[ndim]
        norm = {2: nn.InstanceNorm2d, 3: nn.InstanceNorm3d}[ndim]
        kernel = _tuple(kernel, ndim)
        self.conv = conv(cin, cout, kernel, stride=_tuple(stride, ndim), padding=tuple(k // 2 for k in kernel), bias=True)
        self.norm = norm(cout, eps=1e-5, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class StackedConvs(nn.Sequential):
    def __init__(self, ndim: int, cin: int, cout: int, kernel, stride, n_convs: int):
        layers = [ConvNormAct(ndim, cin, cout, kernel, stride)]
        layers += [ConvNormAct(ndim, cout, cout, kernel, 1) for _ in range(n_convs - 1)]
        super().__init__(*layers)


class PlainNnUNet(SkipUNet):
    def __init__(
        self,
        ndim: int,
        in_channels: int,
        num_classes: int,
        features: Sequence[int],
        strides: Sequence,
        kernel_sizes: Sequence | int = 3,
        n_conv_per_stage: Sequence[int] | int = 2,
        n_conv_per_stage_decoder: Sequence[int] | int = 2,
        num_ds_heads: int = 4,
        deep_supervision_mode: str | None = None,
    ):
        super().__init__(in_channels, num_classes)
        self.ndim = ndim
        n = len(features)
        self.features = list(features)
        self.strides = [_tuple(s, ndim) for s in strides]
        kernels = kernel_sizes if isinstance(kernel_sizes, (list, tuple)) else [kernel_sizes] * n
        enc_convs = n_conv_per_stage if isinstance(n_conv_per_stage, (list, tuple)) else [n_conv_per_stage] * n
        dec_convs = (
            n_conv_per_stage_decoder if isinstance(n_conv_per_stage_decoder, (list, tuple)) else [n_conv_per_stage_decoder] * (n - 1)
        )
        self.deep_supervision_mode = deep_supervision_mode or ("upsample" if ndim == 2 else "downsample")
        convt = {2: nn.ConvTranspose2d, 3: nn.ConvTranspose3d}[ndim]

        self.encoder = nn.ModuleList()
        cin = in_channels
        for i in range(n):
            self.encoder.append(StackedConvs(ndim, cin, features[i], kernels[i], self.strides[i], enc_convs[i]))
            cin = features[i]

        self.upsamples = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for s in range(n - 1):
            f_in, f_out = features[n - 1 - s], features[n - 2 - s]
            up_stride = self.strides[n - 1 - s]
            self.upsamples.append(convt(f_in, f_out, kernel_size=up_stride, stride=up_stride))
            self.decoder.append(StackedConvs(ndim, 2 * f_out, f_out, 3, 1, dec_convs[s]))
        self.num_ds_heads = max(1, min(num_ds_heads, n - 1))
        conv = {2: nn.Conv2d, 3: nn.Conv3d}[ndim]
        # heads for the last `num_ds_heads` decoder stages, stored deepest first
        self.heads = nn.ModuleList(
            conv(features[n - 2 - s], num_classes, 1) for s in range(n - 1 - self.num_ds_heads, n - 1)
        )
        self._init_fusions()

    # ------------------------------------------------------------------ interface
    def _stage_downsampling(self, stage: int) -> tuple[int, ...]:
        out = [1] * self.ndim
        for s in self.strides[: stage + 1]:
            out = [a * b for a, b in zip(out, s)]
        return tuple(out)

    def skip_points(self) -> list[SkipPoint]:
        n = len(self.features)
        pts = []
        for s in range(n - 1):
            enc_stage = n - 2 - s
            f = self.features[enc_stage]
            pts.append(SkipPoint(s, f"decoder_{s}/encoder_{enc_stage}", f, f, 2 * f, self._stage_downsampling(enc_stage),
                                 self.features[enc_stage + 1]))
        return pts

    @property
    def input_divisor(self) -> tuple[int, ...]:
        return self._stage_downsampling(len(self.features) - 1)

    def deep_supervision_scales(self) -> list[tuple[int, ...]]:
        n = len(self.features)
        stages = list(range(n - 1 - self.num_ds_heads, n - 1))[::-1]  # highest resolution first
        return [self._stage_downsampling(n - 2 - s) for s in stages]

    def describe(self) -> dict:
        return {"type": "nnunet_port", "ndim": self.ndim, "features": self.features,
                "strides": [list(s) for s in self.strides], "deep_supervision_mode": self.deep_supervision_mode}

    supports_encoder_cache = True

    def encode(self, x: torch.Tensor) -> list[torch.Tensor]:
        skips = []
        for stage in self.encoder:
            x = stage(x)
            skips.append(x)
        return skips

    def decode(self, skips: list[torch.Tensor]) -> list[torch.Tensor]:
        n = len(self.features)
        outputs = []
        x = skips[-1]
        first_head = n - 1 - self.num_ds_heads
        for s in range(n - 1):
            skip = skips[n - 2 - s]
            up = match_spatial(self.upsamples[s](x), skip)
            x = self.decoder[s](fuse(self.fusions[s], up, skip, skips[n - 1 - s]))
            if s >= first_head:
                outputs.append(self.heads[s - first_head](x))
        return outputs[::-1]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        return self.decode(self.encode(x))


def tf2d_preset(in_channels: int, num_classes: int) -> PlainNnUNet:
    return PlainNnUNet(2, in_channels, num_classes, features=(32, 64, 128, 256, 512, 512), strides=(1, 2, 2, 2, 2, 2),
                       num_ds_heads=4, deep_supervision_mode="upsample")


def tf3d_preset(in_channels: int, num_classes: int, patch_size: Sequence[int]) -> PlainNnUNet:
    n = max(5, min(6, int(min(patch_size)).bit_length()))
    return PlainNnUNet(3, in_channels, num_classes, features=(32, 64, 128, 256, 320, 320)[:n],
                       strides=[1] + [2] * (n - 1), num_ds_heads=4, deep_supervision_mode="downsample")


def auto_stages(patch_size: Sequence[int], min_feature_size: int = 4, max_stages: int = 6) -> int:
    return max(2, min(max_stages, 1 + int(math.log2(max(1, min(patch_size) // min_feature_size)))))
