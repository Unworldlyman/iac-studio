"""2D U-Nets with pretrained (e.g. ImageNet) encoders from ``segmentation_models_pytorch`` (>= 0.5).

This reproduces the backbone-grid setting of the 2D IAC study (VGG16, ResNet, EfficientNet encoders)
with publicly available encoder weights.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from iacstudio.models.base import SkipPoint, SkipUNet, fuse


class SmpSkipUNet(SkipUNet):
    ndim = 2
    deep_supervision_mode = "downsample"

    def __init__(self, encoder_name: str = "resnet34", encoder_weights: str | None = "imagenet", in_channels: int = 3,
                 num_classes: int = 2, encoder_depth: int = 5, decoder_channels=(256, 128, 64, 32, 16)):
        super().__init__(in_channels, num_classes)
        try:
            import segmentation_models_pytorch as smp
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Install the 'smp' extra: pip install iacstudio[smp]") from exc
        self.encoder_name = encoder_name
        self.encoder_weights = encoder_weights
        self.model = smp.Unet(
            encoder_name=encoder_name, encoder_weights=encoder_weights, in_channels=in_channels, classes=num_classes,
            encoder_depth=encoder_depth, decoder_channels=tuple(decoder_channels),
        )
        enc_ch = list(self.model.encoder.out_channels)
        self.encoder_depth = encoder_depth
        rev = enc_ch[1:][::-1]
        head = rev[0]
        in_chs = [head] + list(decoder_channels[:-1])
        skip_chs = list(rev[1:]) + [0]
        self._blocks = []
        for i, (cin, cskip) in enumerate(zip(in_chs, skip_chs)):
            if cskip > 0:
                down = 2 ** (encoder_depth - 1 - i)
                self._blocks.append(SkipPoint(len(self._blocks), f"decoder_block_{i}", cin, cskip, cin + cskip, (down, down),
                                              rev[i]))
        self._init_fusions()

    def skip_points(self) -> list[SkipPoint]:
        return list(self._blocks)

    @property
    def input_divisor(self) -> tuple[int, ...]:
        d = 2**self.encoder_depth
        return (d, d)

    def describe(self) -> dict:
        return {"type": "smp_unet", "ndim": 2, "encoder": self.encoder_name, "encoder_weights": self.encoder_weights}

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features = self.model.encoder(x)
        decoder = self.model.decoder
        shapes = [f.shape[2:] for f in features][::-1]
        feats = features[1:][::-1]
        head, skips = feats[0], feats[1:]
        y = decoder.center(head)
        for i, block in enumerate(decoder.blocks):
            h, w = shapes[i + 1]
            y = F.interpolate(y, size=(h, w), mode=block.interpolation_mode)
            if i < len(skips):
                y = fuse(self.fusions[i], y, skips[i], feats[i])
                y = block.attention1(y)
            y = block.conv1(y)
            y = block.conv2(y)
            y = block.attention2(y)
        return [self.model.segmentation_head(y)]
