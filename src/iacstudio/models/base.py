"""Common interface for U-shaped networks whose skip-connection fusion can be replaced by IACs."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class SkipPoint:
    """One skip connection of a U-Net decoder.

    ``index`` follows the decoder order (0 = deepest skip connection, i.e. the first decoder stage),
    matching the order of cells in the reference implementation.
    """

    index: int
    name: str
    decoder_channels: int  # channels of the upsampled decoder tensor entering the fusion
    skip_channels: int  # channels of the encoder tensor
    out_channels: int  # channels expected by the decoder block after the fusion (concat width)
    downsampling: tuple[int, ...]  # spatial reduction relative to the network input
    deeper_channels: int = 0  # channels of the next deeper encoder tensor (input of nested skip modules)

    def to_dict(self) -> dict:
        return asdict(self)

    def spatial_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(max(1, -(-s // d)) for s, d in zip(input_shape, self.downsampling))


def fuse(fusion: nn.Module, dec: torch.Tensor, skip: torch.Tensor, deeper: torch.Tensor) -> torch.Tensor:
    """Apply a fusion module; modules with ``needs_deeper`` also get the next deeper encoder tensor."""
    return fusion(dec, skip, deeper) if getattr(fusion, "needs_deeper", False) else fusion(dec, skip)


class ConcatFusion(nn.Module):
    """Original U-Net fusion: channel concatenation (no parameters)."""

    def forward(self, dec: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return torch.cat([dec, skip], dim=1)


class SkipUNet(nn.Module):
    """Base class. Subclasses build a backbone and call ``self.fusions[i](dec, skip)`` at every skip.

    ``forward`` always returns a list of logits, highest resolution first (one element when the network
    has no deep supervision).
    """

    ndim: int = 2
    #: How auxiliary deep-supervision outputs are compared with labels:
    #: ``"downsample"`` (nnU-Net: labels are downsampled) or ``"upsample"`` (TF 2D reference: soft-maxed
    #: auxiliary outputs are bilinearly upsampled to the label resolution).
    deep_supervision_mode: str = "downsample"

    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.fusions = nn.ModuleList()

    # -- to be provided by subclasses -------------------------------------------------------------
    def skip_points(self) -> list[SkipPoint]:
        raise NotImplementedError

    @property
    def input_divisor(self) -> tuple[int, ...]:
        """Spatial sizes must be divisible by these factors."""
        raise NotImplementedError

    def deep_supervision_scales(self) -> list[tuple[int, ...]]:
        """Downsampling factor of every output (highest resolution first)."""
        return [tuple([1] * self.ndim)]

    def describe(self) -> dict:
        return {"type": type(self).__name__, "ndim": self.ndim}

    # -- frozen-encoder reuse (Shapley Monte Carlo) -----------------------------------------------
    #: True when ``encode`` / ``decode`` split the forward pass at the skip connections. Otherwise ``encode`` returns
    #: the input and ``decode`` runs the whole network, so callers can use the pair unconditionally.
    supports_encoder_cache: bool = False

    def encode(self, x: torch.Tensor):
        """Backbone features that do not depend on the fusions (cells); reusable while the backbone is frozen."""
        return x

    def decode(self, features) -> list[torch.Tensor]:
        """Rest of the forward pass from :meth:`encode`'s result; ``decode(encode(x)) == forward(x)``."""
        return self(features)

    # -- helpers ----------------------------------------------------------------------------------
    def _init_fusions(self) -> None:
        self.fusions = nn.ModuleList(ConcatFusion() for _ in self.skip_points())

    def set_fusion(self, index: int, module: nn.Module) -> None:
        self.fusions[index] = module

    def backbone_parameters(self):
        for name, p in self.named_parameters():
            if not name.startswith("fusions."):
                yield p

    def backbone_state_dict(self) -> dict:
        return {k: v for k, v in self.state_dict().items() if not k.startswith("fusions.")}

    def load_backbone_state_dict(self, state: dict, strict: bool = True):
        state = {k: v for k, v in state.items() if not k.startswith("fusions.")}
        missing, unexpected = self.load_state_dict(state, strict=False)
        missing = [k for k in missing if not k.startswith("fusions.")]
        if strict and (missing or unexpected):
            raise RuntimeError(f"Backbone weights mismatch. Missing: {missing[:10]} Unexpected: {unexpected[:10]}")
        return missing, unexpected

    def freeze_backbone(self, freeze_norm_stats: bool = True) -> None:
        for p in self.backbone_parameters():
            p.requires_grad_(False)
        self._freeze_norm_stats = freeze_norm_stats

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and getattr(self, "_freeze_norm_stats", False):
            for name, m in self.named_modules():
                if name.startswith("fusions"):
                    continue
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self
