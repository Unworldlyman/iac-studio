"""Fusion modules that plug cells into a :class:`~iacstudio.models.base.SkipUNet`."""

from __future__ import annotations

import torch
from torch import nn

from iacstudio.search_space.arch_params import ArchitectureParameters
from iacstudio.search_space.cells import AdapterOnlyCell, DiscreteCell, SearchCell


def match_spatial(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Center pad / crop ``x`` to the spatial shape of ``ref``."""
    if x.shape[2:] == ref.shape[2:]:
        return x
    pads = []
    for size, target in zip(reversed(x.shape[2:]), reversed(ref.shape[2:])):
        diff = max(target - size, 0)
        pads += [diff // 2, diff - diff // 2]
    if any(pads):
        x = nn.functional.pad(x, pads)
    slices = [slice(None), slice(None)]
    for size, target in zip(x.shape[2:], ref.shape[2:]):
        start = max(size - target, 0) // 2
        slices.append(slice(start, start + target))
    return x[tuple(slices)]


class _GatedResidual(nn.Module):
    """``cell.fusion``. replace (IAC papers): the cell output replaces the concatenation of decoder and skip
    features. residual: ``cat(dec, skip) + g * cell(dec, skip)`` with a per-channel gate ``g`` initialised to zero
    (ReZero / LayerScale), so the network starts exactly as the reference U-Net and the cell learns a correction of
    the skip path that the frozen decoder was trained on."""

    def _init_gate(self, cell, residual: bool) -> None:
        self.residual = bool(residual)
        if self.residual:
            self.gate = nn.Parameter(torch.zeros([1, cell.out_channels] + [1] * cell.ndim))

    def _combine(self, dec: torch.Tensor, skip: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if not self.residual:
            return y
        return torch.cat([dec, skip], dim=1) + self.gate.to(y.dtype) * y


class CellFusion(_GatedResidual):
    """Fixed cell (discrete genotype or adapter-only)."""

    def __init__(self, cell: DiscreteCell | AdapterOnlyCell, residual: bool = False):
        super().__init__()
        self.cell = cell
        self._init_gate(cell, residual)

    match_losses: list | None = None  # set by engine.train.match_cells: reconstruction loss of cat(dec, skip)
    probe: dict | None = None  # set by engine.train.identity_init_cells: per-channel input statistics, cell bypassed

    def forward(self, dec: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if self.probe is not None:  # calibration pass: behave as the reference concatenation
            for key, t in (("dec", dec), ("skip", skip)):
                t = t.detach().float().transpose(0, 1).flatten(1)
                p = self.probe.setdefault(key, {"min": None, "sum": 0.0, "sq": 0.0, "n": 0})
                mn = t.min(dim=1).values
                p["min"] = mn if p["min"] is None else torch.minimum(p["min"], mn)
                p["sum"] = p["sum"] + t.sum(dim=1)
                p["sq"] = p["sq"] + t.pow(2).sum(dim=1)
                p["n"] += t.shape[1]
            return torch.cat([dec, skip], dim=1)
        y = self.cell(dec, skip)
        if self.match_losses is not None:
            target = torch.cat([dec, skip], dim=1).detach().float()
            self.match_losses.append((y.float() - target).pow(2).mean() / target.var().clamp_min(1e-8))
        return self._combine(dec, skip, y)


class SearchFusion(_GatedResidual):
    """Search cell driven by a (possibly shared) group of architecture parameters.

    The architecture parameters are *not* registered as a sub-module here (they are owned by the
    supernet), so that a group shared by several skip connections is stored only once.
    """

    def __init__(self, cell: SearchCell, arch: ArchitectureParameters, group: str, residual: bool = False):
        super().__init__()
        self.cell = cell
        self.group = group
        object.__setattr__(self, "_arch", arch)
        self._init_gate(cell, residual)

    @property
    def arch(self) -> ArchitectureParameters:
        return self._arch

    def forward(self, dec: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        alphas, betas = self._arch()
        y = self.cell(dec, skip, alphas, betas, self._arch.op_active, self._arch.edge_active)
        return self._combine(dec, skip, y)


# ------------------------------------------------------------------------------------------- skip-connection baselines
def _layers(ndim: int):
    return ({2: nn.Conv2d, 3: nn.Conv3d}[ndim], {2: nn.BatchNorm2d, 3: nn.BatchNorm3d}[ndim])


class AttentionGateFusion(nn.Module):
    """Additive attention gate of Attention U-Net (Oktay et al., 2018): the skip features are multiplied by a spatial
    gate computed from the decoder (gating) and skip features, then concatenated with the decoder features as in the
    original U-Net, so the frozen decoder receives the same number of channels."""

    def __init__(self, ndim: int, decoder_channels: int, skip_channels: int, inter_channels: int):
        super().__init__()
        conv, norm = _layers(ndim)
        self.w_g = nn.Sequential(conv(decoder_channels, inter_channels, 1, bias=False), norm(inter_channels))
        self.w_x = nn.Sequential(conv(skip_channels, inter_channels, 1, bias=False), norm(inter_channels))
        self.psi = nn.Sequential(conv(inter_channels, 1, 1, bias=True), norm(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, dec: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        gate = self.psi(self.relu(self.w_g(dec) + self.w_x(skip)))
        return torch.cat([dec, skip * gate], dim=1)


class ResidualAttentionFusion(nn.Module):
    """Channel attention on the skip path, after the residual attention skip module compared in the IAC papers: global
    context of the decoder and skip features gives softmax channel weights for a 1x1-refined skip tensor, which is
    added to the skip features (residual) and concatenated with the decoder features."""

    def __init__(self, ndim: int, decoder_channels: int, skip_channels: int, inter_channels: int):
        super().__init__()
        conv, norm = _layers(ndim)
        pool = {2: nn.AdaptiveAvgPool2d, 3: nn.AdaptiveAvgPool3d}[ndim]
        self.ctx_dec = nn.Sequential(pool(1), conv(decoder_channels, inter_channels, 1), nn.ReLU(inplace=True))
        self.ctx_skip = nn.Sequential(pool(1), conv(skip_channels, inter_channels, 1), nn.ReLU(inplace=True))
        self.weight = conv(inter_channels, skip_channels, 1)
        self.refine = nn.Sequential(conv(skip_channels, skip_channels, 1, bias=False), norm(skip_channels),
                                    nn.ReLU(inplace=True))

    def forward(self, dec: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.weight(self.ctx_dec(dec) + self.ctx_skip(skip)), dim=1)
        return torch.cat([dec, skip + self.refine(skip) * w], dim=1)


class NestedFusion(nn.Module):
    """UNet++-style nested node (Zhou et al., 2018): the skip features are combined with the upsampled next deeper
    encoder features by two 3x3 convolutions; the result is added to the skip features (residual, so the frozen
    decoder keeps its input distribution) and concatenated with the decoder features."""

    needs_deeper = True

    def __init__(self, ndim: int, decoder_channels: int, skip_channels: int, inter_channels: int, deeper_channels: int):
        super().__init__()
        conv, norm = _layers(ndim)
        self.ndim = ndim
        self.node = nn.Sequential(
            conv(skip_channels + deeper_channels, inter_channels, 3, padding=1, bias=False), norm(inter_channels),
            nn.ReLU(inplace=True),
            conv(inter_channels, skip_channels, 3, padding=1, bias=False), norm(skip_channels), nn.ReLU(inplace=True))

    def forward(self, dec: torch.Tensor, skip: torch.Tensor, deeper: torch.Tensor) -> torch.Tensor:
        up = nn.functional.interpolate(deeper, size=skip.shape[2:], mode="bilinear" if self.ndim == 2 else "trilinear",
                                       align_corners=False)
        return torch.cat([dec, skip + self.node(torch.cat([skip, up.to(skip.dtype)], dim=1))], dim=1)


class ResPathFusion(nn.Module):
    """Residual path of MultiResUNet (Ibtehaz and Rahman, 2020) on the skip features: ``length`` blocks of a 3x3
    convolution with a 1x1 convolutional shortcut (conv-BN, ReLU after the sum, then BN), longer for the shallower
    skips (MultiResUNet: 4, 3, 2, 1 from the shallowest to the deepest). As for the other modules on a frozen decoder
    the result is added to the skip features (residual) and concatenated with the decoder features."""

    def __init__(self, ndim: int, decoder_channels: int, skip_channels: int, inter_channels: int, length: int = 1):
        super().__init__()
        conv, norm = _layers(ndim)
        c = skip_channels
        self.length = int(length)
        self.conv = nn.ModuleList(nn.Sequential(conv(c, c, 3, padding=1, bias=False), norm(c), nn.ReLU(inplace=True))
                                  for _ in range(self.length))
        self.short = nn.ModuleList(nn.Sequential(conv(c, c, 1, bias=False), norm(c)) for _ in range(self.length))
        self.post = nn.ModuleList(nn.Sequential(nn.ReLU(inplace=True), norm(c)) for _ in range(self.length))

    def forward(self, dec: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        y = skip
        for conv, short, post in zip(self.conv, self.short, self.post):
            y = post(conv(y) + short(y))
        return torch.cat([dec, skip + y], dim=1)


class DropSkipFusion(nn.Module):
    """Ablation: the decoder receives zeros instead of the skip features (the skip connection is removed while the
    frozen decoder keeps its input width). No parameters; with a frozen backbone the variant is only evaluated."""

    def __init__(self, ndim: int, decoder_channels: int, skip_channels: int, inter_channels: int):
        super().__init__()

    def forward(self, dec: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return torch.cat([dec, torch.zeros_like(skip)], dim=1)


SKIP_MODULES = {"attention_gate": AttentionGateFusion, "residual_attention": ResidualAttentionFusion,
                "nested": NestedFusion, "respath": ResPathFusion, "drop": DropSkipFusion}


def respath_length(skip_index: int) -> int:
    """MultiResUNet lengths 1, 2, 3, 4 from the deepest skip (index 0) upwards, 4 for the remaining shallower skips."""
    return min(skip_index + 1, 4)
