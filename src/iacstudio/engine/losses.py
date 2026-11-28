"""Compound soft-Dice + cross-entropy loss with deep supervision (as in the reference implementation)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F


def soft_dice(probs: torch.Tensor, onehot: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Per-sample soft Dice over foreground classes present in the sample, averaged over non-empty samples."""
    probs, onehot = probs[:, 1:], onehot[:, 1:]
    dims = tuple(range(2, probs.ndim))
    tp = (probs * onehot).sum(dims)
    fp = probs.sum(dims) - tp
    fn = onehot.sum(dims) - tp
    denom = 2 * tp + fp + fn
    dice = (2 * tp + eps) / (denom + eps)
    present = (denom > 0).float()
    nonempty = (present.sum(1) > 0).float()
    per_sample = (dice * present).sum(1) / present.sum(1).clamp_min(1)
    return (per_sample * nonempty).sum() / nonempty.sum().clamp_min(1)


def dice_ce(probs: torch.Tensor, target: torch.Tensor, num_classes: int, dice_weight: float) -> torch.Tensor:
    onehot = F.one_hot(target.long(), num_classes).movedim(-1, 1).to(probs.dtype)
    ce = -(onehot * torch.log(probs.clamp_min(1e-7))).sum(1).mean()
    return dice_weight * (1 - soft_dice(probs, onehot)) + (1 - dice_weight) * ce


def downsample_labels(target: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    if tuple(target.shape[1:]) == tuple(size):
        return target
    return F.interpolate(target[:, None].float(), size=tuple(size), mode="nearest")[:, 0].long()


def deep_supervision_weights(n: int, ignore_lowest: bool = False) -> list[float]:
    w = [1.0 / 2**i for i in range(n)]
    if ignore_lowest and n > 1:
        w[-1] = 0.0
    s = sum(w)
    return [x / s for x in w]


class DeepSupervisionLoss(torch.nn.Module):
    def __init__(self, num_classes: int, dice_weight: float = 0.5, mode: str = "downsample", deep_supervision: bool = True,
                 ignore_lowest: bool = False):
        super().__init__()
        self.num_classes = num_classes
        self.dice_weight = dice_weight
        self.mode = mode
        self.deep_supervision = deep_supervision
        self.ignore_lowest = ignore_lowest

    def forward(self, outputs: list[torch.Tensor], target: torch.Tensor) -> torch.Tensor:
        outs = outputs if self.deep_supervision else outputs[:1]
        weights = deep_supervision_weights(len(outs), self.ignore_lowest)
        total = 0.0
        for w, logits in zip(weights, outs):
            if w == 0:
                continue
            probs = torch.softmax(logits.float(), dim=1)
            if probs.shape[2:] == target.shape[1:]:
                t = target
            elif self.mode == "upsample":
                # reference 2D setting: soft-maxed auxiliary outputs are bilinearly upsampled
                mode = "bilinear" if probs.ndim == 4 else "trilinear"
                probs = F.interpolate(probs, size=target.shape[1:], mode=mode, align_corners=False)
                t = target
            else:
                t = downsample_labels(target, probs.shape[2:])
            total = total + w * dice_ce(probs, t, self.num_classes, self.dice_weight)
        return total
