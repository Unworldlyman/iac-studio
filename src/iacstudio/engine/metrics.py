"""Patient-level segmentation metrics (Dice, HD95)."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = pred.astype(bool), gt.astype(bool)
    denom = p.sum() + g.sum()
    if denom == 0:
        return math.nan  # class absent in both: excluded from averages
    return float(2.0 * np.logical_and(p, g).sum() / denom)


def _surface(mask: np.ndarray) -> np.ndarray:
    struct = generate_binary_structure(mask.ndim, 1)
    return mask & ~binary_erosion(mask, struct, border_value=0)


def hd95(pred: np.ndarray, gt: np.ndarray, spacing, empty_penalty: float | None = None) -> float:
    """95th-percentile symmetric surface distance (mm). Both masks empty: NaN. Exactly one empty: ``empty_penalty``
    (worst case) or NaN when it is ``None``."""
    p, g = pred.astype(bool), gt.astype(bool)
    if not p.any() and not g.any():
        return math.nan
    if not p.any() or not g.any():
        return math.nan if empty_penalty is None else float(empty_penalty)
    sp, sg = _surface(p), _surface(g)
    dt_g = distance_transform_edt(~sg, sampling=spacing)
    dt_p = distance_transform_edt(~sp, sampling=spacing)
    d = np.concatenate([dt_g[sp], dt_p[sg]])
    return float(np.percentile(d, 95))


def volume_diagonal_mm(shape, spacing) -> float:
    return float(np.sqrt(sum((n * s) ** 2 for n, s in zip(shape, spacing))))


def case_metrics(pred: np.ndarray, gt: np.ndarray, num_classes: int, spacing, compute_hd95: bool = True,
                 hd95_empty: str = "penalty", classes: str = "present_or_predicted") -> dict:
    """Per-class Dice and HD95 of one case. ``classes="present_or_predicted"`` (nnU-Net convention): a class absent in
    both masks is NaN and excluded; a class predicted but absent in the ground truth scores Dice 0.
    ``classes="gt_present"``: only the classes present in the ground truth of the case are scored (the others are NaN
    and excluded from the case means), as in the evaluation of the TensorFlow IAC code."""
    penalty = volume_diagonal_mm(gt.shape, spacing) if hd95_empty == "penalty" else None
    per_class = {}
    empty = 0
    for c in range(1, num_classes):
        pc, gc = pred == c, gt == c
        if classes == "gt_present" and not gc.any():
            per_class[c] = {"dice": math.nan, **({"hd95": math.nan} if compute_hd95 else {})}
            continue
        entry = {"dice": dice(pc, gc)}
        if compute_hd95:
            entry["hd95"] = hd95(pc, gc, spacing, penalty)
            empty += int(pc.any() != gc.any())
        per_class[c] = entry
    dices = [v["dice"] for v in per_class.values() if not math.isnan(v["dice"])]
    out = {"dice": float(np.mean(dices)) if dices else math.nan, "per_class": per_class}
    if compute_hd95:
        hds = [v["hd95"] for v in per_class.values() if not math.isnan(v["hd95"])]
        out["hd95"] = float(np.mean(hds)) if hds else math.nan
        out["hd95_one_empty"] = empty
    return out


def bootstrap_ci(values, n: int = 10000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    vals = np.asarray([v for v in values if v is not None and not math.isnan(v)])
    if len(vals) == 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(vals, size=(n, len(vals)), replace=True).mean(axis=1)
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))
