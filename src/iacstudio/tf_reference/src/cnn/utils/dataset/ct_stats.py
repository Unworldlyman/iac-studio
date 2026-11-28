from __future__ import annotations
import os, json
from typing import List, Sequence, Dict, Optional
import numpy as np
import nibabel as nib


def _maybe_move_slice_axis(arr: np.ndarray, slice_first: bool, not_specified_slice: bool) -> np.ndarray:
    """Fit 'slice' axis to the last dimension (H, W, S)."""
    if slice_first and arr.ndim == 3:
        return np.moveaxis(arr, 0, -1)
    if not_specified_slice and arr.ndim == 3:
        return np.moveaxis(arr, np.argmin(arr.shape), -1)
    return arr


def _append_sample_from_foreground(samples: List[np.ndarray], vol: np.ndarray, fg_mask: np.ndarray,
                                   sample_per_study: int, rng: np.random.Generator) -> int:
    """Add random sample of foreground values to the 'samples' buffer."""
    v = vol[fg_mask]
    n = v.size
    if n == 0:
        return 0
    if n <= sample_per_study:
        samples.append(v.astype(np.float64, copy=False))
        return n
    idx = rng.choice(n, size=sample_per_study, replace=False)
    samples.append(v[idx].astype(np.float64, copy=False))
    return sample_per_study


def _combine_mean_var(global_stats, batch_mean: float, batch_var: float, batch_n: int):
    """
    Merging global and batch statistics for variance calculation (parallel variance).
    global_stats: (mean, M2, n); batch_var = var z ddof=0.
    """
    g_mean, g_M2, g_n = global_stats
    if batch_n == 0:
        return g_mean, g_M2, g_n
    if g_n == 0:
        return batch_mean, batch_var * batch_n, batch_n
    delta = batch_mean - g_mean
    n_tot = g_n + batch_n
    new_mean = g_mean + (batch_n / n_tot) * delta
    new_M2 = g_M2 + batch_var * batch_n + (delta ** 2) * (g_n * batch_n) / n_tot
    return new_mean, new_M2, n_tot


def scan_and_save_ct_stats(
    train_ids: Sequence[str],
    images_path_pattern: str,
    label_suffix: str,
    image_suffixes: Sequence[str],
    out_json: str,
    *,
    percentile_low: float = 0.5,
    percentile_high: float = 99.5,
    sample_per_study: int = 200_000,
    seed: int = 1234,
    slice_first: bool = False,
    not_specified_slice: bool = False,
    verbose: bool = True,
) -> Dict[str, float]:
    """
    Scan foreground in CT on the training set and save global normalization parameters.
    Parameters
    ----------
    train_ids : list[str]
        Study identifiers (e.g. 'patient001/patient001_frame01').
    images_path_pattern : str
        Path pattern for images, e.g. os.path.join(DATA_PATH, "{0}{1}.nii.gz"),
        {0}=study ID, {1}=modality suffix (np. '_0000').
    label_suffix : str
        Label suffix, e.g. '_gt' or '_seg'.
    image_suffixes : list[str]
        Suffixes of images to scan (e.g. ['_0000', '_0001'], usually one modality for CT).
    out_json : str
        Output JSON file path for normalization parameters.
    percentile_low / high : float
        Percentiles to clip foreground values (default: 0.5% and 99.5%).
    sample_per_study : int
        Max number of foreground voxels to sample from each study for percentiles estimation.
    slice_first / not_specified_slice : bool
        If True, move the 'slice' axis to the last dimension (H, W, S).
    """
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    rng = np.random.default_rng(seed)

    # ---------- PASS 1: collect foreground samples for percentile estimation ----------
    samples: List[np.ndarray] = []
    total_fg_sampled = 0
    for sid in train_ids:
        try:
            lbl = nib.load(images_path_pattern.format(sid, label_suffix)).get_fdata()
        except Exception:
            if verbose: print(f"[WARN] Missing label for {sid}, skipping.")
            continue
        lbl = _maybe_move_slice_axis(lbl, slice_first, not_specified_slice)
        if lbl.ndim != 3:
            if verbose: print(f"[WARN] Label not 3D for {sid}, shape={lbl.shape}, skipping.")
            continue
        fg_mask = lbl > 0

        for sfx in image_suffixes:
            try:
                vol = nib.load(images_path_pattern.format(sid, sfx)).get_fdata()
            except Exception:
                if verbose: print(f"[WARN] Missing image {sfx} for {sid}, skipping this modality.")
                continue
            vol = _maybe_move_slice_axis(vol, slice_first, not_specified_slice)
            if vol.shape != fg_mask.shape:
                if verbose: print(f"[WARN] Shape mismatch {sid}: img{vol.shape} vs lbl{fg_mask.shape}, skipping this modality.")
                continue
            total_fg_sampled += _append_sample_from_foreground(samples, vol, fg_mask, sample_per_study, rng)

    if total_fg_sampled == 0:
        raise RuntimeError("No foreground voxels found on training set – cannot compute CT stats.")

    pooled = np.concatenate(samples, axis=0)
    p_low_val, p_high_val = np.percentile(pooled, [percentile_low, percentile_high])

    # ---------- PASS 2: calculate global mean and std on foreground voxels ----------
    g_mean, g_M2, g_n = 0.0, 0.0, 0
    for sid in train_ids:
        try:
            lbl = nib.load(images_path_pattern.format(sid, label_suffix)).get_fdata()
        except Exception:
            continue
        lbl = _maybe_move_slice_axis(lbl, slice_first, not_specified_slice)
        if lbl.ndim != 3:
            continue
        fg_mask = lbl > 0

        for sfx in image_suffixes:
            try:
                vol = nib.load(images_path_pattern.format(sid, sfx)).get_fdata()
            except Exception:
                continue
            vol = _maybe_move_slice_axis(vol, slice_first, not_specified_slice)
            if vol.shape != fg_mask.shape:
                continue
            v = vol[fg_mask]
            if v.size == 0:
                continue
            v = np.clip(v, p_low_val, p_high_val)
            b_mean = float(v.mean())
            b_var  = float(v.var(ddof=0))
            b_n    = int(v.size)
            g_mean, g_M2, g_n = _combine_mean_var((g_mean, g_M2, g_n), b_mean, b_var, b_n)

    if g_n == 0:
        raise RuntimeError("No foreground voxels in pass 2 – something went wrong.")
    g_var = g_M2 / max(g_n, 1)
    g_std = float(np.sqrt(g_var))

    out = {
        "p_low": float(p_low_val),
        "p_high": float(p_high_val),
        "mean": float(g_mean),
        "std": float(g_std),
        "n_voxels_used": int(g_n),
        "percentiles": [percentile_low, percentile_high],
        "sample_per_study": int(sample_per_study),
    }
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    if verbose:
        print(f"[OK] Saved CT stats to: {out_json}")
        print(f"     p_low={out['p_low']:.3f}, p_high={out['p_high']:.3f}, mean={out['mean']:.3f}, std={out['std']:.3f}, n={out['n_voxels_used']}")
    return out
