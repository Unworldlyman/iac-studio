"""Patient-level evaluation on full volumes."""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from iacstudio.config import StudyConfig
from iacstudio.data.preprocess import CaseEntry
from iacstudio.engine.events import EventLogger
from iacstudio.engine.metrics import bootstrap_ci, case_metrics


def _pad_to_multiple(x: torch.Tensor, divisor, min_size=None) -> tuple[torch.Tensor, list[slice]]:
    spatial = x.shape[2:]
    target = []
    for i, (s, d) in enumerate(zip(spatial, divisor)):
        t = max(s, min_size[i] if min_size else s)
        target.append(int(math.ceil(t / d) * d))
    pads, crop = [], []
    for s, t in zip(reversed(spatial), reversed(target)):
        before = (t - s) // 2
        pads += [before, t - s - before]
    for s, t in zip(spatial, target):
        before = (t - s) // 2
        crop.append(slice(before, before + s))
    return F.pad(x, pads), crop


def _gaussian(patch, sigma_scale: float = 0.125) -> torch.Tensor:
    grids = torch.meshgrid(*[torch.arange(p, dtype=torch.float32) for p in patch], indexing="ij")
    g = torch.ones(patch)
    for grid, p in zip(grids, patch):
        g = g * torch.exp(-((grid - (p - 1) / 2) ** 2) / (2 * (p * sigma_scale) ** 2))
    g = g / g.max()
    return g.clamp_min(1e-3)


def _window_starts(spatial, patch, overlap: float) -> list[list[int]]:
    step = [max(1, int(p * (1 - overlap))) for p in patch]
    starts = []
    for s, p, st in zip(spatial, patch, step):
        pos = list(range(0, max(s - p, 0) + 1, st))
        if pos[-1] != s - p:
            pos.append(s - p)
        starts.append(pos)
    return starts


@torch.no_grad()
def _predict_2d(model, vol: torch.Tensor, cfg: StudyConfig, device: torch.device, amp: bool) -> torch.Tensor:
    """2D: every slice is predicted with a sliding window of the training patch (nnU-Net convention: the network
    sees inputs of the size it was trained on; instance-normalised backbones depend on it) or, with
    ``evaluation.inference_2d: full_slice``, as one padded image."""
    bs = cfg.evaluation.batch_size
    slices = vol.permute(1, 0, 2, 3)  # [Z, C, Y, X]
    if cfg.evaluation.inference_2d == "full_slice":
        probs = []
        for z0 in range(0, slices.shape[0], bs):
            x, crop = _pad_to_multiple(slices[z0 : z0 + bs].to(device), model.input_divisor)
            with torch.autocast(device.type, enabled=amp):
                out = model(x)[0].float()
            probs.append(torch.softmax(out, 1)[(slice(None), slice(None)) + tuple(crop)].cpu())
        return torch.cat(probs).permute(1, 0, 2, 3)
    patch = list(cfg.stage_patch("train"))
    x, crop = _pad_to_multiple(slices, [1, 1], min_size=patch)
    spatial = x.shape[2:]
    weight = _gaussian(patch) if cfg.evaluation.gaussian_weighting else torch.ones(patch)
    acc = torch.zeros((x.shape[0], model.num_classes, *spatial))
    norm = torch.zeros(spatial)
    ys, xs = _window_starts(spatial, patch, cfg.evaluation.sliding_window_overlap)
    for y in ys:
        for xx in xs:
            sl = (slice(y, y + patch[0]), slice(xx, xx + patch[1]))
            for z0 in range(0, x.shape[0], bs):
                tile = x[(slice(z0, z0 + bs), slice(None)) + sl].to(device)
                with torch.autocast(device.type, enabled=amp):
                    out = model(tile)[0].float()
                acc[(slice(z0, z0 + bs), slice(None)) + sl] += torch.softmax(out, 1).cpu() * weight
            norm[sl] += weight
    probs = acc / norm.clamp_min(1e-8)
    return probs[(slice(None), slice(None)) + tuple(crop)].permute(1, 0, 2, 3)


@torch.no_grad()
def predict_probabilities(model, image: np.ndarray, cfg: StudyConfig, device: torch.device) -> torch.Tensor:
    """Return softmax probabilities [K, Z, Y, X] for one case."""
    model.eval()
    amp = cfg.runtime.amp and device.type == "cuda"
    vol = torch.from_numpy(np.array(image, dtype=np.float32, copy=True))
    if cfg.dataset.dimensionality == 2:
        return _predict_2d(model, vol, cfg, device, amp)

    patch = list(cfg.dataset.patch_size)
    x = vol[None]
    x, crop = _pad_to_multiple(x, [1, 1, 1], min_size=patch)
    spatial = x.shape[2:]
    starts = _window_starts(spatial, patch, cfg.evaluation.sliding_window_overlap)
    weight = _gaussian(patch) if cfg.evaluation.gaussian_weighting else torch.ones(patch)
    acc = torch.zeros((model.num_classes, *spatial))
    norm = torch.zeros(spatial)
    for z in starts[0]:
        for y in starts[1]:
            for xx in starts[2]:
                sl = (slice(z, z + patch[0]), slice(y, y + patch[1]), slice(xx, xx + patch[2]))
                tile = x[(slice(None), slice(None)) + sl].to(device)
                with torch.autocast(device.type, enabled=amp):
                    out = model(tile)[0].float()
                acc[(slice(None),) + sl] += torch.softmax(out, 1)[0].cpu() * weight
                norm[sl] += weight
    probs = acc / norm.clamp_min(1e-8)
    return probs[(slice(None),) + tuple(crop)]


def evaluate_cases(model, cases: list[CaseEntry], cfg: StudyConfig, device: torch.device, num_classes: int,
                   out_dir: Path, events: EventLogger, label: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    # cache_slices used / foreground_crops store a subset of the slices, so the volume is not contiguous along Z: no HD95
    with_hd95 = cfg.evaluation.hd95 and cfg.dataset.cache_slices == "all"
    latencies = []
    for i, case in enumerate(cases):
        img, lbl = case.load(mmap=True)
        t0 = time.perf_counter()
        probs = predict_probabilities(model, np.asarray(img, dtype=np.float32), cfg, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies.append(time.perf_counter() - t0)
        pred = probs.argmax(0).numpy().astype(np.uint8)
        m = case_metrics(pred, np.asarray(lbl), num_classes, case.spacing, with_hd95,
                         cfg.evaluation.hd95_empty, cfg.evaluation.classes)
        row = case_row(case.case_id, case.group, m, latencies[-1])
        rows.append(row)
        events.emit("eval_case", stage="eval", case=case.case_id, index=i + 1, total=len(cases), dice=m["dice"],
                    hd95=m.get("hd95"))
    summary = write_eval_outputs(rows, out_dir, label, with_hd95,
                                 float(np.mean(latencies)) if latencies else None)
    events.emit("eval_summary", stage="eval", label=label, summary=summary)
    return summary


def case_row(case_id: str, group: str, m: dict, seconds: float | None = None) -> dict:
    """One row of ``per_case.csv`` from :func:`case_metrics` (shared by both backends)."""
    row = {"case_id": case_id, "group": group, "dice": m["dice"], "hd95": m.get("hd95"), "seconds": seconds}
    if "hd95_one_empty" in m:
        row["hd95_one_empty"] = m["hd95_one_empty"]
    for c, v in m["per_class"].items():
        row[f"dice_{c}"] = v["dice"]
        if "hd95" in v:
            row[f"hd95_{c}"] = v["hd95"]
    return row


def _valid(v) -> bool:
    return v is not None and v != "" and not (isinstance(v, float) and math.isnan(v))


def _patient_means(rows: list[dict], key: str) -> list[float]:
    """Patient-level values: the cases (e.g. ACDC ED and ES) of a patient are averaged first."""
    by: dict[str, list[float]] = {}
    for r in rows:
        if _valid(r.get(key)):
            by.setdefault(str(r.get("group") or r["case_id"]), []).append(float(r[key]))
    return [float(np.mean(v)) for v in by.values()]


def _phase(case_id: str) -> str | None:
    tail = str(case_id).rsplit("_", 1)[-1].upper()
    return tail if tail in ("ED", "ES") else None


def write_eval_outputs(rows: list[dict], out_dir: Path, label: str, with_hd95: bool, mean_case_seconds: float | None,
                       extra: dict | None = None) -> dict:
    """Write ``per_case.csv`` and ``summary.json`` (shared by the PyTorch evaluation and the TF result import)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("case_id", "group"), k))
    with (out_dir / "per_case.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def describe(vals):
        if not vals:
            return {"mean": None, "std": None, "median": None, "n": 0, "ci95": [None, None]}
        lo, hi = bootstrap_ci(vals)
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "median": float(np.median(vals)),
                "n": len(vals), "ci95": [lo, hi]}

    def stat(key, subset=None):  # patient level (the unit of analysis); CI by bootstrap over patients
        return describe(_patient_means(subset if subset is not None else rows, key))

    patients = {str(r.get("group") or r["case_id"]) for r in rows}
    summary = {"label": label, "unit": "patient", "num_cases": len(rows), "num_patients": len(patients),
               "dice": stat("dice"), "mean_case_seconds": mean_case_seconds,
               "case_level_dice": describe([float(r["dice"]) for r in rows if _valid(r.get("dice"))])}
    if with_hd95:
        summary["hd95"] = stat("hd95")
        summary["hd95_one_empty_classes"] = int(sum(int(r.get("hd95_one_empty") or 0) for r in rows))
    summary["per_class_dice"] = {k: stat(k)["mean"] for k in keys if k.startswith("dice_")}
    if with_hd95:
        summary["per_class_hd95"] = {k: stat(k)["mean"] for k in keys if k.startswith("hd95_") and k[5:].isdigit()}
    phases = sorted({p for p in (_phase(r["case_id"]) for r in rows) if p})
    if phases:  # ACDC: end-diastole / end-systole reported separately, as in the ACDC challenge
        summary["by_phase"] = {}
        for ph in phases:
            sub = [r for r in rows if _phase(r["case_id"]) == ph]
            entry = {"dice": stat("dice", sub)["mean"],
                     "per_class_dice": {k: stat(k, sub)["mean"] for k in keys if k.startswith("dice_")}}
            if with_hd95:
                entry["hd95"] = stat("hd95", sub)["mean"]
                entry["per_class_hd95"] = {k: stat(k, sub)["mean"] for k in keys
                                           if k.startswith("hd95_") and k[5:].isdigit()}
            summary["by_phase"][ph] = entry
    summary.update(extra or {})
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def paired_patient_deltas(per_case_a: Path, per_case_b: Path, key: str = "dice") -> dict:
    """Paired patient-level difference b - a with a bootstrap 95% CI (cases averaged per patient)."""

    def load(p):
        by_group: dict[str, list[float]] = {}
        with open(p) as fh:
            for r in csv.DictReader(fh):
                v = r.get(key)
                if v not in (None, "", "nan"):
                    by_group.setdefault(r["group"], []).append(float(v))
        return {g: float(np.mean(v)) for g, v in by_group.items()}

    a, b = load(per_case_a), load(per_case_b)
    common = sorted(set(a) & set(b))
    deltas = [b[g] - a[g] for g in common]
    lo, hi = bootstrap_ci(deltas)
    p = None
    if len(deltas) >= 5 and any(d != 0 for d in deltas):
        from scipy.stats import wilcoxon

        p = float(wilcoxon(deltas).pvalue)
    return {"n": len(common), "mean_delta": float(np.mean(deltas)) if deltas else None, "ci95": [lo, hi],
            "wilcoxon_p": p}
