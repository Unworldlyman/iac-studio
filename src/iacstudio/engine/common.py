"""Shared helpers: devices, seeding, optimisers, schedules, data loaders, checkpoints."""

from __future__ import annotations

import math
import os
import platform
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from iacstudio.config import OptimizerConfig, ScheduleConfig, StudyConfig
from iacstudio.data.preprocess import CaseEntry, DatasetIndex
from iacstudio.data.samplers import PatchDataset3D, SliceDataset

DEFAULT_3D_ITERATIONS = 250


def resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def build_optimizer(params, cfg: OptimizerConfig) -> torch.optim.Optimizer:
    params = list(params)
    if cfg.name == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, nesterov=cfg.nesterov and cfg.momentum > 0,
                               weight_decay=cfg.weight_decay)
    if cfg.name == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, betas=cfg.betas, eps=cfg.eps, weight_decay=cfg.weight_decay)
    return torch.optim.AdamW(params, lr=cfg.lr, betas=cfg.betas, eps=cfg.eps, weight_decay=cfg.weight_decay)


class LRSchedule:
    """Per-step learning-rate schedule (warm-up + cosine, poly, constant) or epoch-level plateau."""

    def __init__(self, optimizer: torch.optim.Optimizer, cfg: ScheduleConfig, total_steps: int):
        self.opt = optimizer
        self.cfg = cfg
        self.total = max(1, total_steps)
        self.base = [g["lr"] for g in optimizer.param_groups]
        self.warmup = int(self.total * cfg.warmup_fraction) if cfg.name == "warmup_cosine" else 0
        self.plateau = (
            torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=cfg.plateau_factor, patience=cfg.plateau_patience,
                                                       min_lr=cfg.min_lr)
            if cfg.name == "plateau" else None
        )

    def lr_factor(self, step: int) -> float:
        c = self.cfg
        if c.name == "warmup_cosine":
            if step < self.warmup:
                return (step + 1) / max(1, self.warmup)
            t = (step - self.warmup) / max(1, self.total - self.warmup)
            return 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
        if c.name == "poly":
            return (1 - min(step, self.total) / self.total) ** c.poly_exponent
        return 1.0

    def step(self, step: int) -> None:
        if self.plateau is not None:
            return
        f = self.lr_factor(step)
        for g, base in zip(self.opt.param_groups, self.base):
            g["lr"] = max(self.cfg.min_lr, base * f) if self.cfg.name in ("warmup_cosine", "poly") else base

    def epoch_end(self, val_loss: float | None) -> None:
        if self.plateau is not None and val_loss is not None:
            self.plateau.step(val_loss)


SEARCH_SPLITS = ("search_weights", "search_arch")


def search_splits(cfg: StudyConfig) -> tuple[str, str]:
    """Split names of the search data: (cell weights, architecture)."""
    return SEARCH_SPLITS if cfg.split.search_data == "train_halves" else ("train", "val")


def search_halves(index: DatasetIndex, seed: int) -> tuple[list[CaseEntry], list[CaseEntry]]:
    """Search training patients split into two patient-disjoint halves (weights, architecture): the
    train_search_ds / val_search_ds of the IAC papers (the TF generator split the training volumes)."""
    cases = index.split("train", search_only=True)
    groups = sorted({c.group for c in cases})
    if len(groups) < 2:
        raise RuntimeError("split.search_data: train_halves needs at least two training patients")
    random.Random(seed + 11).shuffle(groups)
    weights = set(groups[: len(groups) // 2])
    return [c for c in cases if c.group in weights], [c for c in cases if c.group not in weights]


REFERENCE_SPLITS = ("train_ref", "train_rest")


def reference_halves(index: DatasetIndex, seed: int, fraction: float) -> tuple[list[CaseEntry], list[CaseEntry]]:
    """Training patients split (patient-level, seeded) into those used to train the reference (``train_ref``,
    ``split.reference_fraction``) and the rest (``train_rest``), never seen by the reference."""
    cases = index.split("train")
    groups = sorted({c.group for c in cases})
    random.Random(seed + 23).shuffle(groups)
    keep = set(groups[: max(1, round(len(groups) * fraction))])
    return [c for c in cases if c.group in keep], [c for c in cases if c.group not in keep]


def _cases(cfg: StudyConfig, index: DatasetIndex, split: str, search_only: bool) -> list[CaseEntry]:
    if split in REFERENCE_SPLITS:
        cases = reference_halves(index, cfg.split.seed, cfg.split.reference_fraction)[REFERENCE_SPLITS.index(split)]
    elif split in SEARCH_SPLITS:
        cases = search_halves(index, cfg.split.seed)[SEARCH_SPLITS.index(split)]
    else:
        cases = index.split(split, search_only=search_only)
    if not cases:
        raise RuntimeError(f"Split {split!r} is empty; adjust split fractions or add cases.")
    return cases


def make_loader(cfg: StudyConfig, index: DatasetIndex, split: str, batch_size: int, augmentation: str,
                iterations: int | None, train: bool, seed: int, search_only: bool = False,
                max_batches: int | None = None, stage: str = "train") -> DataLoader:
    d = cfg.dataset
    patch = cfg.stage_patch(stage)
    cases = _cases(cfg, index, split, search_only)
    if d.dimensionality == 2:
        length = iterations * batch_size if (train and iterations) else None
        fixed = train and d.train_crop == "fixed"
        bg = 1.0 if d.cache_slices != "all" else d.background_slice_fraction  # already subsampled in the cache
        ds = SliceDataset(cases, patch, augmentation if train else "none", d.foreground_probability,
                          bg, deterministic=not train, seed=seed, length=length, fixed_crop=fixed)
        if not train and max_batches:
            ds._length = min(len(ds.items), max_batches * batch_size)
    else:
        it = iterations or DEFAULT_3D_ITERATIONS
        if train:
            length = it * batch_size
        else:
            length = max_batches * batch_size if max_batches else max(len(cases) * 2, batch_size)
        ds = PatchDataset3D(cases, patch, augmentation if train else "none",
                            d.foreground_probability_3d if train else 1.0, length, deterministic=not train, seed=seed,
                            class_balanced=d.class_balanced_foreground)
    g = torch.Generator()
    g.manual_seed(seed)
    workers = cfg.runtime.num_workers
    shuffle = train and not (d.dimensionality == 2 and d.train_crop == "fixed")  # fixed: file order, as the TF readers
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=train and len(ds) >= batch_size,
                      num_workers=workers, pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0,
                      generator=g)


def infinite(loader: DataLoader):
    while True:
        yield from loader


def environment_info() -> dict:
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    }
    try:
        import iacstudio

        info["iacstudio"] = iacstudio.__version__
        root = Path(iacstudio.__file__).resolve().parents[2]
        info["git_commit"] = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                                            timeout=5).stdout.strip() or None
    except Exception:  # pragma: no cover
        pass
    return info


def save_checkpoint(path: Path, **payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def limit_gpu_memory(device: torch.device, limit_mb: int | None) -> None:
    """Cap the memory this process may allocate on ``device`` (``runtime.gpu_memory_limit_mb``)."""
    if not limit_mb or device.type != "cuda":
        return
    index = device.index if device.index is not None else torch.cuda.current_device()
    total = torch.cuda.get_device_properties(index).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, limit_mb * 2**20 / total), index)
