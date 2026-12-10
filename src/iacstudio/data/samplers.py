"""PyTorch datasets producing training patches from the preprocessing cache."""

from __future__ import annotations

import itertools

import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from iacstudio.data.augment import augment
from iacstudio.data.preprocess import CaseEntry

_COUNTER = itertools.count()


def sample_rng(idx: int, deterministic: bool, seed: int) -> np.random.Generator:
    """Reproducible RNG: derived from the torch seed (set per study seed and per DataLoader worker)."""
    if deterministic:
        return np.random.default_rng(seed + idx)
    info = get_worker_info()
    base = info.seed if info is not None else torch.initial_seed()
    return np.random.default_rng([base % 2**32, idx, next(_COUNTER)])


def pad_to(image: np.ndarray, label: np.ndarray, size) -> tuple[np.ndarray, np.ndarray]:
    pads = [(0, 0)] + [(max(s - d, 0) // 2, max(s - d, 0) - max(s - d, 0) // 2) for d, s in zip(label.shape, size)]
    if any(p != (0, 0) for p in pads):
        image = np.pad(image, pads, mode="constant")
        label = np.pad(label, pads[1:], mode="constant")
    return image, label


def crop_patch(image: np.ndarray, label: np.ndarray, size, rng: np.random.Generator | None, p_fg: float,
               deterministic: bool = False, class_balanced: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Crop ``size`` around a foreground voxel with probability ``p_fg`` (otherwise uniformly).

    ``class_balanced``: the voxel is drawn from a uniformly drawn class of the case instead of all foreground."""
    image, label = pad_to(image, label, size)
    shape = np.asarray(label.shape)
    size = np.asarray(size)
    fg = None
    if deterministic:
        coords = np.argwhere(label > 0)
        center = coords.mean(axis=0).astype(int) if len(coords) else shape // 2
    elif rng is not None and rng.random() < p_fg:
        if class_balanced:
            present = np.unique(label)
            present = present[present > 0]
            fg = np.argwhere(label == rng.choice(present)) if len(present) else present
        else:
            fg = np.argwhere(label > 0)
        center = fg[rng.integers(len(fg))] if len(fg) else None
        if center is None:
            fg = None
    if not deterministic and fg is None:
        start = np.array([rng.integers(0, s - c + 1) for s, c in zip(shape, size)])
    else:
        start = np.clip(np.asarray(center) - size // 2, 0, shape - size)
    sl = tuple(slice(int(s), int(s + c)) for s, c in zip(start, size))
    return np.ascontiguousarray(image[(slice(None),) + sl]), np.ascontiguousarray(label[sl])


class SliceDataset(Dataset):
    """2D slices along Z. Background-only slices are kept with probability ``background_fraction``."""

    def __init__(self, cases: list[CaseEntry], patch_size, augmentation: str = "none", p_fg: float = 0.66,
                 background_fraction: float = 0.2, deterministic: bool = False, seed: int = 0,
                 length: int | None = None, fixed_crop: bool = False):
        self.cases = cases
        self.fixed_crop = fixed_crop  # same patch around the foreground centroid in every epoch (TF 2D scripts)
        self.patch_size = tuple(patch_size)
        self.augmentation = augmentation
        self.p_fg = p_fg
        self.deterministic = deterministic
        self.seed = seed
        self._length = length
        rng = np.random.default_rng(seed)
        self.items: list[tuple[int, int]] = []
        for ci, case in enumerate(cases):
            _, lbl = case.load()
            has_fg = np.asarray(lbl.reshape(lbl.shape[0], -1).max(axis=1)) > 0
            for z in range(lbl.shape[0]):
                if has_fg[z] or rng.random() < background_fraction:
                    self.items.append((ci, z))
        if not self.items:
            self.items = [(ci, z) for ci, c in enumerate(cases) for z in range(c.shape[0])]
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return self._length or len(self.items)

    def _case(self, ci: int):
        if ci not in self._cache:
            self._cache[ci] = self.cases[ci].load(mmap=True)
        return self._cache[ci]

    def __getitem__(self, idx: int):
        rng = sample_rng(idx, self.deterministic, self.seed)
        if self._length:
            idx = int(rng.integers(len(self.items))) if not self.deterministic else idx % len(self.items)
        ci, z = self.items[idx]
        img, lbl = self._case(ci)
        image = np.asarray(img[:, z], dtype=np.float32)
        label = np.asarray(lbl[z], dtype=np.uint8)
        image, label = augment(image, label, rng, "none" if self.deterministic else self.augmentation)
        image, label = crop_patch(image, label, self.patch_size, rng, self.p_fg, self.deterministic or self.fixed_crop)
        return torch.from_numpy(np.ascontiguousarray(image).copy()), torch.from_numpy(label.astype(np.int64))


class PatchDataset3D(Dataset):
    """Random 3D patches (one sample = one patch from a uniformly drawn case)."""

    def __init__(self, cases: list[CaseEntry], patch_size, augmentation: str = "none", p_fg: float = 0.33,
                 length: int = 250, deterministic: bool = False, seed: int = 0, class_balanced: bool = False):
        self.cases = cases
        self.class_balanced = class_balanced
        self.patch_size = tuple(patch_size)
        self.augmentation = augmentation
        self.p_fg = p_fg
        self.length = length
        self.deterministic = deterministic
        self.seed = seed
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        rng = sample_rng(idx, self.deterministic, self.seed)
        ci = idx % len(self.cases) if self.deterministic else int(rng.integers(len(self.cases)))
        if ci not in self._cache:
            self._cache[ci] = self.cases[ci].load(mmap=True)
        img, lbl = self._cache[ci]
        # crop a slightly larger region first so that spatial augmentation does not need the full volume
        margin = [int(s * 0.25) if self.augmentation != "none" and not self.deterministic else 0 for s in self.patch_size]
        big = [s + 2 * m for s, m in zip(self.patch_size, margin)]
        image, label = crop_patch(np.asarray(img), np.asarray(lbl), big, rng, self.p_fg, self.deterministic,
                                  self.class_balanced)
        image, label = augment(image.astype(np.float32), label, rng, "none" if self.deterministic else self.augmentation)
        if any(margin):
            sl = tuple(slice(m, m + s) for m, s in zip(margin, self.patch_size))
            image, label = image[(slice(None),) + sl], label[sl]
        return torch.from_numpy(np.ascontiguousarray(image)), torch.from_numpy(np.ascontiguousarray(label).astype(np.int64))
