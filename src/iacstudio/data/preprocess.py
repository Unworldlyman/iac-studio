"""Preprocessing cache: normalisation, optional resampling/cropping and patient-level splits.

Each case is stored as two ``.npy`` files (image ``[C, Z, Y, X]`` float32, label ``[Z, Y, X]`` uint8) that
are memory-mapped by the samplers. ``index.json`` records the split, spacing and foreground statistics.
"""

from __future__ import annotations

import hashlib
import json
import random
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from iacstudio.config import DatasetConfig, SplitConfig
from iacstudio.data import readers
from iacstudio.data.readers import CaseRecord, DatasetMeta

INDEX_VERSION = 1


@dataclass
class CaseEntry:
    case_id: str
    group: str
    image: str
    label: str
    spacing: list[float]
    shape: list[int]
    classes: list[int]
    split: str
    search: bool
    slices: list[int] | None = None  # cache_slices = used: original indices of the stored slices

    def load(self, mmap: bool = True) -> tuple[np.ndarray, np.ndarray]:
        mode = "r" if mmap else None
        return np.load(self.image, mmap_mode=mode), np.load(self.label, mmap_mode=mode)


@dataclass
class DatasetIndex:
    root: Path
    meta: dict
    cases: list[CaseEntry]

    @property
    def num_classes(self) -> int:
        return int(self.meta["num_classes"])

    @property
    def num_channels(self) -> int:
        return len(self.meta["channel_names"])

    def split(self, name: str, search_only: bool = False) -> list[CaseEntry]:
        return [c for c in self.cases if c.split == name and (c.search or not search_only)]

    def summary(self) -> dict:
        counts = {s: len(self.split(s)) for s in ("train", "val", "test")}
        return {"cases": len(self.cases), **counts, "num_classes": self.num_classes, "channels": self.meta["channel_names"]}

    @classmethod
    def load(cls, root: str | Path) -> DatasetIndex:
        root = Path(root)
        data = json.loads((root / "index.json").read_text())
        return cls(root, data["meta"], _entries(root, data["cases"]))


def _entries(root: Path, cases: list[dict]) -> list[CaseEntry]:
    """Case entries with the array paths resolved inside ``root/cases`` (indices store them relative to the cache;
    older indices held paths relative to the working directory of the first run)."""
    out = []
    for c in cases:
        e = CaseEntry(**c)
        for attr in ("image", "label"):
            p = Path(getattr(e, attr))
            if not p.is_absolute() or not p.exists():
                setattr(e, attr, str((root / "cases" / p.name).resolve()))
        out.append(e)
    return out


# --------------------------------------------------------------------------------------- listing
def list_dataset(cfg: DatasetConfig) -> tuple[list[CaseRecord], DatasetMeta]:
    root = Path(cfg.root).expanduser()
    if cfg.kind == "synthetic":
        return [CaseRecord(f"syn_{i:03d}", f"syn_{i:03d}", [], None) for i in range(cfg.synthetic_cases)], DatasetMeta(
            ["synthetic"], {"background": 0, **{f"class_{k}": k for k in range(1, cfg.synthetic_classes)}}, ["zscore"]
        )
    if cfg.kind == "nnunet_raw":
        records, meta = readers.read_nnunet_raw(root, cfg.group_regex)
    elif cfg.kind == "nnunet_preprocessed":
        records, meta = readers.read_nnunet_preprocessed(root, cfg.plans_identifier, cfg.nnunet_configuration, cfg.group_regex)
    elif cfg.kind == "acdc":
        records, meta = readers.read_acdc(root)
    elif cfg.kind == "brats2023":
        records, meta = readers.read_brats2023(root, cfg.modalities)
    elif cfg.kind == "kits23":
        records, meta = readers.read_kits23(root)
    elif cfg.kind == "amos22":
        records, meta = readers.read_amos22(root, cfg.case_filter)
    else:  # pragma: no cover
        raise ValueError(cfg.kind)
    if cfg.case_filter and cfg.kind != "amos22":
        import re

        records = [r for r in records if re.search(cfg.case_filter, r.case_id)]
    if not records:
        raise FileNotFoundError(f"No cases found for dataset kind={cfg.kind} in {root}")
    return records, meta


def synthetic_case(index: int, shape, num_classes: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Ellipsoids of different classes on a noisy background (for tests, demos and smoke runs)."""
    rng = np.random.default_rng(seed * 1000 + index)
    z, y, x = shape
    label = np.zeros(shape, dtype=np.uint8)
    zz, yy, xx = np.meshgrid(np.arange(z), np.arange(y), np.arange(x), indexing="ij")
    for cls in range(1, num_classes):
        for _ in range(int(rng.integers(1, 3))):
            c = rng.uniform([z * 0.2, y * 0.2, x * 0.2], [z * 0.8, y * 0.8, x * 0.8])
            r = rng.uniform([max(z * 0.12, 1.5), y * 0.08, x * 0.08], [max(z * 0.3, 2.0), y * 0.22, x * 0.22])
            mask = ((zz - c[0]) / r[0]) ** 2 + ((yy - c[1]) / r[1]) ** 2 + ((xx - c[2]) / r[2]) ** 2 <= 1.0
            label[mask] = cls
    image = rng.normal(0.0, 0.6, size=shape).astype(np.float32) + 1.0
    for cls in range(1, num_classes):
        image[label == cls] += 1.5 * cls
    return image[None], label, (2.0, 1.0, 1.0)


# --------------------------------------------------------------------------------------- splits
def tf_reference_split(groups: list[str], presence: dict[str, np.ndarray], cfg: SplitConfig) -> dict[str, str]:
    """Split of the TF generators of the IAC papers (TFRecordsGenerator.iterative_split, upstream 63e4834):
    sorted patients, random.Random(seed).shuffle, np.random.default_rng(seed).permutation, then the test and the
    validation patients are filled greedily with the patient whose class presence best covers the classes still
    missing (ties: first in permuted order); the remaining patients are training patients."""
    ids = sorted(set(groups))
    random.Random(cfg.seed).shuffle(ids)
    perm = np.random.default_rng(cfg.seed).permutation(len(ids))
    ids = [ids[i] for i in perm]
    labels = np.stack([np.asarray(presence[g], dtype=np.int64) for g in ids]) if ids else np.zeros((0, 1), np.int64)
    n_tst, n_val = int(round(len(ids) * cfg.test_fraction)), int(round(len(ids) * cfg.val_fraction))
    left = list(range(len(ids)))
    assign: dict[str, str] = {}
    for name, size in (("test", n_tst), ("val", n_val)):
        total = labels.sum(0).astype(np.float64)
        total[total <= 0] = 1e-9
        have = np.zeros_like(total)
        taken = 0
        while taken < size and left:
            need = np.maximum(0.0, total - have)
            best = max(left, key=lambda i: float(np.dot(labels[i], need)))
            assign[ids[best]] = name
            have += labels[best]
            left.remove(best)
            taken += 1
    for i in left:
        assign[ids[i]] = "train"
    return assign


def file_split(groups: list[str], cfg: SplitConfig) -> dict[str, str]:
    """split.source = file: patient lists {"train": [...], "val": [...], "test": [...]} from split.file."""
    if not cfg.file:
        raise ValueError("split.source = file needs split.file")
    lists = json.loads(Path(cfg.file).expanduser().read_text())
    assign: dict[str, str] = {}
    for part in ("train", "val", "test"):
        for g in lists.get(part, []):
            if g in assign:
                raise ValueError(f"split.file: patient {g} is listed twice")
            assign[g] = part
    missing, extra = set(groups) - set(assign), set(assign) - set(groups)
    if missing or extra:
        raise ValueError(f"split.file does not match the dataset: {len(missing)} patients not listed "
                         f"(e.g. {sorted(missing)[:3]}), {len(extra)} listed but absent (e.g. {sorted(extra)[:3]})")
    return assign


def make_split(groups: list[str], cfg: SplitConfig, fold_split: tuple[list[str], list[str]] | None = None,
               case_to_group: dict[str, str] | None = None,
               presence: dict[str, np.ndarray] | None = None) -> dict[str, str]:
    """Patient-level split: returns group -> 'train' | 'val' | 'test'."""
    uniq = sorted(set(groups))
    rng = random.Random(cfg.seed)
    assign: dict[str, str] = {}
    if cfg.source == "file":
        return file_split(uniq, cfg)
    if cfg.source == "tf_reference":
        if presence is None:
            raise ValueError("split.source = tf_reference needs the class presence of every patient")
        return tf_reference_split(uniq, presence, cfg)
    if cfg.source == "nnunet_fold":
        if fold_split is None:
            raise FileNotFoundError("split.source = nnunet_fold requires splits_final.json")
        to_group = case_to_group or {}
        test_groups = {to_group.get(c, c) for c in fold_split[1]}
        rest = [g for g in uniq if g not in test_groups]
    else:
        rest = list(uniq)
        rng.shuffle(rest)
        n_test = round(cfg.test_fraction * len(uniq))
        if cfg.test_fraction > 0 and len(uniq) >= 3:
            n_test = max(1, n_test)
        test_groups = set(rest[:n_test])
        rest = rest[n_test:]
    rest = sorted(rest)
    rng.shuffle(rest)
    n_val = round(cfg.val_fraction * len(uniq))
    if cfg.val_fraction > 0 and len(rest) >= 2:
        n_val = max(1, min(n_val, len(rest) - 1))
    for g in test_groups:
        assign[g] = "test"
    for i, g in enumerate(rest):
        assign[g] = "val" if i < n_val else "train"
    return assign


# --------------------------------------------------------------------------------------- normalisation
def _resolve_schemes(cfg: DatasetConfig, meta: DatasetMeta) -> list[str]:
    if cfg.normalization == "auto":
        return list(meta.default_normalization)
    return [cfg.normalization] * len(meta.channel_names)


def zscore_foreground(channel: np.ndarray) -> np.ndarray:
    mask = channel != 0
    vals = channel[mask] if mask.any() else channel.reshape(-1)
    mean, std = float(vals.mean()), float(vals.std())
    return ((channel - mean) / max(std, 1e-8)).astype(np.float32)


def ct_statistics(samples: list[np.ndarray]) -> dict:
    vals = np.concatenate([s.reshape(-1) for s in samples]) if samples else np.zeros(1)
    lo, hi = np.percentile(vals, [0.5, 99.5])
    return {"lower": float(lo), "upper": float(hi), "mean": float(vals.mean()), "std": float(vals.std())}


def normalize_ct(channel: np.ndarray, stats: dict) -> np.ndarray:
    c = np.clip(channel, stats["lower"], stats["upper"])
    return ((c - stats["mean"]) / max(stats["std"], 1e-8)).astype(np.float32)


def crop_to_nonzero(image: np.ndarray, label: np.ndarray, margin: int = 0):
    mask = np.any(image != 0, axis=0) | (label > 0)
    if not mask.any():
        return image, label
    coords = np.where(mask)
    sl = tuple(slice(max(int(c.min()) - margin, 0), int(c.max()) + 1 + margin) for c in coords)
    return image[(slice(None),) + sl], label[sl]


def resample(image: np.ndarray, label: np.ndarray, spacing, target) -> tuple[np.ndarray, np.ndarray]:
    from scipy.ndimage import zoom

    factors = [s / t for s, t in zip(spacing, target)]
    if np.allclose(factors, 1.0, atol=1e-3):
        return image, label
    image = np.stack([zoom(c, factors, order=3) for c in image]).astype(np.float32)
    label = zoom(label, factors, order=0).astype(np.uint8)
    return image, label


# --------------------------------------------------------------------------------------- main entry
def _crop_start(coords: np.ndarray, size: int, crop: int) -> int | None:
    """TFRecordsGenerator.get_crop_params of the TF code for one axis: window around the centre of the labels."""
    start = max(int((coords.min() + coords.max()) // 2) - crop // 2, 0)
    if start + crop > size:
        start = size - crop
    return start if start >= 0 else None


def foreground_crops(img: np.ndarray, lbl: np.ndarray, patch) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Slices with foreground, each cropped to ``patch`` around the centre of the bounding box of its labels; slices
    where the crop does not fit are dropped (TF generators with crop=True, 485bd8e .. 17a9cf3). Returns float16."""
    ph, pw = int(patch[0]), int(patch[1])
    imgs, lbls, kept = [], [], []
    for z in range(lbl.shape[0]):
        ys, xs = np.nonzero(lbl[z] > 0)
        if len(ys) == 0:
            continue
        y0, x0 = _crop_start(ys, lbl.shape[1], ph), _crop_start(xs, lbl.shape[2], pw)
        if y0 is None or x0 is None:
            continue
        imgs.append(img[:, z, y0:y0 + ph, x0:x0 + pw])
        lbls.append(lbl[z, y0:y0 + ph, x0:x0 + pw])
        kept.append(z)
    if not kept:  # no usable slice: the centre crop of the middle slice (keeps the case readable)
        z = lbl.shape[0] // 2
        y0, x0 = max((lbl.shape[1] - ph) // 2, 0), max((lbl.shape[2] - pw) // 2, 0)
        imgs, lbls, kept = [img[:, z, y0:y0 + ph, x0:x0 + pw]], [lbl[z, y0:y0 + ph, x0:x0 + pw]], [z]
    return np.stack(imgs, axis=1).astype(np.float16), np.stack(lbls), kept


def dataset_fingerprint(cfg: DatasetConfig) -> str:
    keys = cfg.model_dump(exclude={"cache_dir", "patch_size", "foreground_probability", "background_slice_fraction",
                                  "train_crop", "foreground_probability_3d", "class_balanced_foreground"})
    if cfg.ct_statistics is None:  # added later: existing caches keep their fingerprint
        keys.pop("ct_statistics")
    if cfg.cache_slices == "used":  # the stored slices depend on the background fraction
        keys["background_slice_fraction"] = cfg.background_slice_fraction
    if cfg.cache_slices == "foreground_crops":  # ... or on the crop size
        keys["patch_size"] = cfg.patch_size
    return hashlib.sha1(json.dumps(keys, sort_keys=True, default=str).encode()).hexdigest()[:12]


def study_split(cfg: DatasetConfig, split_cfg: SplitConfig) -> tuple[list[CaseRecord], DatasetMeta, dict[str, str]]:
    """Cases of the study (after max_cases / case_filter) and the patient-level split (group -> train/val/test).

    Shared by the PyTorch pipeline and the TensorFlow bridge, so that both backends use the same patients."""
    records, meta = list_dataset(cfg)
    groups_order = sorted({r.group for r in records})
    if cfg.max_cases:
        keep = set(groups_order[: cfg.max_cases])
        records = [r for r in records if r.group in keep]
    fold_split = None
    if split_cfg.source == "nnunet_fold":
        fold_split = readers.nnunet_fold_split(Path(cfg.root).expanduser(), split_cfg.fold)
    case_to_group = {r.case_id: r.group for r in records}
    presence = _class_presence(cfg, records, meta) if split_cfg.source == "tf_reference" else None
    return records, meta, make_split([r.group for r in records], split_cfg, fold_split, case_to_group, presence)


def _class_presence(cfg: DatasetConfig, records: list[CaseRecord], meta: DatasetMeta) -> dict[str, np.ndarray]:
    """Per patient: which foreground label values occur in any of its cases (scan_case_classes of the TF code)."""
    found: dict[str, set[int]] = {}
    for i, rec in enumerate(records):
        if cfg.kind == "synthetic":
            lbl = synthetic_case(i, tuple(cfg.synthetic_shape), cfg.synthetic_classes)[1]
        elif meta.preprocessed:
            lbl = readers.load_preprocessed_case(rec)[1]
        elif rec.label and str(rec.label).endswith((".nii", ".nii.gz")):  # the label file only (orientation irrelevant)
            import nibabel as nib

            lbl = np.asarray(nib.load(rec.label).dataobj)
        else:
            lbl = readers.load_raw_case(rec, cfg.slice_axis)[1]
        found.setdefault(rec.group, set()).update(int(v) for v in np.unique(lbl) if v > 0)
    values = sorted(set().union(*found.values())) if found else []
    return {g: np.array([int(v in s) for v in values] or [0]) for g, s in found.items()}


def prepare_dataset(cfg: DatasetConfig, split_cfg: SplitConfig, cache_root: str | Path, log=print) -> DatasetIndex:
    """Create (or reuse) the preprocessing cache and the patient-level split."""
    fp = dataset_fingerprint(cfg)
    # fields added later are left out unless used, so that existing caches keep their index (reference_fraction only
    # selects training patients at load time, see engine.common.reference_halves)
    keys = split_cfg.model_dump(exclude={"reference_fraction", "file"})
    if split_cfg.source == "file" and split_cfg.file:  # the lists, not only their path
        keys["file"] = hashlib.sha1(Path(split_cfg.file).expanduser().read_bytes()).hexdigest()
    split_fp = hashlib.sha1(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:8]
    root = Path(cache_root) / f"{cfg.kind}_{fp}"
    index_path = root / f"index_{split_fp}.json"
    if index_path.exists():
        data = json.loads(index_path.read_text())
        if data.get("version") == INDEX_VERSION:
            (root / "index.json").write_text(index_path.read_text())
            return DatasetIndex(root, data["meta"], _entries(root, data["cases"]))

    records, meta, assign = study_split(cfg, split_cfg)
    root.mkdir(parents=True, exist_ok=True)
    (root / "cases").mkdir(exist_ok=True)
    train_groups = sorted(g for g, s in assign.items() if s == "train")
    rng = random.Random(split_cfg.seed + 7)
    rng.shuffle(train_groups)
    n_search = max(1, round(split_cfg.search_train_fraction * len(train_groups))) if train_groups else 0
    search_groups = set(train_groups[:n_search])

    schemes = _resolve_schemes(cfg, meta)
    target = cfg.target_spacing

    def load(rec: CaseRecord, idx: int):
        if cfg.kind == "synthetic":
            return synthetic_case(idx, tuple(cfg.synthetic_shape), cfg.synthetic_classes)
        if meta.preprocessed:
            return readers.load_preprocessed_case(rec)
        return readers.load_raw_case(rec, cfg.slice_axis)

    # Dataset-level CT statistics from training foreground voxels (nnU-Net style).
    ct_stats: dict[int, dict] = {}
    if "ct" in schemes and cfg.ct_statistics is not None:
        ct_stats = {c: dict(cfg.ct_statistics) for c, s in enumerate(schemes) if s == "ct"}
    elif "ct" in schemes:
        samples: dict[int, list[np.ndarray]] = {c: [] for c, s in enumerate(schemes) if s == "ct"}
        srng = np.random.default_rng(0)
        for i, rec in enumerate(records):
            if assign[rec.group] != "train":
                continue
            img, lbl, _ = load(rec, i)
            fg = lbl > 0
            for c in samples:
                vals = img[c][fg] if fg.any() else img[c].reshape(-1)
                samples[c].append(srng.choice(vals, size=min(len(vals), 10000), replace=False))
        ct_stats = {c: ct_statistics(v) for c, v in samples.items()}

    spacings = []
    if target == "median":
        for i, rec in enumerate(records):
            if assign[rec.group] == "train":
                spacings.append(load(rec, i)[2])
        target = list(np.median(np.asarray(spacings), axis=0)) if spacings else None

    entries: list[CaseEntry] = []
    for i, rec in enumerate(records):
        img, lbl, spacing = load(rec, i)
        if cfg.crop_to_nonzero and not meta.preprocessed:
            img, lbl = crop_to_nonzero(img, lbl)
        if target is not None and not meta.preprocessed:
            img, lbl = resample(img, lbl, spacing, target)
            spacing = tuple(target)
        out = np.empty_like(img, dtype=np.float32)
        for c, scheme in enumerate(schemes):
            if scheme == "zscore":
                out[c] = zscore_foreground(img[c])
            elif scheme == "ct":
                out[c] = normalize_ct(img[c], ct_stats[c])
            else:
                out[c] = img[c]
        kept = None
        if cfg.cache_slices == "used":  # foreground slices + a fixed fraction of the others, float16 (TFRecords of TF)
            has_fg = lbl.reshape(lbl.shape[0], -1).max(axis=1) > 0
            keep = has_fg | (np.random.default_rng(zlib.crc32(rec.case_id.encode())).random(lbl.shape[0])
                             < cfg.background_slice_fraction)
            if not keep.any():
                keep[lbl.shape[0] // 2] = True
            kept = [int(z) for z in np.flatnonzero(keep)]
            out, lbl = out[:, keep].astype(np.float16), lbl[keep]
        elif cfg.cache_slices == "foreground_crops":
            out, lbl, kept = foreground_crops(out, lbl, cfg.patch_size)
        ip, lp = root / "cases" / f"{rec.case_id}_img.npy", root / "cases" / f"{rec.case_id}_seg.npy"
        np.save(ip, out)
        np.save(lp, lbl.astype(np.uint8))
        split = assign[rec.group]
        entries.append(CaseEntry(rec.case_id, rec.group, str(ip), str(lp), [float(s) for s in spacing], list(lbl.shape),
                                 sorted(int(v) for v in np.unique(lbl) if v > 0), split, split == "train" and rec.group in search_groups,
                                 kept))
        log(f"preprocessed {rec.case_id} ({i + 1}/{len(records)}) shape={list(lbl.shape)} split={split}")

    meta_out = {"channel_names": meta.channel_names, "labels": meta.labels, "num_classes": meta.num_classes,
                "normalization": schemes, "ct_statistics": {str(k): v for k, v in ct_stats.items()},
                "target_spacing": target, "dataset": cfg.model_dump(mode="json"), "split": split_cfg.model_dump(mode="json")}
    stored = [{**e.__dict__, "image": f"cases/{Path(e.image).name}", "label": f"cases/{Path(e.label).name}"}
              for e in entries]  # relative to the cache, so a study folder can be moved
    payload = {"version": INDEX_VERSION, "meta": meta_out, "cases": stored}
    text = json.dumps(payload, indent=1)
    index_path.write_text(text)
    (root / "index.json").write_text(text)
    return DatasetIndex(root, meta_out, _entries(root, stored))
