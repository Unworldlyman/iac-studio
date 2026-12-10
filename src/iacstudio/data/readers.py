"""Readers for public medical segmentation benchmarks and nnU-Net folder formats.

Every reader lists :class:`CaseRecord` objects and loads a case as ``(image [C, Z, Y, X] float32,
label [Z, Y, X] uint8, spacing (z, y, x))``. ``Z`` is the slice axis used by 2D models.
"""

from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class CaseRecord:
    case_id: str
    group: str  # patient identifier used for patient-level splits
    images: list[str]
    label: str | None
    extra: dict = field(default_factory=dict)


@dataclass
class DatasetMeta:
    channel_names: list[str]
    labels: dict[str, int]
    default_normalization: list[str]  # per channel: "zscore" | "ct" | "none"
    preprocessed: bool = False

    @property
    def num_classes(self) -> int:
        return max(self.labels.values()) + 1


# ----------------------------------------------------------------------------------------- NIfTI io
def _choose_slice_axis(shape, zooms, override) -> int:
    if override not in (None, "auto"):
        return int(override)
    zooms = np.asarray(zooms[:3], dtype=float)
    if zooms.max() > 1.1 * zooms.min():
        return int(np.argmax(zooms))
    return int(np.argmin(shape[:3]))


def load_nifti(path: str, slice_axis="auto") -> tuple[np.ndarray, tuple[float, float, float], int]:
    """Load a NIfTI volume as ``[Z, Y, X]`` (or ``[C, Z, Y, X]`` for 4D files) plus spacing."""
    import nibabel as nib

    img = nib.load(path)
    arr = np.asanyarray(img.dataobj).astype(np.float32)
    zooms = img.header.get_zooms()
    axis = _choose_slice_axis(arr.shape, zooms, slice_axis)
    order = [axis] + [a for a in range(3) if a != axis]
    spacing = tuple(float(zooms[a]) for a in order)
    if arr.ndim == 4:
        arr = np.moveaxis(arr, 3, 0)
        arr = np.transpose(arr, [0] + [a + 1 for a in order])
    else:
        arr = np.transpose(arr, order)
    return np.ascontiguousarray(arr), spacing, axis


def _load_channels(paths: list[str], slice_axis) -> tuple[np.ndarray, tuple, int]:
    chans, spacing, axis = [], None, None
    for p in paths:
        arr, sp, ax = load_nifti(p, slice_axis)
        if axis is None:
            axis, spacing = ax, sp
        chans.extend(arr if arr.ndim == 4 else [arr])
    return np.stack(chans).astype(np.float32), spacing, axis


def load_raw_case(record: CaseRecord, slice_axis="auto") -> tuple[np.ndarray, np.ndarray, tuple]:
    image, spacing, axis = _load_channels(record.images, slice_axis)
    if record.label is None:
        label = np.zeros(image.shape[1:], dtype=np.uint8)
    else:
        label, _, _ = load_nifti(record.label, axis)
        label = np.rint(label).astype(np.uint8)
    if label.shape != image.shape[1:]:
        raise ValueError(f"{record.case_id}: image {image.shape} and label {label.shape} shapes differ")
    return image, label, spacing


# ----------------------------------------------------------------------------------------- readers
def _ending(path: Path) -> str:
    return ".nii.gz" if path.name.endswith(".nii.gz") else path.suffix


def read_nnunet_raw(root: Path, group_regex: str | None = None) -> tuple[list[CaseRecord], DatasetMeta]:
    ds = json.loads((root / "dataset.json").read_text())
    channels = ds.get("channel_names", ds.get("modality"))
    channel_names = [channels[k] for k in sorted(channels, key=int)]
    ending = ds.get("file_ending", ".nii.gz")
    labels = {str(k): int(v) for k, v in ds["labels"].items()} if not any(
        isinstance(v, (list, tuple)) for v in ds["labels"].values()) else None
    if labels is None:
        raise NotImplementedError("Region-based dataset.json labels are not supported.")
    records = []
    for lbl in sorted((root / "labelsTr").glob(f"*{ending}")):
        case = lbl.name[: -len(ending)]
        imgs = [str(root / "imagesTr" / f"{case}_{i:04d}{ending}") for i in range(len(channel_names))]
        group = re.match(group_regex, case).group(0) if group_regex else case
        records.append(CaseRecord(case, group, imgs, str(lbl)))
    norm = ["ct" if c.upper() == "CT" else "zscore" for c in channel_names]
    return records, DatasetMeta(channel_names, labels, norm)


def read_acdc(root: Path) -> tuple[list[CaseRecord], DatasetMeta]:
    patients = sorted({p for p in root.rglob("patient*") if p.is_dir() and (p / "Info.cfg").exists()})
    records = []
    for pdir in patients:
        info = dict(line.strip().split(": ", 1) for line in (pdir / "Info.cfg").read_text().splitlines() if ": " in line)
        for phase in ("ED", "ES"):
            frame = f"{pdir.name}_frame{int(info[phase]):02d}"
            img, gt = pdir / f"{frame}.nii.gz", pdir / f"{frame}_gt.nii.gz"
            if img.exists() and gt.exists():
                records.append(CaseRecord(f"{pdir.name}_{phase}", pdir.name, [str(img)], str(gt), {"phase": phase}))
    labels = {"background": 0, "RV": 1, "MLV": 2, "LVC": 3}
    return records, DatasetMeta(["cineMRI"], labels, ["zscore"])


def read_brats2023(root: Path, modalities: list[str] | None = None) -> tuple[list[CaseRecord], DatasetMeta]:
    modalities = modalities or ["t2f", "t1c"]
    records = []
    for cdir in sorted(p for p in root.iterdir() if p.is_dir()):
        seg = cdir / f"{cdir.name}-seg.nii.gz"
        imgs = [cdir / f"{cdir.name}-{m}.nii.gz" for m in modalities]
        if seg.exists() and all(i.exists() for i in imgs):
            group = re.sub(r"-\d{3}$", "", cdir.name)  # BraTS-GLI-00000-000 -> BraTS-GLI-00000
            records.append(CaseRecord(cdir.name, group, [str(i) for i in imgs], str(seg)))
    labels = {"background": 0, "NCR": 1, "ED": 2, "ET": 3}
    return records, DatasetMeta(modalities, labels, ["zscore"] * len(modalities))


def read_kits23(root: Path) -> tuple[list[CaseRecord], DatasetMeta]:
    records = []
    for cdir in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("case_")):
        img, seg = cdir / "imaging.nii.gz", cdir / "segmentation.nii.gz"
        if img.exists() and seg.exists():
            records.append(CaseRecord(cdir.name, cdir.name, [str(img)], str(seg)))
    labels = {"background": 0, "kidney": 1, "tumor": 2, "cyst": 3}
    return records, DatasetMeta(["CT"], labels, ["ct"])


def read_amos22(root: Path, case_filter: str | None = None) -> tuple[list[CaseRecord], DatasetMeta]:
    records = []
    for img_dir, lbl_dir in (("imagesTr", "labelsTr"), ("imagesVa", "labelsVa")):
        for lbl in sorted((root / lbl_dir).glob("*.nii.gz")) if (root / lbl_dir).exists() else []:
            img = root / img_dir / lbl.name
            case = lbl.name[: -len(".nii.gz")]
            if img.exists() and (case_filter is None or re.search(case_filter, case)):
                records.append(CaseRecord(case, case, [str(img)], str(lbl)))
    labels = {"background": 0}
    ds_path = root / "dataset.json"
    if ds_path.exists():
        ds = json.loads(ds_path.read_text())
        raw = ds.get("labels", {})
        # AMOS dataset.json maps "index" -> "name"
        labels = {str(v): int(k) for k, v in raw.items()} if all(str(k).isdigit() for k in raw) else {k: int(v) for k, v in raw.items()}
    if len(labels) <= 1:
        labels = {"background": 0, **{f"organ_{i}": i for i in range(1, 16)}}
    return records, DatasetMeta(["CT"], labels, ["ct"])


def _group(case: str, group_regex: str | None) -> str:
    """Patient id of a case: the match of group_regex, or the case id itself."""
    m = re.match(group_regex, case) if group_regex else None
    return m.group(0) if m else case


def read_nnunet_preprocessed(root: Path, plans_identifier: str = "nnUNetPlans", configuration: str = "2d",
                             group_regex: str | None = None) -> tuple[list[CaseRecord], DatasetMeta]:
    folder = root / f"{plans_identifier}_{configuration}"
    if not folder.exists():
        raise FileNotFoundError(f"{folder} does not exist")
    ds = json.loads((root / "dataset.json").read_text())
    channels = ds.get("channel_names", ds.get("modality"))
    channel_names = [channels[k] for k in sorted(channels, key=int)]
    labels = {str(k): int(v) for k, v in ds["labels"].items()}
    records = []
    for f in sorted(folder.glob("*.npz")) or []:
        records.append(CaseRecord(f.stem, _group(f.stem, group_regex), [str(f)], None, {"format": "npz"}))
    if not records:
        for f in sorted(folder.glob("*.b2nd")):
            if f.name.endswith("_seg.b2nd"):
                continue
            records.append(CaseRecord(f.stem, _group(f.stem, group_regex), [str(f)], str(f.with_name(f.stem + "_seg.b2nd")),
                                      {"format": "b2nd"}))
    return records, DatasetMeta(channel_names, labels, ["none"] * len(channel_names), preprocessed=True)


def load_preprocessed_case(record: CaseRecord) -> tuple[np.ndarray, np.ndarray, tuple]:
    path = Path(record.images[0])
    props_path = path.with_suffix(".pkl")
    spacing = (1.0, 1.0, 1.0)
    if props_path.exists():
        with open(props_path, "rb") as fh:
            props = pickle.load(fh)
        spacing = tuple(float(s) for s in props.get("spacing", spacing))
    if record.extra.get("format") == "npz":
        with np.load(path) as d:
            data, seg = d["data"], d["seg"]
    else:
        try:
            import blosc2
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Reading .b2nd nnU-Net files requires `pip install blosc2`") from exc
        data = blosc2.open(urlpath=str(path), mode="r")[:]
        seg = blosc2.open(urlpath=record.label, mode="r")[:]
    seg = np.asarray(seg)[0]
    seg = np.where(seg < 0, 0, seg).astype(np.uint8)
    return np.asarray(data, dtype=np.float32), seg, spacing


def nnunet_fold_split(root: Path, fold: int) -> tuple[list[str], list[str]] | None:
    path = root / "splits_final.json"
    if not path.exists():
        return None
    splits = json.loads(path.read_text())
    return list(splits[fold]["train"]), list(splits[fold]["val"])
