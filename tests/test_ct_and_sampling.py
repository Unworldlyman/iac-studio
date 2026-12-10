"""Fixed CT statistics and class-balanced 3D foreground patches."""
import json

import numpy as np
import pytest

from iacstudio.config import DatasetConfig, SplitConfig
from iacstudio.data.preprocess import dataset_fingerprint, prepare_dataset
from iacstudio.data.samplers import crop_patch

STATS = {"lower": -310.0, "upper": 764.0, "mean": 92.0, "std": 138.0}


def test_class_balanced_crop_reaches_small_classes():
    label = np.zeros((8, 32, 32), np.uint8)
    label[:, :16] = 1
    label[4, 30, 30] = 2
    image = np.zeros((1, *label.shape), np.float32)

    def hits(balanced):
        rng = np.random.default_rng(0)
        return sum((crop_patch(image, label, (2, 4, 4), rng, 1.0, class_balanced=balanced)[1] == 2).any()
                   for _ in range(200))

    assert hits(False) < 10
    assert 70 < hits(True) < 130


def test_class_balanced_crop_without_foreground():
    label = np.zeros((4, 8, 8), np.uint8)
    image = np.zeros((1, *label.shape), np.float32)
    _, lbl = crop_patch(image, label, (2, 4, 4), np.random.default_rng(0), 1.0, class_balanced=True)
    assert lbl.shape == (2, 4, 4)


def test_fixed_ct_statistics_are_used(tmp_path):
    cfg = DatasetConfig(kind="synthetic", normalization="ct", synthetic_cases=6, ct_statistics=STATS)
    index = prepare_dataset(cfg, SplitConfig(), tmp_path, log=lambda *_: None)
    assert all(v == STATS for v in index.meta["ct_statistics"].values())
    assert json.loads((index.root / "index.json").read_text())["meta"]["ct_statistics"]


def test_fingerprint_depends_on_statistics_not_on_sampling():
    d = dict(kind="synthetic", dimensionality=3, patch_size=[8, 16, 16])
    base = dataset_fingerprint(DatasetConfig(**d))
    assert dataset_fingerprint(DatasetConfig(**d, foreground_probability_3d=0.75, class_balanced_foreground=True)) == base
    assert dataset_fingerprint(DatasetConfig(**d, ct_statistics=STATS)) != base


@pytest.mark.parametrize("bad", [{"lower": 0.0}, {**STATS, "std": 0.0}, {**STATS, "lower": 900.0}])
def test_invalid_ct_statistics(bad):
    with pytest.raises(ValueError):
        DatasetConfig(ct_statistics=bad)


def test_class_balanced_is_3d_only():
    with pytest.raises(ValueError):
        DatasetConfig(class_balanced_foreground=True)
