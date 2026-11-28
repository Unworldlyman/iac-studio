import numpy as np
import torch

from iacstudio.data.samplers import SliceDataset


class _Case:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.img = rng.normal(size=(1, 6, 96, 96)).astype(np.float32)
        self.lbl = np.zeros((6, 96, 96), np.uint8)
        self.lbl[:, 20:40, 50:80] = 1
        self.shape = self.lbl.shape

    def load(self, mmap=False):
        return self.img, self.lbl


def _epoch(ds):
    return torch.stack([ds[i][0] for i in range(len(ds))])


def test_fixed_crop_repeats_the_same_patch_every_epoch():
    cases = [_Case(0), _Case(1)]
    fixed = SliceDataset(cases, (64, 64), fixed_crop=True)
    assert torch.equal(_epoch(fixed), _epoch(fixed))
    random = SliceDataset(cases, (64, 64), fixed_crop=False)
    assert not torch.equal(_epoch(random), _epoch(random))
    img, lbl = fixed[0]
    assert img.shape == (1, 64, 64) and int(lbl.sum()) == 20 * 30  # the whole object lies inside the patch
