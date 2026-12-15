"""Oxford-IIIT Pet (Parkhi et al. 2012, CC BY-SA 4.0) -> nnU-Net raw layout readable by IAC Studio.
Each photo becomes a 2D case: three NIfTI channels (R, G, B; shape H x W x 1, slice axis 2), resized to SIZE x SIZE
(bilinear; trimap nearest). Label: 0 background, 1 pet (trimap 1 = pet, 3 = border counted as pet, 2 = background).
Split file: official test list as test; official trainval split 80/20 into train/val (rng 0).
usage: python convert_pets.py SRC_DIR OUT_DIR [SIZE]"""
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

src, out = Path(sys.argv[1]), Path(sys.argv[2])
size = int(sys.argv[3]) if len(sys.argv) > 3 else 160
(out / "imagesTr").mkdir(parents=True, exist_ok=True)
(out / "labelsTr").mkdir(parents=True, exist_ok=True)


def ids(name):
    return [line.split()[0] for line in (src / "annotations" / name).read_text().splitlines() if line.strip()]


trainval, test = ids("trainval.txt"), ids("test.txt")
done = []
for case in trainval + test:
    img = Image.open(src / "images" / f"{case}.jpg").convert("RGB").resize((size, size), Image.BILINEAR)
    tri = np.asarray(Image.open(src / "annotations" / "trimaps" / f"{case}.png").resize((size, size), Image.NEAREST))
    lbl = np.isin(tri, (1, 3)).astype(np.uint8)
    a = np.asarray(img)
    for c in range(3):
        nib.save(nib.Nifti1Image(a[:, :, c, None].astype(np.uint8), np.eye(4)), out / "imagesTr" / f"{case}_{c:04d}.nii.gz")
    nib.save(nib.Nifti1Image(lbl[:, :, None], np.eye(4)), out / "labelsTr" / f"{case}.nii.gz")
    done.append(case)
json.dump({"channel_names": {"0": "R", "1": "G", "2": "B"}, "labels": {"background": 0, "pet": 1},
           "numTraining": len(done), "file_ending": ".nii.gz", "name": "OxfordIIITPet",
           "licence": "CC BY-SA 4.0", "reference": "Parkhi et al., Cats and dogs, CVPR 2012"},
          open(out / "dataset.json", "w"), indent=1)
rng = np.random.default_rng(0)
tv = list(rng.permutation(trainval))
n_val = len(tv) // 5
json.dump({"train": sorted(tv[n_val:]), "val": sorted(tv[:n_val]), "test": sorted(test)}, open(out / "split.json", "w"))
print(len(done), "cases;", len(tv) - n_val, "train", n_val, "val", len(test), "test")
