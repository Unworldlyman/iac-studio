import os
import random

import nibabel as nib
import numpy as np

from src.cnn.utils.dataset.consts import BRATS_DATA_TYPES, BRATS_LABEL_MODE, BRATS_LBL_DATA_TYPE
from src.cnn.utils.dataset.generators.tfrecords_3d import TFRecordsGenerator3D
from src.cnn.utils.dataset.normalization import MultiChannelPerModality, ZScoreForeground
from src.cnn.utils.utils import SEED


class BraTSTFRecordsGenerator3D(TFRecordsGenerator3D):
    def __init__(self, data_path=None, label_mode='original', validation_part=0.2, shuffle=True, normalize=False,
                 test=True, test_part=0.2, normalizer=None, stratify=True, train_cases=None, eval_cases=None,
                 test_cases=None):
        if not normalizer:
            normalizer = MultiChannelPerModality(ZScoreForeground(clipping=False, clamp=None))
        super().__init__(
            data_path=data_path,
            validation_part=validation_part,
            shuffle=shuffle,
            normalize=normalize,
            test=test,
            test_part=test_part,
            normalizer=normalizer,
            stratify=stratify,
            train_cases=train_cases,
            eval_cases=eval_cases,
            test_cases=test_cases,
        )
        self.images_path_pattern = os.path.join(self.data_path, "{0}/{0}-{1}.nii.gz")
        self.label_mode = BRATS_LABEL_MODE[label_mode]
        self.num_classes = 2 if len(self.label_mode) else 4
        self.lbl_data_type = BRATS_LBL_DATA_TYPE
        self.data_types = BRATS_DATA_TYPES
        self.init_train_and_val_ids(seed=SEED)

    def list_all_cases(self, seed=SEED):
        ids = []
        for d in sorted(os.listdir(self.data_path)):
            case_dir = os.path.join(self.data_path, d)
            if os.path.isdir(case_dir) and os.path.exists(self.images_path_pattern.format(d, self.lbl_data_type)):
                ids.append(d)
        if self.shuffle:
            random.Random(seed).shuffle(ids)
        return ids

    def scan_case_classes(self, sid: str) -> np.ndarray:
        seg = nib.load(self.images_path_pattern.format(sid, self.lbl_data_type)).get_fdata().astype(np.int16)
        seg[seg == 4] = 3
        if self.num_classes == 2:
            return np.array([1 if np.any(np.isin(seg, list(set(self.label_mode)))) else 0], dtype=np.int32)
        pres = np.zeros(self.num_classes - 1, dtype=np.int32)
        for c in range(1, self.num_classes):
            if np.any(seg == c):
                pres[c - 1] = 1
        return pres

    def process_labels(self, lbl: np.ndarray) -> np.ndarray:
        lbl = lbl.copy()
        lbl[lbl == 4] = 3
        if self.label_mode:
            keep = set(self.label_mode)
            lbl[np.isin(lbl, list(keep))] = 1
            lbl[lbl != 1] = 0
        return lbl.astype(np.uint8)
