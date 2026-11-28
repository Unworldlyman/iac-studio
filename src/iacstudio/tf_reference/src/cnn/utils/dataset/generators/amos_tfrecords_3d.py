import os
import random

import nibabel as nib
import numpy as np

from src.cnn.utils.dataset.consts import AMOS_DATA_TYPES, AMOS_LABEL_MODE, AMOS_LBL_DATA_TYPE, TRAIN, EVAL, TEST
from src.cnn.utils.dataset.ct_stats import scan_and_save_ct_stats
from src.cnn.utils.dataset.generators.tfrecords import TFRecordsGenerator
from src.cnn.utils.dataset.generators.tfrecords_3d import TFRecordsGenerator3D
from src.cnn.utils.dataset.normalization import CTGlobalClipZScore
from src.cnn.utils.utils import SEED


class AMOSTFRecordsGenerator3D(TFRecordsGenerator3D):
    def __init__(self, data_path=None, label_mode='original', validation_part=0.2, shuffle=True, normalize=False,
                 test=True, test_part=0.2, normalizer=None, stratify=True, train_cases=None, eval_cases=None,
                 test_cases=None):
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
        self.images_path_pattern = os.path.join(self.data_path, "{1}{0}.nii.gz")
        self.label_mode = AMOS_LABEL_MODE[label_mode]
        self.num_classes = 17
        self.lbl_data_type = AMOS_LBL_DATA_TYPE
        self.data_types = AMOS_DATA_TYPES
        self.is_not_specified_slice = True

        self.init_train_and_val_ids(seed=SEED)
        if not self.normalizer:
            stats_path = os.path.join(self.data_path, 'stats_3d.json')
            try:
                stats = TFRecordsGenerator.load_stats(stats_path)
            except FileNotFoundError:
                scan_and_save_ct_stats(
                    train_ids=self.dataset[TRAIN],
                    images_path_pattern=self.images_path_pattern,
                    label_suffix=self.lbl_data_type,
                    image_suffixes=self.data_types,
                    out_json=stats_path,
                    percentile_low=0.5,
                    percentile_high=99.5,
                    sample_per_study=200_000,
                    seed=SEED,
                    slice_first=self.is_slice_first,
                    not_specified_slice=self.is_not_specified_slice,
                )
                stats = TFRecordsGenerator.load_stats(stats_path)
            self.normalizer = CTGlobalClipZScore(**stats)

    def list_all_cases(self, seed=SEED):
        ids = []
        p_tr = os.path.join(self.data_path, 'imagesTr')
        p_va = os.path.join(self.data_path, 'imagesVa')
        if os.path.isdir(p_tr):
            ids += [os.path.join('Tr', f[:-7]) for f in os.listdir(p_tr) if f.endswith('.nii.gz')]
        if os.path.isdir(p_va):
            ids += [os.path.join('Va', f[:-7]) for f in os.listdir(p_va) if f.endswith('.nii.gz')]
        ids.sort()
        if self.shuffle:
            random.Random(seed).shuffle(ids)
        return ids

    def scan_case_classes(self, sid: str) -> np.ndarray:
        lbl = nib.load(self.images_path_pattern.format(sid, self.lbl_data_type)).get_fdata()
        lbl = self._maybe_move_slice_axis(lbl, self.is_slice_first, self.is_not_specified_slice)
        pres = np.zeros(self.num_classes - 1, dtype=np.int32)
        for c in range(1, self.num_classes):
            if np.any(lbl == c):
                pres[c - 1] = 1
        return pres

    def process_labels(self, lbl: np.ndarray) -> np.ndarray:
        return lbl.astype(np.uint8)
