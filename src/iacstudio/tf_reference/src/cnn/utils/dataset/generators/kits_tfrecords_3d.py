import os
import random

import nibabel as nib
import numpy as np

from src.cnn.utils.dataset.consts import KITS_DATA_TYPES, KITS_LABEL_MODE, KITS_LBL_DATA_TYPE, TRAIN
from src.cnn.utils.dataset.ct_stats import scan_and_save_ct_stats
from src.cnn.utils.dataset.generators.tfrecords import TFRecordsGenerator
from src.cnn.utils.dataset.generators.tfrecords_3d import TFRecordsGenerator3D
from src.cnn.utils.dataset.normalization import CTGlobalClipZScore
from src.cnn.utils.utils import SEED


class KiTSTFRecordsGenerator3D(TFRecordsGenerator3D):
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
        self.images_path_pattern = os.path.join(self.data_path, "{0}/{1}.nii.gz")
        self.label_mode = KITS_LABEL_MODE[label_mode]
        self.num_classes = 4
        self.lbl_data_type = KITS_LBL_DATA_TYPE
        self.data_types = KITS_DATA_TYPES
        self.is_slice_first = True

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
        for d in sorted(os.listdir(self.data_path)):
            p = os.path.join(self.data_path, d)
            if os.path.isdir(p):
                img_path = self.images_path_pattern.format(d, self.data_types[0])
                seg_path = self.images_path_pattern.format(d, self.lbl_data_type)
                if os.path.exists(img_path) and os.path.exists(seg_path):
                    ids.append(d)
        if self.shuffle:
            random.Random(seed).shuffle(ids)
        return ids

    def scan_case_classes(self, sid: str) -> np.ndarray:
        seg = nib.load(self.images_path_pattern.format(sid, self.lbl_data_type)).get_fdata().astype(np.int16)
        pres = np.zeros(self.num_classes - 1, dtype=np.int32)
        for c in range(1, self.num_classes):
            if np.any(seg == c):
                pres[c - 1] = 1
        return pres

    def process_labels(self, lbl: np.ndarray) -> np.ndarray:
        return lbl.astype(np.uint8)
