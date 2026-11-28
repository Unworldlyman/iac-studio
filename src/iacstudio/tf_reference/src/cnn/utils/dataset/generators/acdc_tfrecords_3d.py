import os
import random

import nibabel as nib
import numpy as np

from src.cnn.utils.dataset.consts import ACDC_DATA_TYPES, ACDC_LABEL_MODE, ACDC_LBL_DATA_TYPE, TRAIN, EVAL, TEST
from src.cnn.utils.dataset.generators.tfrecords_3d import TFRecordsGenerator3D
from src.cnn.utils.dataset.normalization import MultiChannelPerModality, ZScoreForeground
from src.cnn.utils.utils import SEED


class ACDCTFRecordsGenerator3D(TFRecordsGenerator3D):
    def __init__(self, data_path=None, label_mode='original', validation_part=0.2, shuffle=True, normalize=False,
                 test=True, test_part=0.2, normalizer=None, stratify=True, train_cases=None, eval_cases=None,
                 test_cases=None):
        for split_name, count in [('train', train_cases), ('eval', eval_cases), ('test', test_cases)]:
            if count is not None and count % 2:
                raise ValueError(f"ACDC patient-level splitting requires an even number of {split_name} cases.")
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
            train_cases=None if train_cases is None else train_cases // 2,
            eval_cases=None if eval_cases is None else eval_cases // 2,
            test_cases=None if test_cases is None else test_cases // 2,
        )
        self.images_path_pattern = os.path.join(self.data_path, "{0}{1}.nii.gz")
        self.label_mode = ACDC_LABEL_MODE[label_mode]
        self.num_classes = 4
        self.lbl_data_type = ACDC_LBL_DATA_TYPE
        self.data_types = ACDC_DATA_TYPES
        self.init_train_and_val_ids(seed=SEED)

    @staticmethod
    def _read_phase_number(config_filepath):
        values = {}
        with open(config_filepath, 'r') as file:
            for line in file:
                key, value = line.strip().split(': ')
                values[key] = value
        return values['ED'].zfill(2), values['ES'].zfill(2)

    def _patient_frames(self, patient_id: str):
        ed, es = self._read_phase_number(os.path.join(self.data_path, patient_id, 'Info.cfg'))
        return [
            os.path.join(patient_id, f"{patient_id}_frame{ed}"),
            os.path.join(patient_id, f"{patient_id}_frame{es}"),
        ]

    def list_all_cases(self, seed=SEED):
        ids = [p for p in os.listdir(self.data_path) if os.path.isdir(os.path.join(self.data_path, p))]
        ids.sort()
        if self.shuffle:
            random.Random(seed).shuffle(ids)
        return ids

    def scan_case_classes(self, sid: str) -> np.ndarray:
        pres = np.zeros(self.num_classes - 1, dtype=np.int32)
        for frame_id in self._patient_frames(sid):
            lbl = nib.load(self.images_path_pattern.format(frame_id, self.lbl_data_type)).get_fdata()
            for c in range(1, self.num_classes):
                if np.any(lbl == c):
                    pres[c - 1] = 1
        return pres

    def init_train_and_val_ids(self, seed=SEED):
        train_ids, eval_ids, test_ids = self._build_split(seed=seed)
        self.dataset = {
            TRAIN: [frame for patient in train_ids for frame in self._patient_frames(patient)],
            EVAL: [frame for patient in eval_ids for frame in self._patient_frames(patient)],
        }
        if self.test_ds:
            self.dataset[TEST] = [frame for patient in test_ids for frame in self._patient_frames(patient)]

    def process_labels(self, lbl: np.ndarray) -> np.ndarray:
        return lbl.astype(np.uint8)
