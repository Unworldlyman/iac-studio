import os, random, numpy as np, nibabel as nib

from src.cnn.utils.utils import one_hot, SEED
from src.cnn.utils.dataset.consts import ACDC_DATA_TYPES, ACDC_LBL_DATA_TYPE, ACDC_LABEL_MODE, TRAIN, EVAL, TEST
from src.cnn.utils.dataset.normalization import ZScoreForeground, MultiChannelPerModality
from src.cnn.utils.dataset.generators.tfrecords import TFRecordsGenerator


class ACDCTFRecordsGenerator(TFRecordsGenerator):
    def __init__(self, data_path=None, label_mode='original', validation_part=0.2, shuffle=True, standardize=False,
                 normalize=False, crop=False, test=True, test_part=0.2, normalizer=None, stratify=True):
        if not normalizer:
            normalizer = MultiChannelPerModality(ZScoreForeground(clipping=False, clamp=None))
        super().__init__(data_path, validation_part, shuffle, standardize, normalize, crop, test, test_part, normalizer, stratify)
        self.images_path_pattern = os.path.join(self.data_path, "{0}{1}.nii.gz")
        self.label_mode = ACDC_LABEL_MODE[label_mode]
        self.num_classes = 4
        self.lbl_data_type = ACDC_LBL_DATA_TYPE
        self.data_types = ACDC_DATA_TYPES

        self.init_train_and_val_ids(
            stratify=stratify,
            seed=SEED
        )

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

    def scan_case_classes(self, sid: str) -> np.ndarray:
        pres = np.zeros(self.num_classes - 1, dtype=np.int32)
        for _sid in self._patient_frames(sid):
            try:
                lbl = nib.load(self.images_path_pattern.format(_sid, self.lbl_data_type)).get_fdata()
            except Exception:
                continue
            if self.is_slice_first:
                lbl = np.moveaxis(lbl, 0, -1)
            elif self.is_not_specified_slice:
                lbl = np.moveaxis(lbl, np.argmin(lbl.shape), -1)
            lbl_idx = lbl if lbl.ndim == 3 else np.argmax(lbl, axis=-1)
            for c in range(1, self.num_classes):  # pomijamy tło
                if np.any(lbl_idx == c):
                    pres[c - 1] = 1
        return pres

    def list_all_cases(self, seed=SEED):
        ids = [p for p in os.listdir(self.data_path) if os.path.isdir(os.path.join(self.data_path, p))]
        ids.sort()
        if self.shuffle:
            rnd = random.Random(seed)
            rnd.shuffle(ids)
        return ids

    def init_train_and_val_ids(self, stratify=True, seed=SEED):
        train_ids, val_ids, test_ids = super().init_train_and_val_ids(seed=seed, stratify=stratify)
        self.dataset = {
            TRAIN: [sid for p in train_ids for sid in self._patient_frames(p)],
            EVAL: [sid for p in val_ids for sid in self._patient_frames(p)],
        }
        if self.test_ds:
            self.dataset[TEST] = [sid for p in test_ids for sid in self._patient_frames(p)]

    def process_labels(self, lbl_slices):
        return one_hot(lbl_slices, num_classes=self.num_classes)


def test():  # iacstudio: neutral example paths (upstream: the author's local data and output folders)
    acdc = ACDCTFRecordsGenerator(
        data_path='/path/to/data/acdc_2017/train/',
        validation_part=0.2,
        shuffle=True,
        standardize=False,
        normalize=True,
        crop=True
    )
    acdc.generate_tfrecords('/path/to/tfrecords/acdc_2017/tfrecords')

if __name__ == '__main__':
    test()
