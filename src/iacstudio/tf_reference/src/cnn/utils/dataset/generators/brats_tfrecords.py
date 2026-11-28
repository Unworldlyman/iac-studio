import os, random, numpy as np, nibabel as nib

from src.cnn.utils.utils import one_hot, SEED
from src.cnn.utils.dataset.consts import BRATS_DATA_TYPES, BRATS_LBL_DATA_TYPE, BRATS_LABEL_MODE, TRAIN, EVAL, TEST
from src.cnn.utils.dataset.normalization import MultiChannelPerModality, ZScoreForeground
from src.cnn.utils.dataset.generators.tfrecords import TFRecordsGenerator


class BraTSTFRecordsGenerator(TFRecordsGenerator):
    def __init__(self, data_path=None, label_mode='original', validation_part=0.2, shuffle=True, standardize=False,
                 normalize=False, crop=False, test=True, test_part=0.2, normalizer=None, stratify=True):
        if not normalizer:
            normalizer = MultiChannelPerModality(ZScoreForeground(clipping=False, clamp=None))
        super().__init__(data_path, validation_part, shuffle, standardize, normalize, crop, test, test_part, normalizer, stratify)
        self.images_path_pattern = os.path.join(self.data_path, "{0}/{0}-{1}.nii.gz")
        self.label_mode = BRATS_LABEL_MODE[label_mode]
        self.num_classes = 2 if len(self.label_mode) else 4
        self.lbl_data_type = BRATS_LBL_DATA_TYPE
        self.data_types = BRATS_DATA_TYPES

        self.is_slice_first = False
        self.is_not_specified_slice = False

        self.init_train_and_val_ids(
            stratify=stratify,
            seed=SEED
        )

    def scan_case_classes(self, sid: str) -> np.ndarray:
        seg = nib.load(self.images_path_pattern.format(sid, self.lbl_data_type)).get_fdata()
        seg = seg.astype(np.int16)
        seg[seg == 4] = 3

        if self.num_classes == 2:
            lm = set(self.label_mode)
            present = 1 if np.any(np.isin(seg, list(lm))) else 0
            return np.array([present], dtype=np.int32)

        pres = np.zeros(self.num_classes - 1, dtype=np.int32)
        for c in range(1, self.num_classes):
            if np.any(seg == c):
                pres[c - 1] = 1

        return pres

    def list_all_cases(self, seed=SEED):
        ids = []
        for d in sorted(os.listdir(self.data_path)):
            case_dir = os.path.join(self.data_path, d)
            if not os.path.isdir(case_dir):
                continue
            seg_path = self.images_path_pattern.format(d, self.lbl_data_type)
            if os.path.exists(seg_path):
                ids.append(d)
        if self.shuffle:
            rng = random.Random(seed)
            rng.shuffle(ids)
        return ids

    def init_train_and_val_ids(self, stratify=True, seed=SEED):
        train_ids, val_ids, test_ids = super().init_train_and_val_ids(seed=seed, stratify=stratify)
        self.dataset = {TRAIN: train_ids, EVAL: val_ids}
        if self.test_ds:
            self.dataset[TEST] = test_ids

    def process_labels(self, lbl_slices):
        _lt = self.label_mode
        lbl_slices[lbl_slices == 4] = 3
        if _lt:
            lbl_slices[np.isin(lbl_slices, _lt)] = 1
            lbl_slices[lbl_slices != 1] = 0
        return one_hot(lbl_slices, num_classes=self.num_classes)


def test():  # iacstudio: neutral example paths (upstream: the author's local data and output folders)
    brats = BraTSTFRecordsGenerator(
        data_path='/path/to/data/brats_2023/train/',
        validation_part=0.2,
        shuffle=True,
        standardize=False,
        normalize=True,
        crop=True
    )
    brats.generate_tfrecords('/path/to/tfrecords/brats_2023/tfrecords')


if __name__ == '__main__':
    test()
