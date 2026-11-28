import os, random, numpy as np, nibabel as nib

from src.cnn.utils.utils import one_hot, SEED
from src.cnn.utils.dataset.consts import AMOS_DATA_TYPES, AMOS_LBL_DATA_TYPE, AMOS_LABEL_MODE, TRAIN, EVAL, TEST
from src.cnn.utils.dataset.ct_stats import scan_and_save_ct_stats
from src.cnn.utils.dataset.normalization import CTGlobalClipZScore
from src.cnn.utils.dataset.generators.tfrecords import TFRecordsGenerator


class AMOSTFRecordsGenerator(TFRecordsGenerator):
    def __init__(self, data_path=None, label_mode='original', validation_part=0.2, shuffle=True, standardize=False,
                 normalize=False, crop=False, test=True, test_part=0.2, normalizer=None, stratify=True):
        super().__init__(data_path, validation_part, shuffle, standardize, normalize, crop, test, test_part, normalizer, stratify)
        self.images_path_pattern = os.path.join(self.data_path, "{1}{0}.nii.gz")
        self.label_mode = AMOS_LABEL_MODE[label_mode]
        self.num_classes = 17
        self.lbl_data_type = AMOS_LBL_DATA_TYPE
        self.data_types = AMOS_DATA_TYPES
        self.is_not_specified_slice = True

        self.init_train_and_val_ids(
            stratify=stratify,
            seed=SEED
        )
        if not self.normalizer:
            try:
                stats = TFRecordsGenerator.load_stats(os.path.join(self.data_path, 'stats.json'))
            except FileNotFoundError:
                scan_and_save_ct_stats(
                    train_ids=self.dataset[TRAIN],
                    images_path_pattern=self.images_path_pattern,
                    label_suffix=self.lbl_data_type,
                    image_suffixes=self.data_types,
                    out_json=os.path.join(self.data_path, 'stats.json'),
                    percentile_low=0.5,
                    percentile_high=99.5,
                    sample_per_study=200_000,
                    seed=SEED,
                    slice_first=self.is_slice_first,
                    not_specified_slice=self.is_not_specified_slice
                )
                stats = TFRecordsGenerator.load_stats(os.path.join(self.data_path, 'stats.json'))
            self.normalizer = CTGlobalClipZScore(**stats)

    def scan_case_classes(self, sid: str) -> np.ndarray:
        lbl_path = self.images_path_pattern.format(sid, self.lbl_data_type)
        lbl = nib.load(lbl_path).get_fdata()

        if self.is_slice_first:
            lbl = np.moveaxis(lbl, 0, -1)
        elif self.is_not_specified_slice:
            lbl = np.moveaxis(lbl, np.argmin(lbl.shape), -1)

        lbl_idx = lbl if lbl.ndim == 3 else np.argmax(lbl, axis=-1)

        pres = np.zeros(self.num_classes - 1, dtype=np.int32)
        for c in range(1, self.num_classes):
            if np.any(lbl_idx == c):
                pres[c - 1] = 1
        return pres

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
            rng = random.Random(seed)
            rng.shuffle(ids)
        return ids

    def init_train_and_val_ids(self, stratify=True, seed=SEED):
        train_ids, val_ids, test_ids = super().init_train_and_val_ids(seed=seed, stratify=stratify)
        self.dataset = {TRAIN: train_ids, EVAL: val_ids}
        if self.test_ds:
            self.dataset[TEST] = test_ids

    def process_labels(self, lbl_slices):
        return one_hot(lbl_slices, num_classes=self.num_classes)


def test():  # iacstudio: neutral example paths (upstream: the author's local data and output folders)
    amos = AMOSTFRecordsGenerator(
        data_path='/path/to/data/amos_2022/train/',
        validation_part=0.2,
        shuffle=True,
        standardize=False,
        normalize=True,
        crop=True
    )
    amos.generate_tfrecords('/path/to/tfrecords/amos_2022/tfrecords')


if __name__ == '__main__':
    test()