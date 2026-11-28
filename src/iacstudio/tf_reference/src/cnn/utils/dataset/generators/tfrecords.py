import os, abc, json, random, nibabel as nib, numpy as np, tensorflow as tf, src.cnn.utils.tf_utils as tf_utils

from collections import  defaultdict

from src.cnn.utils.utils import SEED
from src.cnn.utils.progress_bar import SimpleProgressBar
from src.cnn.utils.dataset.consts import (TFRECORDS_PATH, DATA_PATH, TRAIN, EVAL, TEST, CROP_SIZE, TFRecordFields,
                                          SLICE_KEEP_BG)


class TFRecordsGenerator:
    def __init__(self, data_path=None, validation_part=0.2, shuffle=True, standardize=False, normalize=False,
                 crop=False, test=True, test_part=0., normalizer=None, stratify=True):
        self.bbox_dict = None
        self.standardize_dict = None
        self.normalize = normalize
        self.standardize = standardize
        self.data_path = data_path or DATA_PATH
        self.validation_part = validation_part
        self.crop = crop
        self.shuffle = shuffle
        self.is_slice_first = False
        self.label_mode = None
        self.images_path_pattern = None
        self.num_classes = None
        self.lbl_data_type = None
        self.data_types = None
        self.min_dt_value = None
        self.max_dt_value = None
        self.is_not_specified_slice = None
        self.test_ds = test
        self.test_part = test_part
        self.normalizer = normalizer
        self.dataset = None
        self.stratify = stratify

    @staticmethod
    def create_tf_example(img, mask, filename, num_classes, idx):
        height, width, channels = img.shape[0], img.shape[1], img.shape[2]
        features = {
            TFRecordFields.height:
                tf_utils.int64_feature(height),
            TFRecordFields.width:
                tf_utils.int64_feature(width),
            TFRecordFields.channels:
                tf_utils.int64_feature(channels),
            TFRecordFields.classes:
                tf_utils.int64_feature(num_classes),
            TFRecordFields.source_id:
                tf_utils.bytes_feature(str(str(filename) + "_" + str(idx)).encode('utf8')),
            TFRecordFields.filename:
                tf_utils.bytes_feature(str(filename).encode('utf8')),
            TFRecordFields.image:
                tf_utils.bytes_feature(img.tobytes()),
            TFRecordFields.label:
                tf_utils.bytes_feature(mask.tobytes())
        }
        example = tf.train.Example(features=tf.train.Features(feature=features))
        return example

    @staticmethod
    def load_stats(stats_path):
        if not os.path.exists(stats_path):
            raise FileNotFoundError(f"Stats file not found at {stats_path}")
        with open(stats_path, 'r') as f: return json.load(f)

    @staticmethod
    def get_crop_params(lbl):
        coords = np.column_stack(np.where(lbl > 0))
        x_min, y_min = coords.min(axis=0)
        x_max, y_max = coords.max(axis=0)
        x_center = (x_min + x_max) // 2
        y_center = (y_min + y_max) // 2
        x_start = max(x_center - CROP_SIZE // 2, 0)
        y_start = max(y_center - CROP_SIZE // 2, 0)
        x_end = x_start + CROP_SIZE
        y_end = y_start + CROP_SIZE

        if x_end > lbl.shape[0]:
            x_end = lbl.shape[0]
            x_start = x_end - 128
        if y_end > lbl.shape[1]:
            y_end = lbl.shape[1]
            y_start = y_end - 128

        return int(x_start), int(x_end), int(y_start), int(y_end)

    @staticmethod
    def iterative_split(ids, labels, val_frac, test_frac, seed=SEED):
        labels = np.asarray(labels, dtype=np.int64)
        if labels.ndim == 1:
            labels = labels[:, None]

        n = len(ids)
        n_val = int(round(n * val_frac))
        n_tst = int(round(n * test_frac))

        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        ids = [ids[i] for i in perm]
        labels = labels[perm]

        all_idx = list(range(n))
        split = defaultdict(list)

        def fill(name, target_size):
            nonlocal all_idx
            if target_size <= 0:
                return
            cls_total = labels.sum(0).astype(np.float64)
            cls_total[cls_total <= 0] = 1e-9
            have = np.zeros_like(cls_total)

            while len(split[name]) < target_size and all_idx:
                need = np.maximum(0.0, cls_total - have)
                best_i = max(all_idx, key=lambda i: float(np.dot(labels[i], need)))
                split[name].append(ids[best_i])
                have += labels[best_i]
                all_idx.remove(best_i)

        fill(TEST, n_tst)
        fill(EVAL, n_val)
        split[TRAIN] = [ids[i] for i in all_idx]
        return split[TRAIN], split[EVAL], split.get(TEST, [])

    @abc.abstractmethod
    def process_labels(self, lbl_slices):
        pass

    @abc.abstractmethod
    def list_all_cases(self, seed=SEED):
        pass

    @abc.abstractmethod
    def scan_case_classes(self, sid: str) -> np.ndarray:
        pass

    @abc.abstractmethod
    def init_train_and_val_ids(self, seed=SEED, stratify=True):
        cases = self.list_all_cases()

        if not stratify:
            n = len(cases)
            n_val = int(round(n * self.validation_part))
            n_tst = int(round(n * self.test_part)) if self.test_ds else 0
            train_ids = cases[: n - (n_val + n_tst)]
            val_ids = cases[n - (n_val + n_tst): n - n_tst]
            test_ids = cases[n - n_tst:] if self.test_ds else []
        else:
            ids, labrows = [], []
            for sid in cases:
                try:
                    labrows.append(self.scan_case_classes(sid))
                    ids.append(sid)
                except Exception:
                    continue
            if not labrows:
                raise RuntimeError("No labels for stratification – run with stratify=False or check paths.")

            labels = np.stack(labrows, axis=0)
            train_ids, val_ids, test_ids = self.iterative_split(
                ids=ids,
                labels=labels,
                val_frac=self.validation_part,
                test_frac=self.test_part if self.test_ds else 0.0,
                seed=seed
            )

        return train_ids, val_ids, test_ids

    def _write_studies(self, key, studies, result_path, name):
        idx = 0
        prog = SimpleProgressBar(name=name, total=len(studies))
        filename = os.path.join(result_path, key + '.tfrecords')
        options = tf.io.TFRecordOptions(compression_type="GZIP")
        writer = tf.io.TFRecordWriter(filename, options=options)
        for study_id in studies:
            _x, _y = self.get_study(study_id)
            if _x is not None:
                for slice_id in range(_x.shape[2]):
                    # present = (_y[:, :, slice_id, :].sum(axis=(0, 1)) > 0)
                    present = (_y[:, :, slice_id, 1:].sum(axis=(0, 1)) > 0)
                    if not np.any(present) and random.random() > SLICE_KEEP_BG:
                        continue
                    example = TFRecordsGenerator.create_tf_example(
                        img=_x[:, :, slice_id, :],
                        mask=_y[:, :, slice_id, :],
                        filename=study_id,
                        num_classes=self.num_classes,
                        idx=idx
                    )
                    writer.write(example.SerializeToString())
                    idx += 1
            prog.next()
        prog.end()

    def normalize_img(self, img):
        return img.astype(np.float32) if self.normalizer is None else self.normalizer(img)

    def get_study(self, study_id):
        lbl = nib.load(filename=self.images_path_pattern.format(study_id, self.lbl_data_type)).get_fdata(dtype=np.float32)
        if self.is_slice_first:
            lbl = np.moveaxis(lbl, 0, -1)
        elif self.is_not_specified_slice:
            lbl = np.moveaxis(lbl, np.argmin(lbl.shape), -1)

        img = []
        for dt in self.data_types:
            tmp = nib.load(filename=self.images_path_pattern.format(study_id, dt)).get_fdata(dtype=np.float32)
            if self.is_slice_first:
                tmp = np.moveaxis(tmp, 0, -1)
            elif self.is_not_specified_slice:
                tmp = np.moveaxis(tmp, np.argmin(tmp.shape), -1)

            if self.normalize:
                tmp = self.normalize_img(tmp)
            img.append(tmp)
        img = np.array(np.stack(img, axis=-1), dtype=np.float32).astype(np.float16)

        img_slices, lbl_slices = [], []
        for i in range(lbl.shape[2]):
            img_slice = img[:, :, i, :]
            lbl_slice = lbl[:, :, i]
            img_slices.append(img_slice)
            lbl_slices.append(lbl_slice)

        if len(img_slices) > 0:
            img = np.array(np.stack(img_slices, axis=2), dtype=np.float32).astype(np.float16)
            lbl = self.process_labels(np.array(np.stack(lbl_slices, axis=-1), dtype=np.uint8))
            return img, lbl
        else:
            return None, None

    def generate_tfrecords(self, result_path=TFRECORDS_PATH):
        os.makedirs(result_path, exist_ok=True)
        for key, studies in self.dataset.items():
            self._write_studies(key, studies, result_path, key.upper())
            if key == TRAIN:
                random.shuffle(studies)
                num_studies = len(studies)
                modifier = 1 if num_studies % 2 else 0
                half = num_studies // 2
                train_search_studies = studies[modifier:half]
                eval_search_studies = studies[half:]

                os.makedirs(result_path + '-search', exist_ok=True)
                self._write_studies(TRAIN, train_search_studies, result_path + '-search', 'SEARCH TRAIN')
                self._write_studies(EVAL, eval_search_studies, result_path + '-search', 'SEARCH EVAL')


