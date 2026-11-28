import abc
import json
import os
import random

import nibabel as nib
import numpy as np
import tensorflow as tf

import src.cnn.utils.tf_utils as tf_utils

from src.cnn.utils.progress_bar import SimpleProgressBar
from src.cnn.utils.utils import SEED
from src.cnn.utils.dataset.consts import TFRECORDS_PATH, DATA_PATH, TRAIN, EVAL, TEST, TFRecordFields3D
from src.cnn.utils.dataset.generators.tfrecords import TFRecordsGenerator
from src.cnn.utils.dataset.nnunet_plan_3d import (
    load_training_plan,
    resample_image_and_label,
    save_training_plan,
    scan_training_plan,
)


class TFRecordsGenerator3D:
    def __init__(self, data_path=None, validation_part=0.2, shuffle=True, normalize=False, test=True, test_part=0.2,
                 normalizer=None, stratify=True, train_cases=None, eval_cases=None, test_cases=None):
        self.data_path = data_path or DATA_PATH
        self.validation_part = validation_part
        self.shuffle = shuffle
        self.normalize = normalize
        self.test_ds = test
        self.test_part = test_part
        self.normalizer = normalizer
        self.stratify = stratify
        self.train_cases = train_cases
        self.eval_cases = eval_cases
        self.test_cases = test_cases

        self.images_path_pattern = None
        self.label_mode = None
        self.num_classes = None
        self.lbl_data_type = None
        self.data_types = None
        self.is_slice_first = False
        self.is_not_specified_slice = False

        self.dataset = None
        self.training_plan = None

    @staticmethod
    def create_tf_example(img, mask, filename, case_id, num_classes, fold, spacing):
        depth, height, width, channels = img.shape
        spacing = [float(v) for v in np.asarray(spacing, dtype=np.float32).tolist()]
        features = {
            TFRecordFields3D.depth: tf_utils.int64_feature(depth),
            TFRecordFields3D.height: tf_utils.int64_feature(height),
            TFRecordFields3D.width: tf_utils.int64_feature(width),
            TFRecordFields3D.channels: tf_utils.int64_feature(channels),
            TFRecordFields3D.classes: tf_utils.int64_feature(num_classes),
            TFRecordFields3D.filename: tf_utils.bytes_feature(str(filename).encode('utf8')),
            TFRecordFields3D.case_id: tf_utils.bytes_feature(str(case_id).encode('utf8')),
            TFRecordFields3D.source_id: tf_utils.bytes_feature(str(case_id).encode('utf8')),
            TFRecordFields3D.fold: tf_utils.bytes_feature(str(fold).encode('utf8')),
            TFRecordFields3D.spacing: tf_utils.float_list_feature(spacing),
            TFRecordFields3D.image: tf_utils.bytes_feature(img.tobytes()),
            TFRecordFields3D.label: tf_utils.bytes_feature(mask.tobytes()),
        }
        example = tf.train.Example(features=tf.train.Features(feature=features))
        return example

    @staticmethod
    def _maybe_move_slice_axis(arr: np.ndarray, slice_first: bool, not_specified_slice: bool) -> np.ndarray:
        if slice_first and arr.ndim == 3:
            return np.moveaxis(arr, 0, -1)
        if not_specified_slice and arr.ndim == 3:
            return np.moveaxis(arr, np.argmin(arr.shape), -1)
        return arr

    @staticmethod
    def _crop_to_nonzero(img: np.ndarray, lbl: np.ndarray):
        image_mask = np.any(np.abs(img) > 0, axis=-1)
        label_mask = lbl > 0
        mask = np.logical_or(image_mask, label_mask)
        if not np.any(mask):
            return img, lbl

        coords = np.where(mask)
        mins = [int(np.min(c)) for c in coords]
        maxs = [int(np.max(c)) + 1 for c in coords]
        return img[mins[0]:maxs[0], mins[1]:maxs[1], mins[2]:maxs[2], :], lbl[mins[0]:maxs[0], mins[1]:maxs[1], mins[2]:maxs[2]]

    def normalize_img(self, img):
        return img.astype(np.float32) if self.normalizer is None else self.normalizer(img)

    def get_dataset_name(self):
        if not self.data_path:
            return "unknown"
        return os.path.basename(os.path.normpath(os.path.dirname(self.data_path)))

    def get_normalization_config(self):
        normalizer_name = self.normalizer.__class__.__name__ if self.normalizer is not None else None
        cfg = {"name": normalizer_name}
        for key, value in getattr(self.normalizer, "__dict__", {}).items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                cfg[key] = value
            elif isinstance(value, tuple):
                cfg[key] = list(value)
            elif hasattr(value, "__class__"):
                cfg[key] = value.__class__.__name__
        return cfg

    def build_training_plan(self, result_path):
        plan = scan_training_plan(self, self.dataset[TRAIN])
        self.training_plan = plan
        save_training_plan(plan, os.path.join(result_path, "dataset_plan.json"))
        return plan

    def load_training_plan(self, result_path):
        plan_path = os.path.join(result_path, "dataset_plan.json")
        if os.path.exists(plan_path):
            self.training_plan = load_training_plan(plan_path)
        return self.training_plan

    def _limit_split(self, case_ids, requested, split_name):
        if requested is None:
            return list(case_ids)
        if len(case_ids) < requested:
            raise ValueError(f"Requested {requested} {split_name} cases, but only {len(case_ids)} are available.")
        return list(case_ids[:requested])

    def _apply_requested_split_sizes(self, train_ids, eval_ids, test_ids):
        train_ids = self._limit_split(train_ids, self.train_cases, TRAIN)
        eval_ids = self._limit_split(eval_ids, self.eval_cases, EVAL)
        if self.test_ds:
            test_ids = self._limit_split(test_ids, self.test_cases, TEST)
        else:
            test_ids = []
        return train_ids, eval_ids, test_ids

    def _build_split(self, seed=SEED):
        cases = self.list_all_cases(seed=seed)
        requested_total = 0
        if self.train_cases is not None:
            requested_total += self.train_cases
        if self.eval_cases is not None:
            requested_total += self.eval_cases
        if self.test_ds and self.test_cases is not None:
            requested_total += self.test_cases

        exact_requested_split = (
            self.train_cases is not None and
            self.eval_cases is not None and
            (not self.test_ds or self.test_cases is not None)
        )
        if exact_requested_split and requested_total > 0:
            if len(cases) < requested_total:
                raise ValueError(f"Requested {requested_total} total cases, but only {len(cases)} are available.")
            cases = cases[:requested_total]

        if not self.stratify:
            if exact_requested_split:
                train_end = self.train_cases
                eval_end = train_end + self.eval_cases
                train_ids = cases[:train_end]
                eval_ids = cases[train_end:eval_end]
                test_ids = cases[eval_end:eval_end + self.test_cases] if self.test_ds else []
            else:
                n = len(cases)
                n_val = int(round(n * self.validation_part))
                n_tst = int(round(n * self.test_part)) if self.test_ds else 0
                train_ids = cases[:n - (n_val + n_tst)]
                eval_ids = cases[n - (n_val + n_tst):n - n_tst]
                test_ids = cases[n - n_tst:] if self.test_ds else []
        else:
            ids = []
            labels = []
            for sid in cases:
                try:
                    labels.append(self.scan_case_classes(sid))
                    ids.append(sid)
                except Exception:
                    continue
            if not labels:
                raise RuntimeError("No labels available for 3D stratified split.")
            total = len(ids)
            val_frac = self.validation_part
            test_frac = self.test_part if self.test_ds else 0.0
            if exact_requested_split:
                val_frac = self.eval_cases / float(total)
                test_frac = (self.test_cases / float(total)) if self.test_ds else 0.0
            train_ids, eval_ids, test_ids = TFRecordsGenerator.iterative_split(
                ids=ids,
                labels=np.stack(labels, axis=0),
                val_frac=val_frac,
                test_frac=test_frac,
                seed=seed,
            )

        return self._apply_requested_split_sizes(train_ids, eval_ids, test_ids)

    def init_train_and_val_ids(self, seed=SEED):
        train_ids, eval_ids, test_ids = self._build_split(seed=seed)
        self.dataset = {
            TRAIN: train_ids,
            EVAL: eval_ids,
        }
        if self.test_ds:
            self.dataset[TEST] = test_ids

    @abc.abstractmethod
    def list_all_cases(self, seed=SEED):
        pass

    @abc.abstractmethod
    def scan_case_classes(self, sid: str) -> np.ndarray:
        pass

    @abc.abstractmethod
    def process_labels(self, lbl: np.ndarray) -> np.ndarray:
        pass

    def load_study(self, study_id):
        label_nii = nib.load(self.images_path_pattern.format(study_id, self.lbl_data_type))
        lbl = label_nii.get_fdata(dtype=np.float32)
        lbl = self._maybe_move_slice_axis(lbl, self.is_slice_first, self.is_not_specified_slice)
        spacing_xyz = label_nii.header.get_zooms()[:3]

        img_modalities = []
        for dt in self.data_types:
            img_nii = nib.load(self.images_path_pattern.format(study_id, dt))
            img = img_nii.get_fdata(dtype=np.float32)
            img = self._maybe_move_slice_axis(img, self.is_slice_first, self.is_not_specified_slice)
            img_modalities.append(img)

        img = np.stack(img_modalities, axis=-1).astype(np.float32)
        lbl = self.process_labels(lbl.astype(np.int16))
        img, lbl = self._crop_to_nonzero(img, lbl)

        img = np.transpose(img, (2, 0, 1, 3)).astype(np.float32)
        lbl = np.transpose(lbl, (2, 0, 1)).astype(np.uint8)
        spacing = np.asarray([float(spacing_xyz[2]), float(spacing_xyz[1]), float(spacing_xyz[0])], dtype=np.float64)

        if self.training_plan and self.training_plan.get("target_spacing"):
            img, lbl = resample_image_and_label(
                image=img,
                label=lbl,
                current_spacing=spacing,
                target_spacing=self.training_plan["target_spacing"],
            )
            spacing = np.asarray(self.training_plan["target_spacing"], dtype=np.float64)

        if self.normalize:
            img = self.normalize_img(img)

        img = img.astype(np.float16)
        return img, lbl, spacing

    def load_case_for_planning(self, study_id):
        label_nii = nib.load(self.images_path_pattern.format(study_id, self.lbl_data_type))
        lbl = label_nii.get_fdata(dtype=np.float32)
        lbl = self._maybe_move_slice_axis(lbl, self.is_slice_first, self.is_not_specified_slice)
        spacing_xyz = label_nii.header.get_zooms()[:3]

        img_modalities = []
        for dt in self.data_types:
            img_nii = nib.load(self.images_path_pattern.format(study_id, dt))
            img = img_nii.get_fdata(dtype=np.float32)
            img = self._maybe_move_slice_axis(img, self.is_slice_first, self.is_not_specified_slice)
            img_modalities.append(img)

        img = np.stack(img_modalities, axis=-1).astype(np.float32)
        lbl = self.process_labels(lbl.astype(np.int16))
        cropped_img, cropped_lbl = self._crop_to_nonzero(img, lbl)
        img = np.transpose(img, (2, 0, 1, 3)).astype(np.float32)
        lbl = np.transpose(lbl, (2, 0, 1)).astype(np.uint8)
        cropped_lbl = np.transpose(cropped_lbl, (2, 0, 1)).astype(np.uint8)
        spacing = np.asarray([float(spacing_xyz[2]), float(spacing_xyz[1]), float(spacing_xyz[0])], dtype=np.float64)
        metadata = {
            "cropped_shape": list(cropped_lbl.shape),
        }
        return img, lbl, spacing, metadata

    def _write_cases(self, key, studies, result_path, name):
        filename = os.path.join(result_path, key + '.tfrecords')
        options = tf.io.TFRecordOptions(compression_type="GZIP")
        metadata = []
        prog = SimpleProgressBar(name=name, total=len(studies))
        with tf.io.TFRecordWriter(filename, options=options) as writer:
            for study_id in studies:
                img, lbl, spacing = self.load_study(study_id)
                example = TFRecordsGenerator3D.create_tf_example(
                    img=img,
                    mask=lbl,
                    filename=study_id,
                    case_id=study_id,
                    num_classes=self.num_classes,
                    fold=key,
                    spacing=spacing,
                )
                writer.write(example.SerializeToString())
                metadata.append({
                    "case_id": study_id,
                    "fold": key,
                    "image_shape": list(map(int, img.shape)),
                    "label_shape": list(map(int, lbl.shape)),
                    "spacing": [float(v) for v in np.asarray(spacing, dtype=np.float32).tolist()],
                })
                prog.next()
        prog.end()
        with open(os.path.join(result_path, key + '.json'), 'w') as f:
            json.dump(metadata, f, indent=2)

    def generate_tfrecords(self, result_path=TFRECORDS_PATH):
        os.makedirs(result_path, exist_ok=True)
        self.build_training_plan(result_path)
        for key, studies in self.dataset.items():
            self._write_cases(key, studies, result_path, key.upper())

        train_ids = list(self.dataset[TRAIN])
        random.Random(SEED).shuffle(train_ids)
        split_idx = max(1, len(train_ids) // 2)
        search_train = train_ids[:split_idx]
        search_eval = train_ids[split_idx:]
        if search_eval:
            os.makedirs(result_path + '-search', exist_ok=True)
            save_training_plan(self.training_plan, os.path.join(result_path + '-search', "dataset_plan.json"))
            self._write_cases(TRAIN, search_train, result_path + '-search', 'SEARCH TRAIN')
            self._write_cases(EVAL, search_eval, result_path + '-search', 'SEARCH EVAL')
