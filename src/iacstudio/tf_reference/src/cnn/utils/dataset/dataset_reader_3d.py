import tensorflow as tf
import numpy as np

from src.cnn.utils.dataset.consts import PATCH_SIZE_3D, TFRecordFields3D
from src.cnn.utils.dataset.augmentation_3d import get_augmentation_config_3d


def _ensure_min_shape(img, lbl, patch_size):
    depth = tf.shape(img)[0]
    height = tf.shape(img)[1]
    width = tf.shape(img)[2]
    pad_d = tf.maximum(0, patch_size[0] - depth)
    pad_h = tf.maximum(0, patch_size[1] - height)
    pad_w = tf.maximum(0, patch_size[2] - width)

    paddings_img = [[0, pad_d], [0, pad_h], [0, pad_w], [0, 0]]
    paddings_lbl = [[0, pad_d], [0, pad_h], [0, pad_w]]
    img = tf.pad(img, paddings_img)
    lbl = tf.pad(lbl, paddings_lbl)
    return img, lbl


def _crop_patch(img, lbl, start, patch_size):
    d0, h0, w0 = start[0], start[1], start[2]
    d1 = d0 + patch_size[0]
    h1 = h0 + patch_size[1]
    w1 = w0 + patch_size[2]
    return img[d0:d1, h0:h1, w0:w1, :], lbl[d0:d1, h0:h1, w0:w1]


def _random_start(max_start):
    return tf.cond(
        max_start > 0,
        lambda: tf.random.uniform([], 0, max_start + 1, dtype=tf.int32),
        lambda: tf.constant(0, dtype=tf.int32),
    )


def _foreground_or_random_crop(img, lbl, patch_size, foreground_prob, num_classes, class_balanced_foreground):
    img, lbl = _ensure_min_shape(img, lbl, patch_size)
    shape = tf.shape(lbl)
    max_d = shape[0] - patch_size[0]
    max_h = shape[1] - patch_size[1]
    max_w = shape[2] - patch_size[2]

    fg = tf.cast(tf.where(lbl > 0), tf.int32)
    has_fg = tf.greater(tf.shape(fg)[0], 0)
    use_fg = tf.logical_and(has_fg, tf.random.uniform([]) < foreground_prob)

    def crop_from_coordinates(coords):
        coords = tf.cast(coords, tf.int32)
        idx = tf.random.uniform([], 0, tf.shape(coords)[0], dtype=tf.int32)
        center = coords[idx]
        start = tf.stack([
            tf.clip_by_value(center[0] - patch_size[0] // 2, 0, max_d),
            tf.clip_by_value(center[1] - patch_size[1] // 2, 0, max_h),
            tf.clip_by_value(center[2] - patch_size[2] // 2, 0, max_w),
        ])
        return _crop_patch(img, lbl, start, patch_size)

    def crop_fg_voxel_balanced():
        return crop_from_coordinates(fg)

    def crop_fg_class_balanced():
        classes = tf.range(1, num_classes, dtype=tf.int32)
        lbl_int = tf.cast(lbl, tf.int32)
        present = tf.map_fn(
            lambda class_id: tf.reduce_any(tf.equal(lbl_int, class_id)),
            classes,
            fn_output_signature=tf.bool,
        )
        present_classes = tf.boolean_mask(classes, present)
        class_idx = tf.random.uniform([], 0, tf.shape(present_classes)[0], dtype=tf.int32)
        class_id = present_classes[class_idx]
        coords = tf.where(tf.equal(lbl_int, class_id))
        return crop_from_coordinates(coords)

    def crop_fg():
        return tf.cond(
            tf.convert_to_tensor(class_balanced_foreground, dtype=tf.bool),
            crop_fg_class_balanced,
            crop_fg_voxel_balanced,
        )

    def crop_random():
        start = tf.stack([
            _random_start(max_d),
            _random_start(max_h),
            _random_start(max_w),
        ])
        return _crop_patch(img, lbl, start, patch_size)

    return tf.cond(use_fg, crop_fg, crop_random)


def _deterministic_crop(img, lbl, patch_size):
    img, lbl = _ensure_min_shape(img, lbl, patch_size)
    shape = tf.shape(lbl)
    max_d = shape[0] - patch_size[0]
    max_h = shape[1] - patch_size[1]
    max_w = shape[2] - patch_size[2]
    fg = tf.cast(tf.where(lbl > 0), tf.int32)

    def crop_fg():
        center = tf.cast(tf.reduce_mean(tf.cast(fg, tf.float32), axis=0), tf.int32)
        start = tf.stack([
            tf.clip_by_value(center[0] - patch_size[0] // 2, 0, max_d),
            tf.clip_by_value(center[1] - patch_size[1] // 2, 0, max_h),
            tf.clip_by_value(center[2] - patch_size[2] // 2, 0, max_w),
        ])
        return _crop_patch(img, lbl, start, patch_size)

    def crop_center():
        start = tf.stack([max_d // 2, max_h // 2, max_w // 2])
        return _crop_patch(img, lbl, start, patch_size)

    return tf.cond(tf.greater(tf.shape(fg)[0], 0), crop_fg, crop_center)


def _random_flip_3d(img, lbl):
    for axis in range(3):
        pred = tf.random.uniform([]) < 0.5
        img = tf.cond(pred, lambda a=axis: tf.reverse(img, axis=[a]), lambda: img)
        lbl = tf.cond(pred, lambda a=axis: tf.reverse(lbl, axis=[a]), lambda: lbl)
    return img, lbl


def _numpy_augment_3d(image, label, config):
    import scipy.ndimage

    image = image.astype(np.float32, copy=False)
    label = label.astype(np.uint8, copy=False)

    if np.random.rand() < config["rot90_prob"]:
        k = np.random.randint(0, 4)
        image = np.rot90(image, k=k, axes=(1, 2)).copy()
        label = np.rot90(label, k=k, axes=(1, 2)).copy()

    if np.random.rand() < config["spatial_prob"]:
        axes = tuple(config["spatial_axes"])
        angle = float(np.random.uniform(-config["rotation_deg"], config["rotation_deg"]))
        scale = float(np.random.uniform(config["scale_range"][0], config["scale_range"][1]))
        for channel in range(image.shape[-1]):
            transformed = scipy.ndimage.rotate(
                image[..., channel], angle=angle, axes=axes, reshape=False, order=1, mode="nearest"
            )
            transformed = scipy.ndimage.zoom(
                transformed, zoom=(1.0, scale, scale), order=1, mode="nearest"
            )
            transformed = _center_crop_or_pad_3d(transformed, image.shape[:3])
            image[..., channel] = transformed
        transformed_label = scipy.ndimage.rotate(
            label, angle=angle, axes=axes, reshape=False, order=0, mode="nearest"
        )
        transformed_label = scipy.ndimage.zoom(
            transformed_label, zoom=(1.0, scale, scale), order=0, mode="nearest"
        )
        label = _center_crop_or_pad_3d(transformed_label, label.shape).astype(np.uint8)

    valid_mask = np.any(np.abs(image) > 1e-8, axis=-1, keepdims=True) if config["intensity_only_on_nonzero"] else None

    if np.random.rand() < config["lowres_prob"]:
        lowres_scale = float(np.random.uniform(config["lowres_scale_range"][0], config["lowres_scale_range"][1]))
        for channel in range(image.shape[-1]):
            down = scipy.ndimage.zoom(image[..., channel], zoom=(lowres_scale, lowres_scale, lowres_scale), order=1)
            up = scipy.ndimage.zoom(
                down,
                zoom=(
                    image.shape[0] / max(down.shape[0], 1),
                    image.shape[1] / max(down.shape[1], 1),
                    image.shape[2] / max(down.shape[2], 1),
                ),
                order=1,
            )
            image[..., channel] = _center_crop_or_pad_3d(up, image.shape[:3])

    if np.random.rand() < config["blur_prob"]:
        sigma = float(np.random.uniform(config["blur_sigma"][0], config["blur_sigma"][1]))
        for channel in range(image.shape[-1]):
            image[..., channel] = scipy.ndimage.gaussian_filter(image[..., channel], sigma=(0.0, sigma, sigma))

    if np.random.rand() < config["noise_prob"]:
        image = image + np.random.normal(0.0, config["noise_std"], size=image.shape).astype(np.float32)

    if np.random.rand() < config["contrast_prob"]:
        factor = float(np.random.uniform(config["contrast_range"][0], config["contrast_range"][1]))
        mean = np.mean(image, axis=(0, 1, 2), keepdims=True)
        image = (image - mean) * factor + mean

    if np.random.rand() < config["brightness_prob"]:
        delta = float(np.random.uniform(config["brightness_range"][0], config["brightness_range"][1]))
        image = image + delta

    if config["gamma_prob"] > 0 and np.random.rand() < config["gamma_prob"]:
        gamma = float(np.random.uniform(config["gamma_range"][0], config["gamma_range"][1]))
        for channel in range(image.shape[-1]):
            channel_data = image[..., channel]
            ch_min = float(np.min(channel_data))
            ch_max = float(np.max(channel_data))
            if ch_max > ch_min:
                norm = (channel_data - ch_min) / (ch_max - ch_min + 1e-8)
                image[..., channel] = np.power(np.clip(norm, 0.0, 1.0), gamma) * (ch_max - ch_min) + ch_min

    if valid_mask is not None:
        image = np.where(valid_mask, image, 0.0)

    return image.astype(np.float32), label.astype(np.uint8)


def _center_crop_or_pad_3d(volume, target_shape):
    target_shape = tuple(int(v) for v in target_shape)
    result = volume
    for axis, target in enumerate(target_shape):
        current = result.shape[axis]
        if current > target:
            start = (current - target) // 2
            end = start + target
            slices = [slice(None)] * result.ndim
            slices[axis] = slice(start, end)
            result = result[tuple(slices)]
        elif current < target:
            pad_before = (target - current) // 2
            pad_after = target - current - pad_before
            paddings = [(0, 0)] * result.ndim
            paddings[axis] = (pad_before, pad_after)
            result = np.pad(result, paddings, mode="constant")
    return result


def _downsample_target(one_hot_lbl, scale):
    if scale == 1:
        return one_hot_lbl
    return one_hot_lbl[::scale, ::scale, ::scale, :]


class DatasetReader3D:
    def __init__(self, tfrecords_paths, batch_size=1, patch_size=PATCH_SIZE_3D, shuffle=False, prefetch=True,
                 repeat=True, augment=False, foreground_sampling_prob=None, deep_supervision_scales=(8, 4, 2, 1),
                 dataset_name=None, augmentation_config=None, class_balanced_foreground=None, training=None):
        self.tfrecords_paths = tfrecords_paths
        self.batch_size = batch_size
        self.patch_size = tuple(int(v) for v in patch_size)
        self.shuffle = shuffle
        self.prefetch = prefetch
        self.repeat = repeat
        self.augment = augment
        self.training = augment if training is None else bool(training)
        self.dataset_name = dataset_name
        self.foreground_sampling_prob = self._resolve_foreground_sampling_prob(foreground_sampling_prob)
        self.class_balanced_foreground = self._resolve_class_balanced_foreground(class_balanced_foreground)
        self.deep_supervision_scales = tuple(int(v) for v in deep_supervision_scales)
        self.augmentation_config = augmentation_config or get_augmentation_config_3d(dataset_name)

        self.keys_to_features = {
            TFRecordFields3D.depth: tf.io.FixedLenFeature([], tf.int64),
            TFRecordFields3D.height: tf.io.FixedLenFeature([], tf.int64),
            TFRecordFields3D.width: tf.io.FixedLenFeature([], tf.int64),
            TFRecordFields3D.channels: tf.io.FixedLenFeature([], tf.int64),
            TFRecordFields3D.classes: tf.io.FixedLenFeature([], tf.int64),
            TFRecordFields3D.filename: tf.io.FixedLenFeature([], tf.string),
            TFRecordFields3D.case_id: tf.io.FixedLenFeature([], tf.string),
            TFRecordFields3D.source_id: tf.io.FixedLenFeature([], tf.string),
            TFRecordFields3D.fold: tf.io.FixedLenFeature([], tf.string),
            TFRecordFields3D.spacing: tf.io.FixedLenFeature([3], tf.float32),
            TFRecordFields3D.image: tf.io.FixedLenFeature([], tf.string),
            TFRecordFields3D.label: tf.io.FixedLenFeature([], tf.string),
        }
        self._init_variables()

    def _resolve_foreground_sampling_prob(self, value):
        if value is not None:
            return float(value)
        if (self.dataset_name or "").lower() == "amos_2022":
            return 0.75
        return 0.66

    def _resolve_class_balanced_foreground(self, value):
        if value is not None:
            return bool(value)
        return (self.dataset_name or "").lower() == "amos_2022"

    def _num_parallel_calls(self):
        # `tf.numpy_function` + SciPy augmentation can cause large host-RAM growth
        # when combined with AUTOTUNE on 3D volumes, so keep training augmentation
        # intentionally conservative.
        if self.augment:
            return 1
        return tf.data.AUTOTUNE

    def _prefetch_buffer_size(self):
        if self.augment:
            return 1
        return tf.data.AUTOTUNE

    def _init_variables(self):
        self.num_records = sum([1 for _ in tf.data.TFRecordDataset(self.tfrecords_paths, compression_type="GZIP")])
        sample = next(iter(tf.data.TFRecordDataset(self.tfrecords_paths, compression_type="GZIP").take(1)))
        parsed = tf.io.parse_single_example(sample, self.keys_to_features)
        self.num_channels = int(parsed[TFRecordFields3D.channels].numpy())
        self.num_classes = int(parsed[TFRecordFields3D.classes].numpy())

    @tf.autograph.experimental.do_not_convert
    def _parse_example(self, proto):
        parsed = tf.io.parse_single_example(proto, self.keys_to_features)
        image = tf.io.decode_raw(parsed[TFRecordFields3D.image], tf.float16)
        image = tf.cast(image, tf.float32)
        image = tf.reshape(
            image,
            [
                tf.cast(parsed[TFRecordFields3D.depth], tf.int32),
                tf.cast(parsed[TFRecordFields3D.height], tf.int32),
                tf.cast(parsed[TFRecordFields3D.width], tf.int32),
                tf.cast(parsed[TFRecordFields3D.channels], tf.int32),
            ],
        )

        label = tf.io.decode_raw(parsed[TFRecordFields3D.label], tf.uint8)
        label = tf.reshape(
            label,
            [
                tf.cast(parsed[TFRecordFields3D.depth], tf.int32),
                tf.cast(parsed[TFRecordFields3D.height], tf.int32),
                tf.cast(parsed[TFRecordFields3D.width], tf.int32),
            ],
        )
        meta = {
            TFRecordFields3D.case_id: parsed[TFRecordFields3D.case_id],
            TFRecordFields3D.filename: parsed[TFRecordFields3D.filename],
            TFRecordFields3D.spacing: parsed[TFRecordFields3D.spacing],
            TFRecordFields3D.fold: parsed[TFRecordFields3D.fold],
        }
        return image, label, meta

    def _build_targets(self, label):
        one_hot = tf.one_hot(tf.cast(label, tf.int32), depth=self.num_classes, dtype=tf.float32)
        return tuple(_downsample_target(one_hot, scale) for scale in self.deep_supervision_scales)

    @tf.autograph.experimental.do_not_convert
    def _process_train(self, img, lbl, meta):
        img, lbl = _foreground_or_random_crop(
            img,
            lbl,
            self.patch_size,
            self.foreground_sampling_prob,
            self.num_classes,
            self.class_balanced_foreground,
        )
        if self.augment:
            img, lbl = _random_flip_3d(img, lbl)
            img, lbl = tf.numpy_function(
                func=lambda x, y: _numpy_augment_3d(x, y, self.augmentation_config),
                inp=[img, lbl],
                Tout=[tf.float32, tf.uint8],
            )
        img = tf.ensure_shape(img, (self.patch_size[0], self.patch_size[1], self.patch_size[2], self.num_channels))
        lbl = tf.ensure_shape(lbl, (self.patch_size[0], self.patch_size[1], self.patch_size[2]))
        targets = self._build_targets(lbl)
        return img, targets, meta

    @tf.autograph.experimental.do_not_convert
    def _process_eval(self, img, lbl, meta):
        img, lbl = _deterministic_crop(img, lbl, self.patch_size)
        img = tf.ensure_shape(img, (self.patch_size[0], self.patch_size[1], self.patch_size[2], self.num_channels))
        targets = self._build_targets(lbl)
        return img, targets, meta

    def __call__(self, meta=False):
        dataset = tf.data.TFRecordDataset(self.tfrecords_paths, compression_type="GZIP")
        dataset = dataset.map(self._parse_example, num_parallel_calls=self._num_parallel_calls())
        if self.shuffle:
            dataset = dataset.shuffle(max(1, self.batch_size * 4))
        if self.repeat:
            dataset = dataset.repeat()

        if self.training:
            dataset = dataset.map(self._process_train, num_parallel_calls=self._num_parallel_calls())
        else:
            dataset = dataset.map(self._process_eval, num_parallel_calls=self._num_parallel_calls())

        if not meta:
            dataset = dataset.map(
                lambda img, targets, _: (img, targets),
                num_parallel_calls=self._num_parallel_calls(),
            )

        dataset = dataset.batch(self.batch_size, drop_remainder=False)
        if self.prefetch:
            dataset = dataset.prefetch(self._prefetch_buffer_size())
        return dataset

    def __len__(self):
        return self.num_records // self.batch_size

    def get_batch_size(self):
        return self.batch_size

    def get_num_channels(self):
        return self.num_channels

    def get_num_classes(self):
        return self.num_classes

    def get_augmentation_config(self):
        return self.augmentation_config

    def get_sampling_config(self):
        return {
            "foreground_sampling_prob": self.foreground_sampling_prob,
            "class_balanced_foreground": self.class_balanced_foreground,
        }
