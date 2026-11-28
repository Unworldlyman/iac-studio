import math
import tensorflow as tf

from src.cnn.utils.dataset.consts import CROP_SIZE
from src.cnn.utils.dataset.consts import TFRecordFields
from src.cnn.utils.dataset.preprocessing import base_image_preprocessing, base_label_preprocessing


P_FG = 0.66
FLIP_PROB = 0.5
ROT90_PROB = 0.5
ROT_CONT_PROB = 0.2
SCALE_MIN, SCALE_MAX = 0.7, 1.4
GAMMA_PROB = 0.3
GAMMA_MIN, GAMMA_MAX = 0.7, 1.5
NOISE_PROB = 0.15
NOISE_STD_RANGE = (0.0, 0.05)
PAD_EXTRA = 16


def _tf_if(pred, fn_true, fn_false, *args): return tf.cond(pred, lambda: fn_true(*args), lambda: fn_false(*args))
def _flip_lr(img, lbl):  return tf.image.flip_left_right(img), tf.image.flip_left_right(lbl)
def _flip_ud(img, lbl):  return tf.image.flip_up_down(img),  tf.image.flip_up_down(lbl)
def _rot90(img, lbl, k): return tf.image.rot90(img, k=k), tf.image.rot90(lbl, k=k)


def _get_rotation_transform(angle, height, width):
    c = tf.math.cos(angle)
    s = tf.math.sin(angle)
    cx = (tf.cast(width,  tf.float32) - 1.0) / 2.0
    cy = (tf.cast(height, tf.float32) - 1.0) / 2.0

    a0 =  c
    a1 =  s
    a2 = (1 - c) * cx - s * cy
    a3 = -s
    a4 =  c
    a5 =  s * cx + (1 - c) * cy
    return tf.stack([a0, a1, a2, a3, a4, a5, 0.0, 0.0])   # 8 liczb


def _rotate_img_tf(img, angle_rad, interpolation='bilinear'):
    h, w = tf.shape(img)[0], tf.shape(img)[1]
    transform = _get_rotation_transform(angle_rad, h, w)
    transform = tf.reshape(transform, [1, 8])              # → (1,8)

    out = tf.raw_ops.ImageProjectiveTransformV3(
        images        = tf.expand_dims(img, 0),            # → (1,H,W,C)
        transforms    = transform,
        output_shape  = [h, w],
        interpolation = interpolation.upper(),             # 'BILINEAR' / 'NEAREST'
        fill_mode     = 'REFLECT',
        fill_value    = 0.0
    )
    return tf.squeeze(out, 0)


def _random_flip(img, lbl):
    img, lbl = _tf_if(
        tf.random.uniform([], 0., 1.) < FLIP_PROB,
        _flip_lr, lambda x, y: (x, y), img, lbl
    )
    img, lbl = _tf_if(
        tf.random.uniform([], 0., 1.) < FLIP_PROB,
        _flip_ud, lambda x, y: (x, y), img, lbl
    )
    return img, lbl


def _random_rot90(img, lbl):
    k = tf.random.uniform([], 0, 4, dtype=tf.int32)
    return _tf_if(
        tf.random.uniform([], 0., 1.) < ROT90_PROB,
        lambda i, l: _rot90(i, l, k),  # gałąź TRUE
        lambda i, l: (i, l),           # gałąź FALSE
        img, lbl
    )


def _random_cont_rotation(img, lbl):
    angle = tf.random.uniform([], -15.0, 15.0) * math.pi / 180.0
    def rot(i, l):
        i = _rotate_img_tf(i, angle, 'bilinear')
        l = _rotate_img_tf(l, angle, 'nearest')
        return i, l
    return _tf_if(
        tf.random.uniform([], 0., 1.) < ROT_CONT_PROB,
        rot, lambda i, l: (i, l), img, lbl
    )


def _random_scale_crop(img, lbl, crop_size):
    h, w = tf.shape(img)[0], tf.shape(img)[1]
    scale = tf.random.uniform([], SCALE_MIN, SCALE_MAX)
    new_h, new_w = tf.cast(scale * tf.cast(h, tf.float32), tf.int32), tf.cast(scale * tf.cast(w, tf.float32), tf.int32)

    img = tf.image.resize(img, (new_h, new_w), method='bilinear')
    lbl = tf.image.resize(lbl, (new_h, new_w), method='nearest')

    # losowy crop/pad do crop_size
    combined = tf.concat([img, lbl], axis=-1)
    combined = tf.image.resize_with_crop_or_pad(combined, crop_size + 16, crop_size + 16)  # +16 zabezpiecza
    combined = tf.image.random_crop(combined, size=[crop_size, crop_size, tf.shape(combined)[-1]])

    img, lbl = combined[..., :tf.shape(img)[-1]], combined[..., tf.shape(img)[-1]:]
    return img, lbl


def _random_scale_and_pad(img, lbl, min_size):
    h, w = tf.shape(img)[0], tf.shape(img)[1]
    scale = tf.random.uniform([], SCALE_MIN, SCALE_MAX)
    nh = tf.cast(scale * tf.cast(h, tf.float32), tf.int32)
    nw = tf.cast(scale * tf.cast(w, tf.float32), tf.int32)

    img = tf.image.resize(img, (nh, nw), method='bilinear')
    lbl = tf.image.resize(lbl, (nh, nw), method='nearest')

    target_h = tf.maximum(nh, min_size + PAD_EXTRA)
    target_w = tf.maximum(nw, min_size + PAD_EXTRA)
    img = tf.image.resize_with_crop_or_pad(img, target_h, target_w)
    lbl = tf.image.resize_with_crop_or_pad(lbl, target_h, target_w)
    return img, lbl


def _biased_crop(img, lbl, crop_size, p_fg=P_FG):
    h = tf.shape(img, out_type=tf.int32)[0]
    w = tf.shape(img, out_type=tf.int32)[1]
    csize = tf.cast(crop_size, tf.int32)

    fgmask   = tf.reduce_any(lbl[..., 1:] > 0.5, axis=-1)
    any_fg   = tf.reduce_any(fgmask)
    choose_fg = tf.logical_and(any_fg, tf.random.uniform([], dtype=tf.float32) < p_fg)

    zero = tf.constant(0, tf.int32)

    def _crop_at_center(cy, cx):
        cy = tf.cast(cy, tf.int32)
        cx = tf.cast(cx, tf.int32)
        y0 = tf.clip_by_value(cy - csize // 2, zero, h - csize)
        x0 = tf.clip_by_value(cx - csize // 2, zero, w - csize)
        img_c = tf.image.crop_to_bounding_box(img, y0, x0, csize, csize)
        lbl_c = tf.image.crop_to_bounding_box(lbl, y0, x0, csize, csize)
        return img_c, lbl_c

    def crop_fg():
        coords = tf.cast(tf.where(fgmask), tf.int32)  # <— kluczowe
        idx = tf.random.uniform([], 0, tf.shape(coords, out_type=tf.int32)[0], dtype=tf.int32)
        cy, cx = coords[idx, 0], coords[idx, 1]
        return _crop_at_center(cy, cx)

    def crop_bg():
        y0 = tf.random.uniform([], zero, h - csize + 1, dtype=tf.int32)
        x0 = tf.random.uniform([], zero, w - csize + 1, dtype=tf.int32)
        img_c = tf.image.crop_to_bounding_box(img, y0, x0, csize, csize)
        lbl_c = tf.image.crop_to_bounding_box(lbl, y0, x0, csize, csize)
        return img_c, lbl_c

    return tf.cond(choose_fg, crop_fg, crop_bg)


def _deterministic_eval_crop(img, lbl, crop_size):
    h = tf.shape(img, out_type=tf.int32)[0]
    w = tf.shape(img, out_type=tf.int32)[1]
    crop_size = tf.cast(crop_size, tf.int32)
    img = tf.image.resize_with_crop_or_pad(img, tf.maximum(h, crop_size), tf.maximum(w, crop_size))
    lbl = tf.image.resize_with_crop_or_pad(lbl, tf.maximum(h, crop_size), tf.maximum(w, crop_size))
    h, w = tf.shape(img)[0], tf.shape(img)[1]

    fgmask = tf.reduce_any(lbl[..., 1:] > 0.5, axis=-1)
    def crop_fg():
        coords = tf.where(fgmask)
        center = tf.cast(tf.reduce_mean(tf.cast(coords, tf.float32), axis=0), tf.int32)
        cy, cx = center[0], center[1]
        y0 = tf.clip_by_value(cy - crop_size // 2, 0, h - crop_size)
        x0 = tf.clip_by_value(cx - crop_size // 2, 0, w - crop_size)
        return (
            tf.image.crop_to_bounding_box(img, y0, x0, crop_size, crop_size),
            tf.image.crop_to_bounding_box(lbl, y0, x0, crop_size, crop_size),
        )
    def crop_center():
        y0 = (h - crop_size) // 2
        x0 = (w - crop_size) // 2
        return (
            tf.image.crop_to_bounding_box(img, y0, x0, crop_size, crop_size),
            tf.image.crop_to_bounding_box(lbl, y0, x0, crop_size, crop_size),
        )
    return tf.cond(tf.reduce_any(fgmask), crop_fg, crop_center)


def _random_gamma(img):
    def g(x):
        x_min = tf.reduce_min(x)
        x_max = tf.reduce_max(x)
        x     = (x - x_min) / (x_max - x_min + 1e-8)
        gamma = tf.random.uniform([], GAMMA_MIN, GAMMA_MAX)
        return tf.image.adjust_gamma(x, gamma=gamma) * (x_max - x_min) + x_min

    return tf.cond(
        tf.random.uniform([], 0., 1.) < GAMMA_PROB,
        lambda: g(img),
        lambda: img
    )


def _random_noise(img):
    def n(x):
        std = tf.random.uniform([], *NOISE_STD_RANGE)
        return x + tf.random.normal(tf.shape(x), 0., std)
    return tf.cond(tf.random.uniform([], 0., 1.) < NOISE_PROB, lambda: n(img), lambda: img)


@tf.function
def augment_2d(img, lbl, crop_size):
    img, lbl = _random_flip(img, lbl)
    img, lbl = _random_rot90(img, lbl)
    img, lbl = _random_cont_rotation(img, lbl)
    img, lbl = _random_scale_and_pad(img, lbl, crop_size)
    img, lbl = _biased_crop(img, lbl, crop_size)
    # img, lbl = _random_scale_crop(img, lbl, crop_size)
    img       = _random_gamma(img)
    img       = _random_noise(img)
    return img, lbl

class DatasetReader(object):
    def __init__(self, tfrecords_paths, batch_size=2, shuffle=False, prefetch=True, repeat=True, augment=False):
        self.tfrecords_paths = tfrecords_paths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.prefetch = prefetch
        self.repeat = repeat
        self.augment = augment

        self.keys_to_features = {
            TFRecordFields.height: tf.io.FixedLenFeature([], tf.int64),
            TFRecordFields.width: tf.io.FixedLenFeature([], tf.int64),
            TFRecordFields.channels: tf.io.FixedLenFeature([], tf.int64),
            TFRecordFields.classes: tf.io.FixedLenFeature([], tf.int64),
            TFRecordFields.source_id: tf.io.FixedLenFeature([], tf.string),
            TFRecordFields.filename: tf.io.FixedLenFeature([], tf.string),
            TFRecordFields.image: tf.io.FixedLenFeature([], tf.string),
            TFRecordFields.label: tf.io.FixedLenFeature([], tf.string)
        }
        self._init_variables()

    @tf.autograph.experimental.do_not_convert
    def _augment_wrapper(self, img, lbl_tuple):
        lbl = lbl_tuple[0]
        img, lbl = augment_2d(img, lbl, CROP_SIZE)
        img = tf.ensure_shape(img, (CROP_SIZE, CROP_SIZE, self.num_channels))
        lbl = tf.ensure_shape(lbl, (CROP_SIZE, CROP_SIZE, self.num_classes))
        lblt = (lbl, lbl, lbl, lbl)
        return img, lblt

    @tf.function
    def _eval_crop_wrapper(self, img, lbl_tuple):
        lbl = lbl_tuple[0]
        img, lbl = _deterministic_eval_crop(img, lbl, CROP_SIZE)
        img = tf.ensure_shape(img, (CROP_SIZE, CROP_SIZE, self.num_channels))
        lbl = tf.ensure_shape(lbl, (CROP_SIZE, CROP_SIZE, self.num_classes))
        lblt = (lbl, lbl, lbl, lbl)
        return img, lblt

    @tf.function
    def _eval_crop_wrapper_meta(self, img, lbl_tuple, meta):
        lbl = lbl_tuple[0]
        img, lbl = _deterministic_eval_crop(img, lbl, CROP_SIZE)
        img = tf.ensure_shape(img, (CROP_SIZE, CROP_SIZE, self.num_channels))
        lbl = tf.ensure_shape(lbl, (CROP_SIZE, CROP_SIZE, self.num_classes))
        lblt = (lbl, lbl, lbl, lbl)
        return img, lblt, meta

    @tf.autograph.experimental.do_not_convert
    def _process_example(self, proto):
        parsed_features = tf.io.parse_single_example(proto, self.keys_to_features)
        image_bytes = tf.reshape(parsed_features[TFRecordFields.image], shape=[])
        label_bytes = tf.reshape(parsed_features[TFRecordFields.label], shape=[])
        image = base_image_preprocessing(
            image_bytes=image_bytes,
            height=parsed_features[TFRecordFields.height],
            width=parsed_features[TFRecordFields.width],
            num_channels=parsed_features[TFRecordFields.channels]
        )
        label = base_label_preprocessing(
            mask_bytes=label_bytes,
            height=parsed_features[TFRecordFields.height],
            width=parsed_features[TFRecordFields.width],
            num_classes=parsed_features[TFRecordFields.classes]
        )

        # image = tf.ensure_shape(image, (CROP_SIZE, CROP_SIZE, self.num_channels))
        label = tf.cast(label, tf.float32)
        # label = tf.ensure_shape(label, (CROP_SIZE, CROP_SIZE, self.num_classes))
        return image, (label, label, label, label)

    @tf.autograph.experimental.do_not_convert
    def _images_dimensions(self, proto):
        parsed_features = tf.io.parse_single_example(proto, self.keys_to_features)
        return parsed_features[TFRecordFields.height], parsed_features[TFRecordFields.width], \
               parsed_features[TFRecordFields.channels], parsed_features[TFRecordFields.classes]

    def _init_variables(self):
        self.num_records = sum([1 for _ in tf.data.TFRecordDataset(self.tfrecords_paths, compression_type="GZIP")])
        _, _, num_channels, num_classes = self.get_images_dimensions()
        self.num_channels = num_channels.numpy()
        self.num_classes = num_classes.numpy()

    def get_images_dimensions(self):
        dataset = tf.data.TFRecordDataset(self.tfrecords_paths, compression_type="GZIP")
        dataset = dataset.map(self._images_dimensions)
        dataset = dataset.take(1)
        for sample in dataset:
            return sample

    @tf.autograph.experimental.do_not_convert
    def _process_example_meta(self, proto):
        parsed_features = tf.io.parse_single_example(proto, self.keys_to_features)
        image_bytes = tf.reshape(parsed_features[TFRecordFields.image], shape=[])
        label_bytes = tf.reshape(parsed_features[TFRecordFields.label], shape=[])
        image = base_image_preprocessing(
            image_bytes=image_bytes,
            height=parsed_features[TFRecordFields.height],
            width=parsed_features[TFRecordFields.width],
            num_channels=parsed_features[TFRecordFields.channels]
        )
        label = base_label_preprocessing(
            mask_bytes=label_bytes,
            height=parsed_features[TFRecordFields.height],
            width=parsed_features[TFRecordFields.width],
            num_classes=parsed_features[TFRecordFields.classes]
        )
        label = tf.cast(label, tf.float32)
        meta = {
            TFRecordFields.source_id: parsed_features[TFRecordFields.source_id],
            TFRecordFields.filename: parsed_features[TFRecordFields.filename],
        }
        return image, (label, label, label, label), meta

    def __call__(self, meta=False, *args, **kwargs):
        dataset = tf.data.TFRecordDataset(self.tfrecords_paths, compression_type="GZIP")
        if meta:
            dataset = dataset.map(self._process_example_meta, num_parallel_calls=tf.data.experimental.AUTOTUNE)
        else:
            dataset = dataset.map(self._process_example, num_parallel_calls=tf.data.experimental.AUTOTUNE)

        if self.augment:
            dataset = dataset.map(self._augment_wrapper, num_parallel_calls=tf.data.AUTOTUNE)
        else:
            if meta:
                dataset = dataset.map(self._eval_crop_wrapper_meta, num_parallel_calls=tf.data.AUTOTUNE)
            else:
                dataset = dataset.map(self._eval_crop_wrapper, num_parallel_calls=tf.data.AUTOTUNE)

        # dataset = dataset.map(lambda img, lbl: crop(img, lbl, (CROP_SIZE, CROP_SIZE)), num_parallel_calls=tf.data.experimental.AUTOTUNE)
        if self.shuffle:
            dataset = dataset.shuffle(self.batch_size * 4)
        if self.repeat:
            dataset = dataset.repeat()

        dataset = dataset.batch(self.batch_size, drop_remainder=False)

        if self.prefetch:
            dataset = dataset.prefetch(tf.data.experimental.AUTOTUNE)

        return dataset

    def __len__(self):
        return self.num_records // self.batch_size

    def get_batch_size(self):
        return self.batch_size

    def get_num_channels(self):
        return self.num_channels

    def get_num_classes(self):
        return self.num_classes
