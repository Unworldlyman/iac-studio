import random

import tensorflow as tf


@tf.function
def cifar_10_image_preprocessing(image_bytes):
    image = tf.io.decode_raw(image_bytes, tf.uint8)
    image = tf.reshape(image, [32, 32, 3])
    return image


@tf.function
def base_image_preprocessing(image_bytes):
    image = tf.io.decode_jpeg(image_bytes)
    return image


@tf.function
def base_image_preprocessing(image_bytes, height, width, num_channels):
    image = tf.io.decode_raw(image_bytes, tf.float16)
    image = tf.cast(image, tf.float32)
    image = tf.reshape(image, [height, width, num_channels])
    return image


@tf.function
def base_label_preprocessing(mask_bytes, height, width, num_classes):
    mask = tf.io.decode_raw(mask_bytes, tf.uint8)
    mask = tf.reshape(mask, [height, width, num_classes])
    return mask


@tf.function
def crop(img, lbl, data_crop):
    shape = tf.shape(img)
    nw, nh = data_crop
    ws = tf.random.uniform((), 0, shape[0] - nw, dtype=tf.int32)
    hs = tf.random.uniform((), 0, shape[1] - nh, dtype=tf.int32)
    return tf.image.crop_to_bounding_box(img, ws, hs, nw, nh), tf.image.crop_to_bounding_box(lbl, ws, hs, nw, nh)
