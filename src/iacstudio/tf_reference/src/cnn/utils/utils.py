import os
import re
import random

import numpy as np
import tensorflow as tf

SEED = 1
PATTERN = r'(?P<val_loss>\d+\.\d{1,3})_(?P<epoch>\d{1,3})\.weights\.h5'


def set_seeds(seed=SEED):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    tf.random.set_seed(seed)
    np.random.seed(seed)


def set_global_determinism(seed=SEED, deterministic=True):
    set_seeds(seed=seed)
    os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
    if deterministic:
        tf.config.experimental.enable_op_determinism()


def set_physical_devices():
    physical_devices = tf.config.list_physical_devices('GPU')
    if len(physical_devices) > 0:
        for device in physical_devices:
            tf.config.experimental.set_memory_growth(device, True)


def test_data(dataset):
    import tensorflow as tf
    import matplotlib.pyplot as plt
    dataset.batch_size = 1
    dataset = dataset()
    plt.figure(figsize=(15, 15))
    titles = ['Image ', 'Mask ']
    img, lbl = None, None
    for (img, lbl) in dataset:
        if np.sum(lbl[:, :, :, 1:3]) > 1000:
            break
    img = tf.squeeze(img, axis=0)
    lbl = tf.squeeze(lbl, axis=0)
    size = img.shape[-1] + lbl.shape[-1]
    for title in titles:
        for i in range(img.shape[-1]):
            plt.subplot(1, size, i + 1)
            plt.title(title + str(i))
            tmp = img[:, :, i]
            plt.imshow(tf.keras.utils.array_to_img(tmp[:, :, tf.newaxis]))
            plt.axis('off')

        for i in range(lbl.shape[-1]):
            plt.subplot(1, size, i + img.shape[-1] + 1)
            plt.title(title + str(i))
            tmp = lbl[:, :, i]
            plt.imshow(tf.keras.utils.array_to_img(tmp[:, :, tf.newaxis]))
            plt.axis('off')
    plt.show()


def one_hot(values, num_classes=None, data_type=np.uint8):
    num_classes = num_classes or values.max() + 1
    mask = np.zeros((values.size, num_classes), dtype=data_type)
    mask[np.arange(values.size), values.ravel()] = 1
    mask.shape = values.shape + (num_classes,)
    return mask


def cosine_power_annealing(num_epochs=None, max_lr=0.1, min_lr=1e-4, exponent_order=10, max_epoch=None,
                           warmup_epochs=None, return_intermediates=False, start_epoch=1, restart_lr=True):
    warmups = None
    min_epoch = 0
    if not num_epochs:
        epochs = np.arange(max_epoch) + 1
    elif isinstance(num_epochs, int):
        epochs = np.arange(num_epochs) + 1
    else:
        epochs = num_epochs

    if not max_epoch:
        max_epoch = np.max(epochs)

    if warmup_epochs:
        min_epoch = np.min(epochs)
        warmups = epochs <= warmup_epochs + min_epoch
        max_epoch -= warmup_epochs
        epochs -= warmup_epochs

    cos_proportions = (1 + np.cos(np.pi * epochs / max_epoch)) / 2
    if exponent_order == 1:
        cos_power_proportions = cos_proportions
    else:
        cos_power_proportions = np.power(exponent_order, cos_proportions + 1)
    cos_power_proportions = cos_power_proportions - np.min(cos_power_proportions)
    cos_power_proportions = cos_power_proportions / np.max(cos_power_proportions)

    if warmup_epochs:
        warmup_end = min_epoch + warmup_epochs
        cos_power_proportions[warmups] = np.arange(min_epoch, warmup_end + 1) / float(warmup_end)
    cos_power_annealing = ((cos_power_proportions * (max_lr - min_lr)) + min_lr)

    if start_epoch > 1:
        if restart_lr:
            cos_power_annealing = cos_power_annealing[:len(epochs)]
        else:
            cos_power_annealing = cos_power_annealing[start_epoch - 1:]

    if return_intermediates:
        return cos_power_annealing, cos_power_proportions, cos_proportions
    else:
        return cos_power_annealing


def decode_weights_filename(filename):
    match = re.match(PATTERN, filename)
    loss = float(match.group('val_loss'))
    epoch = int(match.group('epoch'))
    return loss, epoch


def get_last_epoch_weights_path(filenames):
    result = ''
    tmp_epoch = 0
    for f in filenames:
        _, epoch = decode_weights_filename(f)
        if epoch > tmp_epoch:
            tmp_epoch = epoch
            result = f
    return tmp_epoch, result


def get_best_weights_path(filenames, with_epoch=False):
    result = ''
    tmp_loss = float('inf')
    tmp_epoch = 0
    for f in filenames:
        loss, epoch = decode_weights_filename(f)
        if loss < tmp_loss:
            tmp_loss = loss
            tmp_epoch = epoch
            result = f
    if with_epoch:
        return result, tmp_epoch
    return result


def get_best_search_weights_path(filenames):
    result = ''
    initial_epoch = 1
    tmp_acc = 0.
    for f in filenames:
        acc, epoch = decode_weights_filename(f)
        if acc > tmp_acc:
            tmp_acc = acc
            result = f
            initial_epoch = epoch
    return result, initial_epoch


def get_weights_in_dir(path):
    return [f for f in os.listdir(path) if f.endswith('.weights.h5')]
