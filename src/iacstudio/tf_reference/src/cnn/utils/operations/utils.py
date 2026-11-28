import tensorflow as tf
from src.cnn.utils.operations.consts import CHANNEL_PROPORTION_COEFFICIENT

# @tf.function
def channel_shuffle(x):
    _, h, w, c = x.shape

    num_channels_per_group = c // CHANNEL_PROPORTION_COEFFICIENT
    x = tf.reshape(x, [-1, h, w, CHANNEL_PROPORTION_COEFFICIENT, num_channels_per_group])
    x = tf.transpose(x, [0, 1, 2, 4, 3])
    x = tf.reshape(x, [-1, h, w, c])
    return x
