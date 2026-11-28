import tensorflow as tf

from src.cnn.utils.operations.consts import PRIMITIVES, CHANNEL_PROPORTION_COEFFICIENT
from src.cnn.utils.operations.modules_3d import DARTS_OPS_3D, IdentityModule3D


def channel_shuffle_3d(x, groups):
    shape = tf.shape(x)
    batch, depth, height, width, channels = shape[0], shape[1], shape[2], shape[3], shape[4]
    channels_per_group = channels // groups
    x = tf.reshape(x, [batch, depth, height, width, groups, channels_per_group])
    x = tf.transpose(x, [0, 1, 2, 3, 5, 4])
    return tf.reshape(x, [batch, depth, height, width, channels])


class MixedOp3D:
    def __init__(self, num_filters, stride, name=None):
        self.name = name
        self.stride = stride
        self.num_filters = num_filters
        self.k = CHANNEL_PROPORTION_COEFFICIENT
        self._init_ops()

    def _init_ops(self):
        if self.stride == 2:
            self.channel_proportion_op = tf.keras.layers.MaxPooling3D(
                pool_size=(2, 2, 2),
                strides=(2, 2, 2),
                padding='valid',
                name=self.name + "_pc_extra_max_pool",
            )
        else:
            self.channel_proportion_op = IdentityModule3D(name=self.name + "_pc_extra_identity")
        self.ops = []
        for primitive in PRIMITIVES:
            self.ops.append(DARTS_OPS_3D[primitive](
                num_filters=max(1, self.num_filters // self.k),
                stride=self.stride,
                name=self.name + '_' + str(primitive),
            ))

    def __call__(self, inputs, *args, **kwargs):
        x, alphas_weights = inputs
        channels = x.shape[-1] // self.k
        x_1 = x[..., :channels]
        x_2 = x[..., channels:]
        alphas_weights_splitted = tf.keras.layers.Lambda(
            lambda t: tf.split(t, num_or_size_splits=len(PRIMITIVES))
        )(alphas_weights)
        x_1 = tf.keras.layers.Add(name=self.name + "_add")([
            w * op(x_1) for w, op in zip(alphas_weights_splitted, self.ops)
        ])
        result = tf.keras.layers.Concatenate(axis=-1)([x_1, self.channel_proportion_op(x_2)])
        return tf.keras.layers.Lambda(lambda t: channel_shuffle_3d(t, self.k))(result)
