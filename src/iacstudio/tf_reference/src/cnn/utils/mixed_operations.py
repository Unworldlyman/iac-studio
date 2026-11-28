import tensorflow as tf

from src.cnn.utils.operations.utils import channel_shuffle
from src.cnn.utils.operations.consts import PRIMITIVES, CHANNEL_PROPORTION_COEFFICIENT
from src.cnn.utils.operations.modules import DARTS_OPS, IdentityModule


class MixedOp():
    def __init__(self, num_filters, stride, name=None, **kwargs):
        self.name = name
        #super(MixedOp, self).__init__(name=name, **kwargs)
        self.ops = []
        self.stride = stride
        self.num_filters = num_filters
        self.k = CHANNEL_PROPORTION_COEFFICIENT

        self._init_ops()

    """
    def build(self, input_shape):
        super(MixedOp, self).build(input_shape)
        self._init_ops()
    """

    def _init_ops(self):
        if self.stride == 2:
            self.channel_proportion_op = tf.keras.layers.MaxPooling2D(
                pool_size=(2, 2),
                strides=(2, 2),
                padding='valid',
                name=self.name + "_pc_extra_max_pool"
            )
        else:
            self.channel_proportion_op = IdentityModule(
                name=self.name + "_pc_extra_identity"
            )
        self.ops = []
        for primitive in PRIMITIVES:
            self.ops.append(DARTS_OPS[primitive](
                num_filters=self.num_filters // self.k,
                stride=self.stride,
                name=self.name + '_' + str(primitive)
            ))

    def __call__(self, inputs, *args, **kwargs):
        x, alphas_weights = inputs
        x_1 = x[:, :, :, :x.shape[-1] // self.k]
        x_2 = x[:, :, :, x.shape[-1] // self.k:]
        def split_alphas_weights(alphas_weights):
            # iacstudio: scalar weights (same values); with a (None,)-shaped weight Keras 3 cannot infer the channels
            # of the 1-channel partial operations of the last 2D nnU-Net level (K > 1) for channel_shuffle.
            return [tf.reshape(w, []) for w in tf.split(alphas_weights, num_or_size_splits=len(PRIMITIVES))]
        alphas_weights_splitted = tf.keras.layers.Lambda(split_alphas_weights)(alphas_weights)
        x_1 = tf.keras.layers.Identity(name=self.name + "_partial_input")(x_1)
        x_1 = tf.keras.layers.Add(name=self.name + "_add")([w * op(x_1) for w, op in zip(alphas_weights_splitted, self.ops)])
        result = tf.keras.layers.Concatenate(axis=3)([x_1, self.channel_proportion_op(x_2)])
        #return channel_shuffle(result, self.k)
        return tf.keras.layers.Lambda(channel_shuffle)(result)
