import math
import tensorflow as tf

from src.cnn.utils.operations.consts import PRIMITIVES
from src.cnn.utils.operations import consts as _consts  # iacstudio

UNET_DARTS_OPS = {
    'none': lambda num_filters, stride, name:
    ZeroModule(stride, name=name),
    'skip_connect': lambda num_filters, stride, name:
    IdentityModule(name=name) if stride == 1 else FactorizedReduceModule(num_filters, name=name),
    'max_pool_3x3': lambda num_filters, stride, name:
    tf.keras.Sequential([
        tf.keras.layers.MaxPooling2D(pool_size=(3, 3), strides=stride, padding='same', name=name + "_max_pool"),
        tf.keras.layers.BatchNormalization()
    ]),
    'avg_pool_3x3': lambda num_filters, stride, name:
    tf.keras.Sequential([
        tf.keras.layers.AveragePooling2D(pool_size=(3, 3), strides=stride, padding='same', name=name + "_avg_pool_1"),
        tf.keras.layers.BatchNormalization()
    ]),
    'inverted_residual_block': lambda num_filters, stride, name:
    InvertedResidualBlock(num_filters, stride, name=name),
    'residual_block': lambda num_filters, stride, name:
    ResidualBlock(num_filters, stride, name=name),
    'fire_module': lambda num_filters, stride, name:
    SqueezeNetFireModule(num_filters, stride, name=name),
    'dil_conv_3x3': lambda num_filters, stride, name:
    SharpSeparableConvolutional2D(num_filters, 3, stride, 2, name=name),
    'sep_conv_3x3': lambda num_filters, stride, name:
    SharpSeparableConvolutional2D(num_filters, 3, stride, name=name),
    'flood_conv_3x3': lambda num_filters, stride, name:
    SharpSeparableConvolutional2D(num_filters, 3, stride, name=name, num_mid_filters_multiplier=4),
    'dil_flood_conv_3x3': lambda num_filters, stride, name:
    SharpSeparableConvolutional2D(num_filters, 3, stride, 2, name=name, num_mid_filters_multiplier=4),
    'dil_choke_conv_3x3': lambda num_filters, stride, name:
    SharpSeparableConvolutional2D(num_filters, 3, stride, 2, name=name, num_mid_filters=32),
}

SHARP_DARTS_OPS = {
    'none': lambda num_filters, stride, name:
    ZeroModule(stride, name=name),
    'skip_connect': lambda num_filters, stride, name:
    IdentityModule(name=name) if stride == 1 else FactorizedReduceModule(num_filters, name=name),
    'max_pool_3x3': lambda num_filters, stride, name:
    tf.keras.Sequential([
        tf.keras.layers.MaxPooling2D(pool_size=(3, 3), strides=stride, padding='same', name=name + "_max_pool"),
        tf.keras.layers.BatchNormalization()
    ]),
    'avg_pool_3x3': lambda num_filters, stride, name:
    tf.keras.Sequential([
        tf.keras.layers.AveragePooling2D(pool_size=(3, 3), strides=stride, padding='same', name=name + "_avg_pool_1"),
        tf.keras.layers.BatchNormalization()
    ]),
    'dil_conv_3x3': lambda num_filters, stride, name:
    SharpSeparableConvolutional2D(num_filters, 3, stride, 2, name=name),
    'sep_conv_3x3': lambda num_filters, stride, name:
    SharpSeparableConvolutional2D(num_filters, 3, stride, name=name),
    'flood_conv_3x3': lambda num_filters, stride, name:
    SharpSeparableConvolutional2D(num_filters, 3, stride, name=name, num_mid_filters_multiplier=4),
    'dil_flood_conv_3x3': lambda num_filters, stride, name:
    SharpSeparableConvolutional2D(num_filters, 3, stride, 2, name=name, num_mid_filters_multiplier=4),
    'choke_conv_3x3': lambda num_filters, stride, name:
    SharpSeparableConvolutional2D(num_filters, 3, stride, name=name, num_mid_filters=32),
    'dil_choke_conv_3x3': lambda num_filters, stride, name:
    SharpSeparableConvolutional2D(num_filters, 3, stride, 2, name=name, num_mid_filters=32),
}
"""
DARTS_OPS = {
    'none': lambda num_filters, stride, name:
        ZeroModule(stride, name=name),
    'skip_connect': lambda num_filters, stride, name:
        IdentityModule(name=name) if stride == 1 else FactorizedReduceModule(num_filters, name=name),
    'max_pool_3x3': lambda num_filters, stride, name:
        tf.keras.layers.MaxPooling2D(pool_size=(3, 3), strides=stride, padding='same', name=name + "_max_pool"),
    'avg_pool_3x3': lambda num_filters, stride, name:
        tf.keras.layers.AveragePooling2D(pool_size=(3, 3), strides=stride, padding='same', name=name + "_avg_pool_1"),
    'conv_3x3': lambda num_filters, stride, name:
        Convolution2D(num_filters, 3, stride, name=name),
    'conv_5x5': lambda num_filters, stride, name:
        Convolution2D(num_filters, 5, stride, name=name),
    'conv_7x7': lambda num_filters, stride, name:
        Convolution2D(num_filters, 7, stride, name=name),
    'dil_conv_3x3': lambda num_filters, stride, name:
        DilationConvolution2D(num_filters, 3, stride, 2, name=name),
    'dil_conv_5x5': lambda num_filters, stride, name:
        DilationConvolution2D(num_filters, 5, stride, 2, name=name),
    'sep_conv_3x3': lambda num_filters, stride, name:
        SeparableConvolutional2D(num_filters, 3, stride, name=name),
    'sep_conv_5x5': lambda num_filters, stride, name:
        SeparableConvolutional2D(num_filters, 5, stride, name=name),
    'sep_conv_7x7': lambda num_filters, stride, name:
        SeparableConvolutional2D(num_filters, 7, stride, name=name),
    'conv_7x1_1x7': lambda num_filters, stride, name:
        AsymmetricConvolution2D7x7(num_filters, stride, name=name),
}
"""

DARTS_OPS = {
    'skip_connect': lambda num_filters, stride, name:
        IdentityModule(name=name) if stride == 1 else FactorizedReduceModule(num_filters, name=name),
    'max_pool_3x3': lambda num_filters, stride, name:
        tf.keras.layers.MaxPooling2D(pool_size=(3, 3), strides=stride, padding='same', name=name + "_max_pool"),
    'avg_pool_3x3': lambda num_filters, stride, name:
        tf.keras.layers.AveragePooling2D(pool_size=(3, 3), strides=stride, padding='same', name=name + "_avg_pool_1"),
    'dil_conv_3x3': lambda num_filters, stride, name:
        DilationConvolution2D(num_filters, 3, stride, 2, name=name),
    'dil_conv_5x5': lambda num_filters, stride, name:
        DilationConvolution2D(num_filters, 5, stride, 2, name=name),
    'sep_conv_3x3': lambda num_filters, stride, name:
        SeparableConvolutional2D(num_filters, 3, stride, name=name),
    'sep_conv_5x5': lambda num_filters, stride, name:
        SeparableConvolutional2D(num_filters, 5, stride, name=name),
}



#DARTS_OPS = SHARP_DARTS_OPS


class ZeroModule(tf.keras.layers.Layer):
    def __init__(self, stride, **kwargs):
        super(ZeroModule, self).__init__(**kwargs)
        self.stride = stride

    def call(self, inputs, *args, **kwargs):
        if self.stride == 1:
            return tf.multiply(inputs, 0.)
        return tf.multiply(inputs[:, ::self.stride, ::self.stride, :], 0.)


class IdentityModule(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super(IdentityModule, self).__init__(**kwargs)

    def call(self, inputs, *args, **kwargs):
        return inputs


class FactorizedReduceModule(tf.keras.layers.Layer):
    def __init__(self, num_filters, affine=True, name="factorized_reduce_module", **kwargs):
        super(FactorizedReduceModule, self).__init__(name=name, **kwargs)
        self.num_filters = num_filters // 2
        self.kernel_size = (1, 1)
        self.stride = (2, 2)
        self.padding = "valid"
        self.use_bias = False
        self.affine = affine

    def build(self, input_shape):
        self._init_ops()
        super(FactorizedReduceModule, self).build(input_shape)

    def _init_ops(self):
        self._relu = tf.keras.layers.ReLU(
            name=self.name + "_relu"
        )
        self._conv_1 = tf.keras.layers.Conv2D(
            filters=self.num_filters,
            kernel_size=self.kernel_size,
            strides=self.stride,
            padding=self.padding,
            use_bias=self.use_bias,
            name=self.name + "_conv_1"
        )
        self._conv_2 = tf.keras.layers.Conv2D(
            filters=self.num_filters,
            kernel_size=self.kernel_size,
            strides=self.stride,
            padding=self.padding,
            use_bias=self.use_bias,
            name=self.name + "_conv_2"
        )
        self._normalization = tf.keras.layers.BatchNormalization(
            name=self.name + "_bn"
        )

    def call(self, inputs, *args, **kwargs):
        inputs = self._relu(inputs)
        inputs = tf.concat([self._conv_1(inputs), self._conv_2(inputs[:, 1:, 1:, :])], axis=-1)
        inputs = self._normalization(inputs)
        return inputs


class ResidualBlock(tf.keras.layers.Layer):
    def __init__(self, num_filters, stride, affine=True, name="residual_block", **kwargs):
        super(ResidualBlock, self).__init__(name=name, **kwargs)
        self.num_filters = num_filters
        self.squeeze_num_filters = num_filters // 4
        self.stride = stride
        self.padding = 'same'
        self.use_bias = False
        self.affine = affine

    def build(self, input_shape):
        self._init_ops()
        super(ResidualBlock, self).build(input_shape)

    def _init_ops(self):
        self._ops = tf.keras.Sequential([
            tf.keras.layers.Conv2D(
                filters=self.squeeze_num_filters,
                kernel_size=1,
                strides=self.stride,
                padding=self.padding,
                activation='relu',
                name=self.name + '_squeeze_1x1'
            ),
            tf.keras.layers.Conv2D(
                filters=self.squeeze_num_filters,
                kernel_size=3,
                strides=self.stride,
                padding=self.padding,
                activation='relu',
                name=self.name + '_squeeze_3x3'
            ),
            tf.keras.layers.Conv2D(
                filters=self.num_filters,
                kernel_size=1,
                strides=self.stride,
                padding=self.padding,
                activation='relu',
                name=self.name + '_expand_1x1'
            ),
        ])

    def call(self, inputs, *args, **kwargs):
        result = self._ops(inputs)
        return inputs + result


class InvertedResidualBlock(tf.keras.layers.Layer):
    def __init__(self, num_filters, stride, affine=True, name="residual_block", **kwargs):
        super(InvertedResidualBlock, self).__init__(name=name, **kwargs)
        self.num_filters = num_filters
        self.expand_num_filters = num_filters * 4
        self.stride = stride
        self.padding = 'same'
        self.use_bias = False
        self.affine = affine

    def build(self, input_shape):
        self._init_ops()
        super(InvertedResidualBlock, self).build(input_shape)

    def _init_ops(self):
        self._ops = tf.keras.Sequential([
            tf.keras.layers.Conv2D(
                filters=self.expand_num_filters,
                kernel_size=1,
                strides=self.stride,
                padding=self.padding,
                activation='relu',
                name=self.name + '_expand_1x1'
            ),
            tf.keras.layers.DepthwiseConv2D(
                kernel_size=3,
                strides=self.stride,
                padding=self.padding,
                activation='relu',
                name=self.name + '_depth_wise_3x3'
            ),
            tf.keras.layers.Conv2D(
                filters=self.num_filters,
                kernel_size=1,
                strides=self.stride,
                padding=self.padding,
                activation='relu',
                name=self.name + '_squeeze_1x1'
            ),
        ])

    def call(self, inputs, *args, **kwargs):
        result = self._ops(inputs)
        return inputs + result


class SqueezeNetFireModule(tf.keras.layers.Layer):
    def __init__(self, num_filters, stride, affine=True, name="fire_module", **kwargs):
        super(SqueezeNetFireModule, self).__init__(name=name, **kwargs)
        self.squeeze_num_filters = num_filters // 4
        self.expand_num_filters = num_filters
        self.stride = stride
        self.padding = 'same'
        self.use_bias = False
        self.affine = affine

    def build(self, input_shape):
        self._init_ops()
        super(SqueezeNetFireModule, self).build(input_shape)

    def _init_ops(self):
        self.squeeze = tf.keras.layers.Conv2D(
            filters=self.squeeze_num_filters,
            kernel_size=1,
            strides=self.stride,
            padding=self.padding,
            activation='relu',
            name=self.name + '_squeeze'
        )
        self.expand_1x1 = tf.keras.layers.Conv2D(
            filters=self.expand_num_filters,
            kernel_size=1,
            strides=self.stride,
            padding=self.padding,
            activation='relu',
            name=self.name + '_expand_1x1'
        )
        self.expand_3x3 = tf.keras.layers.Conv2D(
            filters=self.expand_num_filters,
            kernel_size=3,
            strides=self.stride,
            padding=self.padding,
            activation='relu',
            name=self.name + '_expand_3x3'
        )

    def call(self, inputs, *args, **kwargs):
        inputs = self.squeeze(inputs)
        inputs_1 = self.expand_1x1(inputs)
        inputs_2 = self.expand_3x3(inputs)
        return tf.concat([inputs_1, inputs_2], axis=-1)


class SeparableConvolutional2D(tf.keras.layers.Layer):
    def __init__(self, num_filters, kernel_size, stride, affine=True, name="separable_conv", **kwargs):
        super(SeparableConvolutional2D, self).__init__(name=name, **kwargs)
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = 'same'
        self.use_bias = False
        self.affine = affine

    def build(self, input_shape):
        self._init_ops()
        super(SeparableConvolutional2D, self).build(input_shape)

    def _init_ops(self):
        self._ops = tf.keras.layers.SeparableConv2D(
            filters=self.num_filters,
            kernel_size=self.kernel_size,
            strides=self.stride,
            padding=self.padding,
            use_bias=self.use_bias,
            name=self.name + "_1_sep_conv_1",
            activation='relu'
        )

    def call(self, inputs, *args, **kwargs):
        inputs = self._ops(inputs)
        return inputs


class AsymmetricConvolution2D7x7(tf.keras.layers.Layer):
    """
    Conv: 7x1 - 1x7
    """
    def __init__(self, num_filters, stride, affine=True, padding='same', name="conv_7117", **kwargs):
        super(AsymmetricConvolution2D7x7, self).__init__(name=name, **kwargs)
        self.num_filters = num_filters
        self.kernel_size = 7
        self.stride = stride
        self.use_bias = False
        self.affine = affine
        self.padding = padding

    def build(self, input_shape):
        self._init_ops()
        super(AsymmetricConvolution2D7x7, self).build(input_shape)

    def _init_ops(self):
        self._ops = tf.keras.Sequential([
            tf.keras.layers.Conv2D(
                filters=self.num_filters,
                kernel_size=(1, self.kernel_size),
                strides=(1, self.stride),
                padding=self.padding,
                use_bias=self.use_bias,
                name=self.name + "_conv_1x7",
                activation='relu'
            ),
            tf.keras.layers.Conv2D(
                filters=self.num_filters,
                kernel_size=(self.kernel_size, 1),
                strides=(self.stride, 1),
                padding=self.padding,
                use_bias=self.use_bias,
                name=self.name + "_conv_7x1",
                activation='relu'
            )
        ])

    def call(self, inputs, *args, **kwargs):
        inputs = self._ops(inputs)
        return inputs


class DilationConvolution2D(tf.keras.layers.Layer):
    def __init__(self, num_filters, kernel_size, stride, dilation_rate, padding='same', affine=True, name="conv",
                 **kwargs):
        super(DilationConvolution2D, self).__init__(name=name, **kwargs)
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.use_bias = False
        self.dilation_rate = dilation_rate
        self.padding = padding
        self.affine = affine

    def build(self, input_shape):
        self._init_ops()
        super(DilationConvolution2D, self).build(input_shape)

    def _init_ops(self):
        self._ops = tf.keras.layers.SeparableConv2D(
            filters=self.num_filters,
            kernel_size=self.kernel_size,
            strides=self.stride,
            dilation_rate=self.dilation_rate,
            padding=self.padding,
            use_bias=self.use_bias,
            name=self.name + "_1_sep_conv_1",
            activation='relu'
        )

    def call(self, inputs, *args, **kwargs):
        inputs = self._ops(inputs)
        return inputs


class Convolution2D(tf.keras.layers.Layer):
    def __init__(self, num_filters, kernel_size, stride, affine=True, activation_first=None, activation_in_conv=True,
                 padding='same', name="conv", is_normalization=False, **kwargs):
        super(Convolution2D, self).__init__(name=name, **kwargs)
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.use_bias = False
        self.affine = affine
        self.activation_first = activation_first
        self.activation_in_conv = activation_in_conv
        self.is_normalization = is_normalization

    def build(self, input_shape):
        self._init_ops()
        super(Convolution2D, self).build(input_shape)

    def _init_ops(self):
        self._relu_activation = tf.keras.layers.ReLU(
            name=self.name + "_relu"
        )
        self._normalization = tf.keras.layers.BatchNormalization(
            name=self.name + "_bn"
        )
        self._conv_1 = tf.keras.layers.Conv2D(
            filters=self.num_filters,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding=self.padding,
            use_bias=self.use_bias,
            name=self.name + "_conv_1",
            activation='relu' if self.activation_in_conv else None
        )

        _ops_list = []
        if self.activation_first:
            _ops_list.append(self._relu_activation)
        _ops_list.append(self._conv_1)
        if self.is_normalization:
            _ops_list.append(self._normalization)
        if self.activation_first is False:
            _ops_list.append(self._relu_activation)
        self._ops = tf.keras.Sequential(_ops_list)

    def call(self, inputs, *args, **kwargs):
        return self._ops(inputs)


@tf.function
def logistic_function(x, k=7., x0=1.0):
    return tf.math.tan(math.pi / 2.4 * (x - 1)) + 1


@tf.function
def boltzmann_softmax(logits, temperature=0.1):
    scaled_logits = logits / temperature
    softmax_output = tf.nn.softmax(scaled_logits)
    return softmax_output


@tf.function
def custom_softmax_tf(input_values):
    exp_values = tf.exp(input_values - tf.reduce_max(input_values))
    softmax_values = exp_values / tf.reduce_sum(exp_values)
    max_value = tf.reduce_max(softmax_values)

    def adjust_values():
        max_index = tf.argmax(softmax_values)
        adjusted_values = tf.tensor_scatter_nd_update(softmax_values, [[max_index]], [0.5])
        remaining_sum = 0.5
        adjusted_sum = tf.reduce_sum(tf.where(adjusted_values < 0.5, adjusted_values, 0.0))
        normalization_factor = remaining_sum / adjusted_sum
        adjusted_values = tf.where(adjusted_values < 0.5, adjusted_values * normalization_factor, adjusted_values)
        return adjusted_values

    softmax_values = tf.cond(max_value > 0.5, adjust_values, lambda: softmax_values)
    return softmax_values


class CustomSoftmaxLayer(tf.keras.layers.Layer):
    def __init__(self, name="custom_softmax", **kwargs):
        super(CustomSoftmaxLayer, self).__init__(name=name, **kwargs)

    def call(self, inputs, *args, **kwargs):
        exp_values = tf.exp(inputs - tf.reduce_max(inputs))
        softmax_values = exp_values / tf.reduce_sum(exp_values)
        max_value = tf.reduce_max(softmax_values)

        def adjust_values():
            max_index = tf.argmax(softmax_values)
            adjusted_values = tf.tensor_scatter_nd_update(softmax_values, [[max_index]], [0.5])
            remaining_sum = 0.5
            adjusted_sum = tf.reduce_sum(tf.where(adjusted_values < 0.5, adjusted_values, 0.0))
            normalization_factor = remaining_sum / adjusted_sum
            adjusted_values = tf.where(adjusted_values < 0.5, adjusted_values * normalization_factor, adjusted_values)
            return adjusted_values

        softmax_values = tf.cond(max_value > 0.5, adjust_values, lambda: softmax_values)
        return softmax_values

    def get_config(self):
        config = super(CustomSoftmaxLayer, self).get_config()
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


class StrengthOpWeightLayer(tf.keras.layers.Layer):
    def __init__(self, name="strength_split_op", **kwargs):
        super(StrengthOpWeightLayer, self).__init__(name=name, **kwargs)

    @tf.function
    def call(self, inputs, *args, **kwargs):
        # max_values = tf.reduce_max(inputs, axis=1, keepdims=True)
        # mask_0 = tf.cast(tf.greater_equal(inputs, max_values), dtype=tf.float32)
        # mask_1 = tf.multiply(tf.subtract(mask_0, 1), -1)
        # targets = tf.multiply(logistic_function(tf.multiply(mask_0, inputs) + mask_0 / 10), mask_0)
        # others = tf.multiply(logistic_function(tf.multiply(mask_1, inputs)), mask_1)
        # return targets + others
        # logits = targets + others
        return boltzmann_softmax(inputs)


class StrengthEdgeWeightLayer(tf.keras.layers.Layer):
    def __init__(self, name="strength_edge_weight", **kwargs):
        super(StrengthEdgeWeightLayer, self).__init__(name=name, **kwargs)

    def call(self, inputs, *args, **kwargs):
        values, _ = tf.math.top_k(tf.concat([inputs, [0.]], axis=-1), 3)
        mask_0 = tf.cast(tf.greater_equal(inputs, values[-2]), dtype=tf.float32)
        mask_1 = tf.cast(tf.less(inputs, values[-2]), dtype=tf.float32)
        targets = tf.multiply(logistic_function(tf.multiply(mask_0, inputs) + mask_0 / 5), mask_0)
        others = tf.multiply(logistic_function(tf.multiply(mask_1, inputs)), mask_1)
        return targets + others

    def get_config(self):
        config = super(StrengthEdgeWeightLayer, self).get_config()
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


class CustomMaskedSoftmax(tf.keras.layers.Layer):
        def __init__(self, name="custom_masked_softmax", **kwargs):
            super(CustomMaskedSoftmax, self).__init__(name=name, **kwargs)

        def call(self, inputs, mask, training=True, *args, **kwargs):
            if training:
                selected = tf.boolean_mask(inputs, mask > 0)
                softmax_selected = tf.nn.softmax(selected)
                result = tf.tensor_scatter_nd_update(
                    tf.zeros_like(inputs),
                    tf.where(mask > 0),
                    softmax_selected
                )
            else:
                result = inputs
            return result

        def get_config(self):
            config = super(CustomMaskedSoftmax, self).get_config()
            return config

        @classmethod
        def from_config(cls, config):
            return cls(**config)


class SplitSoftmax(tf.keras.layers.Layer):
    def __init__(self, splits_size, op=None, name="split_softmax", **kwargs):
        super(SplitSoftmax, self).__init__(name=name, **kwargs)
        self.splits_size = list(splits_size)
        self.softmax_op = CustomMaskedSoftmax(self.name + '_masked_softmax_op')
        # iacstudio: optional capped-tan edge weights (2024 code of the IEEE Access paper; masks not used there)
        self.capped = _consts.BETA_NORMALIZATION == 'capped_tan'
        if self.capped:
            self.capped_softmax_op = CustomSoftmaxLayer(name=self.name + "_capped_softmax")
            self.strength_op = StrengthEdgeWeightLayer(name=self.name + "_strength")

    def call(self, inputs, mask, *args, **kwargs):
        if self.capped:  # iacstudio
            return tf.concat([self.capped_softmax_op(self.strength_op(s)) for s in tf.split(inputs, self.splits_size)],
                             axis=0)
        return tf.concat([
            self.softmax_op(s, m) for s, m in zip(tf.split(inputs, self.splits_size), tf.split(mask, self.splits_size))
        ], axis=0)

    def get_config(self):
        config = super(SplitSoftmax, self).get_config()
        config.update({
            'size_splits': self.splits_size,
            'name': self.name,
            'softmax_op': tf.keras.layers.serialize(self.softmax_op),
            'strength_op': tf.keras.layers.serialize(self.strength_op),
        })
        return config

    @classmethod
    def from_config(cls, config):
        softmax_op_config = config.pop('softmax_op')
        strength_op_config = config.pop('strength_op')
        softmax_op = tf.keras.layers.deserialize(softmax_op_config, custom_objects={
            'CustomSoftmaxLayer': CustomSoftmaxLayer
        })
        strength_op = tf.keras.layers.deserialize(strength_op_config, custom_objects={
            'StrengthEdgeWeightLayer': StrengthEdgeWeightLayer
        })
        layer = cls(**config)
        layer.softmax_op = softmax_op
        layer.strength_op = strength_op
        return layer


class SharpSeparableConvolutional2D(tf.keras.layers.Layer):
    def __init__(self, num_filters, kernel_size, stride, dilation_rate=1, affine=True, padding='same',
                 num_mid_filters_multiplier=1, num_mid_filters=None, name="sharp_separable_conv", **kwargs):
        super(SharpSeparableConvolutional2D, self).__init__(name=name, **kwargs)
        self.num_mid_filters = num_mid_filters or int(num_filters * num_mid_filters_multiplier)
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation_rate = dilation_rate
        self.affine = affine
        self.padding = padding
        self.use_bias = False

    def build(self, input_shape):
        self._init_ops()
        super(SharpSeparableConvolutional2D, self).build(input_shape)

    def _init_ops(self):
        self._ops = tf.keras.Sequential([
            tf.keras.layers.SeparableConv2D(
                filters=self.num_mid_filters,
                kernel_size=self.kernel_size,
                strides=self.stride,
                dilation_rate=self.dilation_rate,
                padding=self.padding,
                use_bias=self.use_bias,
                name=self.name + "_1_sep_conv_1",
                activation='relu'
            ),
            tf.keras.layers.BatchNormalization(
                name=self.name + "_1_bn_2"
            ),
            tf.keras.layers.SeparableConv2D(
                filters=self.num_filters,
                kernel_size=self.kernel_size,
                strides=1,
                dilation_rate=1,
                padding='same',
                use_bias=self.use_bias,
                name=self.name + "_2_sep_conv_1",
                activation='relu'
            ),
            tf.keras.layers.BatchNormalization(
                name=self.name + "_2_bn"
            ),
        ])

    def call(self, inputs, *args, **kwargs):
        inputs = self._ops(inputs)
        return inputs
