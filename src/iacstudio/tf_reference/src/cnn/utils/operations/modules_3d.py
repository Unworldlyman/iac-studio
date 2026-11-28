import tensorflow as tf

from src.cnn.utils.operations.consts import PRIMITIVES


class IdentityModule3D(tf.keras.layers.Layer):
    def call(self, inputs, *args, **kwargs):
        return inputs


class FactorizedReduceModule3D(tf.keras.layers.Layer):
    def __init__(self, num_filters, name="factorized_reduce_module_3d", **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_filters = num_filters

    def build(self, input_shape):
        self.relu = tf.keras.layers.ReLU(name=self.name + "_relu")
        self.conv = tf.keras.layers.Conv3D(
            filters=self.num_filters,
            kernel_size=1,
            strides=2,
            padding='same',
            use_bias=False,
            name=self.name + "_conv",
        )
        self.norm = tf.keras.layers.BatchNormalization(name=self.name + "_bn")
        super().build(input_shape)

    def call(self, inputs, *args, **kwargs):
        x = self.relu(inputs)
        x = self.conv(x)
        return self.norm(x)


class Pool3D(tf.keras.layers.Layer):
    def __init__(self, mode, stride, name=None):
        super().__init__(name=name)
        pool_cls = tf.keras.layers.MaxPooling3D if mode == 'max' else tf.keras.layers.AveragePooling3D
        self.op = pool_cls(pool_size=3, strides=stride, padding='same', name=name + "_pool")
        self.norm = tf.keras.layers.BatchNormalization(name=name + "_bn")

    def call(self, inputs, *args, **kwargs):
        return self.norm(self.op(inputs))


class ConvModule3D(tf.keras.layers.Layer):
    def __init__(self, num_filters, kernel_size, stride, dilation_rate=1, name="conv3d", **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation_rate = dilation_rate

    def build(self, input_shape):
        self.op = tf.keras.Sequential([
            tf.keras.layers.Conv3D(
                filters=self.num_filters,
                kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
                strides=(self.stride, self.stride, self.stride),
                dilation_rate=(self.dilation_rate, self.dilation_rate, self.dilation_rate),
                padding='same',
                use_bias=False,
                name=self.name + "_conv",
            ),
            tf.keras.layers.BatchNormalization(name=self.name + "_bn"),
            tf.keras.layers.ReLU(name=self.name + "_relu"),
        ])
        super().build(input_shape)

    def call(self, inputs, *args, **kwargs):
        return self.op(inputs)


class PointwiseConv3D(tf.keras.layers.Layer):
    def __init__(self, num_filters, is_normalization=False, name="pw_conv3d", **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_filters = num_filters
        self.is_normalization = is_normalization

    def build(self, input_shape):
        ops = [
            tf.keras.layers.Conv3D(
                filters=self.num_filters,
                kernel_size=1,
                strides=1,
                padding='same',
                use_bias=False,
                name=self.name + "_conv",
            )
        ]
        if self.is_normalization:
            ops.append(tf.keras.layers.BatchNormalization(name=self.name + "_bn"))
        ops.append(tf.keras.layers.ReLU(name=self.name + "_relu"))
        self.op = tf.keras.Sequential(ops)
        super().build(input_shape)

    def call(self, inputs, *args, **kwargs):
        return self.op(inputs)


DARTS_OPS_3D = {
    'skip_connect': lambda num_filters, stride, name:
        IdentityModule3D(name=name) if stride == 1 else FactorizedReduceModule3D(num_filters, name=name),
    'max_pool_3x3': lambda num_filters, stride, name:
        Pool3D('max', stride, name=name),
    'avg_pool_3x3': lambda num_filters, stride, name:
        Pool3D('avg', stride, name=name),
    'dil_conv_3x3': lambda num_filters, stride, name:
        ConvModule3D(num_filters, 3, stride, dilation_rate=2, name=name),
    'dil_conv_5x5': lambda num_filters, stride, name:
        ConvModule3D(num_filters, 5, stride, dilation_rate=2, name=name),
    'sep_conv_3x3': lambda num_filters, stride, name:
        ConvModule3D(num_filters, 3, stride, dilation_rate=1, name=name),
    'sep_conv_5x5': lambda num_filters, stride, name:
        ConvModule3D(num_filters, 5, stride, dilation_rate=1, name=name),
}

SUPPORTED_PRIMITIVES_3D = tuple(PRIMITIVES)
