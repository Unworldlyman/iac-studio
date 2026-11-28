import abc

import tensorflow as tf

from src.cnn.utils.activations import ACTIVATION_LAYERS_MAP


class NestedConvolutionalBlock2D(tf.keras.layers.Layer):
    def __init__(self, num_filters, name='nested_block', **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_filters = num_filters

        self.__init__ops()

    def __init__ops(self):
        self.ops = tf.keras.Sequential([
            tf.keras.layers.Conv2D(filters=self.num_filters, kernel_size=(3, 3), padding='same'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.ReLU(),
            tf.keras.layers.Conv2D(filters=self.num_filters, kernel_size=(3, 3), padding='same'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.ReLU()
        ])

    def call(self, inputs, *args, **kwargs):
        inputs = self.ops(inputs)
        return inputs


class ConvolutionalBlock2D(tf.keras.layers.Layer):
    def __init__(self, num_filters, kernel_size=3, stride=1, padding='same', dilation_rate=1, activation='relu',
                 use_bias=True, batch_normalization=False, block_size=2, name='conv_block', **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation_rate = dilation_rate
        self.activation = activation
        self.use_bias = use_bias
        self.batch_normalization = batch_normalization
        self.block_size = block_size

        self.__init__ops()

    def __init__ops(self):
        ops_list = []
        for i in range(self.block_size):
            ops_list.append(tf.keras.layers.Conv2D(
                filters=self.num_filters,
                kernel_size=(self.kernel_size, self.kernel_size),
                strides=(self.stride, self.stride),
                padding=self.padding,
                use_bias=self.use_bias,
                dilation_rate=self.dilation_rate,
                name='{0}_conv_{1}'.format(self.name, i)
            ))
        if self.activation:
            ops_list.append(ACTIVATION_LAYERS_MAP[self.activation](name='{0}_activation_{1}'.format(self.name, i)))
        if self.batch_normalization:
            ops_list.append(tf.keras.layers.BatchNormalization(name='{0}_bn_{1}'.format(self.name, i)))
        self.ops_list = ops_list
        self.ops = tf.keras.Sequential(ops_list, name='{0}_ops'.format(self.name))

    def call(self, inputs, *args, **kwargs):
        inputs = self.ops(inputs)
        return inputs


class BaseBlock:
    def __init__(self, num_filters, kernel_size=3, stride=1, pool_size=2, padding='same', dilation_rate=1,
                 activation='relu', use_bias=None, batch_normalization=False, block_size=2, name='base_block',
                 sampling=None, **kwargs):
        self.name = name
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.pool_size = pool_size
        self.padding = padding
        self.dilation_rate = dilation_rate
        self.activation = activation
        self.use_bias = (not batch_normalization) if use_bias is None else use_bias
        self.batch_normalization = batch_normalization
        self.block_size = block_size
        self.sampling = sampling

        self.ops = None
        self._init__sampling_ops()
        self._init__ops()

    def _check_adding_bn_activation(self, ops_list):
        if self.batch_normalization:
            ops_list.append(tf.keras.layers.BatchNormalization(name='{0}_bn'.format(self.name)))
        if self.activation:
            ops_list.append(ACTIVATION_LAYERS_MAP[self.activation](name='{0}_activation'.format(self.name)))

    @abc.abstractmethod
    def _init__sampling_ops(self):
        pass

    @abc.abstractmethod
    def _init__ops(self):
        pass

    def __call__(self, inputs, *args, **kwargs):
        inputs = self.ops(inputs)
        return inputs


class EncoderBlock(BaseBlock):
    DOWN_SAMPLING_LAYERS_MAP = {
        'max': lambda pool_size, name: tf.keras.layers.MaxPooling2D(
            pool_size=(pool_size, pool_size),
            name='{0}_max_pool'.format(name)
        ),
        'avg': lambda pool_size, name: tf.keras.layers.AveragePooling2D(
            pool_size=(pool_size, pool_size),
            name='{0}_avg_pool'.format(name)
        ),
    }

    def __init__(self, num_filters, sampling='max', name='encoder_block', **kwargs):
        super().__init__(
            num_filters=num_filters,
            sampling=sampling,
            name=name,
            **kwargs
        )

    def _init__sampling_ops(self):
        if self.sampling:
            self.sampling_ops = EncoderBlock.DOWN_SAMPLING_LAYERS_MAP[self.sampling](
                pool_size=self.pool_size,
                name='{0}_down_sampling'.format(self.name)
            )
        else:
            ops_list = [tf.keras.layers.Conv2D(
                filters=self.num_filters,
                kernel_size=(self.pool_size, self.pool_size),
                strides=(self.pool_size, self.pool_size),
                padding='valid',
                use_bias=self.use_bias,
                name='{0}_conv_pool'.format(self.name)
            )]
            self._check_adding_bn_activation(ops_list=ops_list)
            self.sampling_ops = tf.keras.Sequential(ops_list, name='{0}_sampling_ops'.format(self.name))

    def _init__ops(self):
        self.ops_list = ConvolutionalBlock2D(
            num_filters=self.num_filters,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation_rate=self.dilation_rate,
            activation=self.activation,
            use_bias=self.use_bias,
            batch_normalization=self.batch_normalization,
            block_size=self.block_size,
            name='{0}_conv_block'.format(self.name)
        ).ops_list


class DecoderBlock(BaseBlock):
    def __init__(self, num_filters, sampling='bilinear', name='decoder_block', **kwargs):
        super().__init__(
            num_filters=num_filters,
            sampling=sampling,
            name=name,
            **kwargs
        )

    def _init__sampling_ops(self):
        if self.sampling:
            self.sampling_ops = tf.keras.layers.UpSampling2D(
                size=(self.pool_size, self.pool_size),
                interpolation=self.sampling,
                name='{0}_{1}'.format(self.name, self.sampling),
            )
        else:
            ops_list = [tf.keras.layers.Conv2DTranspose(
                filters=self.num_filters,
                kernel_size=(self.pool_size, self.pool_size),
                strides=(self.pool_size, self.pool_size),
                padding='same',
                use_bias=self.use_bias,
                name='{0}_trans_conv'.format(self.name)
            )]
            self._check_adding_bn_activation(ops_list=ops_list)
            self.sampling_ops = tf.keras.Sequential(ops_list, name='{0}_sampling_ops'.format(self.name))

    def _init__ops(self):
        self.output_ops = ConvolutionalBlock2D(
            num_filters=self.num_filters,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation_rate=self.dilation_rate,
            activation=self.activation,
            use_bias=self.use_bias,
            batch_normalization=self.batch_normalization,
            block_size=self.block_size,
            name='{0}_conv_block_1'.format(self.name)
        ).ops_list

    def __call__(self, inputs, *args, **kwargs):
        inputs, skip_connection = inputs
        inputs = self.sampling_ops(inputs)
        if skip_connection is not None:
            inputs = tf.concat(
                values=[inputs, skip_connection],
                axis=-1,
                name='{0}_concat'.format(self.name)
            )
        inputs = self.output_ops(inputs)
        return inputs


class OutputConvolution2D(tf.keras.layers.Layer):
    def __init__(self, num_classes, kernel_size=1, stride=1, padding='same', name="output_conv", use_bias=True,
                 activation='softmax', **kwargs):
        super(OutputConvolution2D, self).__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.use_bias = use_bias
        self.activation = activation

        self.__init__ops()

    def __init__ops(self):
        ops_list = [tf.keras.layers.Conv2D(
            filters=self.num_classes,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding=self.padding,
            use_bias=self.use_bias,
            name='{0}_conv'.format(self.name)
        )]
        if self.activation:
            ops_list.append(ACTIVATION_LAYERS_MAP[self.activation](name='{0}_activation'.format(self.name)))
        self.ops = tf.keras.Sequential(ops_list, name='{0}_ops'.format(self.name))

    def call(self, inputs, *args, **kwargs):
        inputs = self.ops(inputs)
        return inputs
