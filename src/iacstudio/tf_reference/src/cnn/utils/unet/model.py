import copy
import tensorflow as tf

from src.cnn.utils.unet.modules import EncoderBlock, DecoderBlock, ConvolutionalBlock2D, NestedConvolutionalBlock2D
from src.cnn.utils.unet.backbone_factory import get_backbone


class BaseUNet:
    def __init__(self, num_filters_list, num_classes, encoder_block_size=2, decoder_block_size=2,
                 activation='relu', output_activation='softmax', batch_normalization=True, pool_method='max',
                 unpool_method='bilinear', backbone_name=None, weights='imagenet', freeze_backbone=True,
                 freeze_bn=True, name='unet', cells=None, avg_input=True, no_betas=False, nested_u_net=False):
        """
        Create base U-net model operations.
        get_model_logits(): Returns logits (after all UNet ops) for passed inputs_tensor.

        Args:
            num_filters_list:       A list that defines the number of filters at each network level (for both
                                    up- and down- sampling, respectively). The length of the list is the depth of
                                    the network. For example `[64, 128, 256, 512]`.
            num_classes:            The number of output model's channels.
            encoder_block_size:     The number of convolutional layers in encoder (down-sampling) block.
                                    Default: `2`.
            decoder_block_size:     The number of convolutional layers in decoder (up-sampling) block.
                                    Default: `2`.
            activation:             An activation function using in convolutional layers. If you don't specify
                                    anything (None), no activation is applied. For more information, see the
                                    documentation tf.keras.activations.
                                    Most popular supported functions: `relu`, `elu`, `leakyrelu`, `prelu`.
                                    Default: `relu`.
            output_activation:      An activation function using on the last network layer. If you don't specify
                                    anything (None), then linear activation is applied.
                                    Supported/suggested functions: `softmax`,`sigmoid` and linear activation for `None`.
                                    Default: `softmax`.
            batch_normalization:    Use batch normalization in convolutional blocks.
                                    Default: `False`.
            pool_method:            Down-sampling strategy.
                                    Supported: `max` (`tf.keras.layers.MaxPooling2D`),
                                    `avg` (`tf.keras.layers.AveragePooling2D`), `None` (for stride strategy in
                                    `tf.keras.layers.Conv2D` + batch normalization + activation function).
                                    Default: `max`.
            unpool_method:          Up-sampling strategy.
                                    Supported: `bilinear` (`tf.keras.layers.UpSampling2D` with bilinear interpolation),
                                    `nearest` (`tf.keras.layers.UpSampling2D` with nearest interpolation), `None` (for
                                    `tf.keras.layers.Conv2DTranspose` + batch normalization + activation function).
                                    Default: `bilinear`.
            name:                   Prefix of the created blocks and its layers.
            backbone_name:          The name of the base encoding model, one of the `tensorflow.keras.applications`
                                    class.
                                    Supported: `VGG16`, `VGG19`, `ResNet50`, `DenseNet121`, `EfficientNetB[0-7]`,
                                    `None` (no backbone).
                                    Default: `None`.
            weights:                Only used when a supported backbone name is defined (`backbone_name` is not `None`).
                                    Supported: `None` (random initializer), `imagenet` (weights for ImageNet),
                                    `any path` to the weights file.
                                    Default: `imagenet`.
            freeze_backbone:        Only used when a supported backbone name is defined (`backbone_name` is not `None`).
                                    Freeze the weights for the backbone encoder model.
                                    Default: `True`.
            freeze_bn:              Only used when a supported backbone name is defined (`backbone_name` is not `None`).
                                    Freeze the batch normalization layers for the backbone encoder model.
                                    Default: `True`.
        """
        self.num_filters_list = num_filters_list
        self.num_classes = num_classes
        self.encoder_block_size = encoder_block_size
        self.decoder_block_size = decoder_block_size
        self.depth = len(num_filters_list)

        self.activation = activation
        self.output_activation = output_activation
        self.batch_normalization = batch_normalization
        self.pool_method = pool_method
        self.unpool_method = unpool_method
        self.backbone_name = backbone_name
        self.weights = weights
        self.freeze_backbone = freeze_backbone
        self.freeze_bn = freeze_bn
        self.name = name
        self.avg_input = avg_input
        self.no_betas = no_betas

        self.nested_u_net = nested_u_net
        self.cells = cells

    def get_model(self, input_tensor):
        flag = False
        features = None
        _depth = self.depth
        skip_connections = []

        if self.avg_input and input_tensor.shape[-1] != 3:
            flag = True
            input_parsing = tf.keras.layers.Conv2D(
                filters=3,
                kernel_size=(1, 1),
                strides=(1, 1),
                padding='same',
                use_bias=False,
                name='{0}_input_parsing'.format(self.name)
            )(input_tensor)
            input_tensor = tf.keras.Input(shape=(input_tensor.shape[1], input_tensor.shape[2], 3))

        # ENCODER
        if self.backbone_name:
            _extra = 0
            #if 'ConvNeXt' in self.backbone_name:
            #    _extra = 1
            _encoder_depth = 0
            backbone_model = get_backbone(
                backbone_name=self.backbone_name,
                depth=_depth - 1 - _extra,
                weights=self.weights,
                input_tensor=input_tensor,
                freeze=self.freeze_backbone,
                freeze_bn=self.freeze_bn,
                avg_input=self.avg_input
            )
            if flag:
                input_tensor = input_parsing
            skip_connections = backbone_model(input_tensor)
            _encoder_depth = len(skip_connections) + 1 + _extra

            features = skip_connections[-1]
            for i in range(_encoder_depth, _depth):
                _block = EncoderBlock(
                    num_filters=self.num_filters_list[i],
                    block_size=self.encoder_block_size,
                    activation=self.activation,
                    sampling=self.pool_method,
                    batch_normalization=self.batch_normalization,
                    name='{0}_encoder_block_{1}'.format(self.name, i)
                )
                for op in _block.ops_list:
                    features = op(features)
                skip_connections.append(features)
        else:
            _block = ConvolutionalBlock2D(
                num_filters=self.num_filters_list[0],
                block_size=self.encoder_block_size,
                activation=self.activation,
                batch_normalization=self.batch_normalization,
                name='{0}_encoder_block_0'.format(self.name)
            )
            if flag:
                input_tensor = input_parsing
            features = input_tensor
            for op in _block.ops_list:
                features = op(features)
            for i in range(1, self.depth):
                _block = EncoderBlock(
                    num_filters=self.num_filters_list[i],
                    block_size=self.encoder_block_size,
                    activation=self.activation,
                    sampling=self.pool_method,
                    batch_normalization=self.batch_normalization,
                    name='{0}_encoder_block_{1}'.format(self.name, i)
                )
                features = _block.sampling_ops(features)
                for op in _block.ops_list:
                    features = op(features)
                skip_connections.append(features)

        # DECODER
        _num_filters_list = self.num_filters_list[:-1][::-1]
        skip_connections = skip_connections[:-1][::-1]
        _decoder_depth = len(skip_connections)

        if self.nested_u_net:
            tmp_skip_connections, result_skip_connections = {}, []
            for i, skip_connection in enumerate(skip_connections):
                output_num_filters = skip_connection.shape[-1]
                tmp_skip_connections[i] = []
                if not i:
                    tmp_skip_connections[i].append(skip_connection)
                    """
                    skip_connection = NestedConvolutionalBlock2D(
                        num_filters=_num_filters_list[i],
                        name='{0}_nested_skip_connection_{1}'.format(self.name, i)
                    )(skip_connection)
                    tmp_skip_connections[i].append(skip_connection)
                    """
                else:
                    for j, _tmp in enumerate(tmp_skip_connections[i - 1]):
                        _tmp = tf.keras.layers.UpSampling2D(
                            name='{0}_nested_skip_connection_{1}_up_{2}'.format(self.name, i, j)
                        )(_tmp)
                        tmp_skip_connections[i].append(skip_connection)
                        skip_connection = tf.keras.layers.Concatenate(axis=-1)([skip_connection, _tmp])
                        skip_connection = NestedConvolutionalBlock2D(
                            num_filters=_num_filters_list[i],
                            name='{0}_nested_skip_connection_{1}_conv_{2}'.format(self.name, i, j)
                        )(skip_connection)
                    tmp_skip_connections[i].append(skip_connection)
                skip_connection = tf.keras.layers.Conv2D(
                    filters=output_num_filters,
                    kernel_size=1,
                    name='{0}_nested_skip_connection_{1}_output'.format(self.name, i)
                )(skip_connection)
                result_skip_connections.append(skip_connection)
            skip_connections = result_skip_connections

        for i, skip_connection in enumerate(skip_connections):
            _c = self.cells[i] if self.cells else (None, None, None)
            if len(_c) == 1:
                cell, alphas_weights, betas_weights = _c[0], None, None
            else:
                if self.no_betas:
                    cell, alphas_weights = _c
                    betas_weights = None
                else:
                    cell, alphas_weights, betas_weights = _c
            _block = DecoderBlock(
                num_filters=_num_filters_list[i],
                block_size=self.decoder_block_size,
                activation=self.activation,
                sampling=self.unpool_method,
                batch_normalization=self.batch_normalization,
                name='{0}_decoder_block_{1}'.format(self.name, i)
            )
            if cell is not None:
                features = _block.sampling_ops(features)
                _conv = tf.keras.layers.Conv2D(
                    filters=features.shape[-1] + skip_connection.shape[-1],
                    kernel_size=1,
                    strides=1,
                    padding='same',
                    activation='relu',
                    use_bias=False,
                    name='output_conv_cell_{0}'.format(i)
                )
                if alphas_weights is not None and betas_weights is not None:
                    features = cell([features, skip_connection, alphas_weights, betas_weights])
                elif alphas_weights is not None:
                    features = cell([features, skip_connection, alphas_weights])
                else:
                    features = cell([features, skip_connection])
                features = _conv(features)
                for op in _block.output_ops:
                    features = op(features)
            else:
                features = _block.sampling_ops(features)
                features = tf.keras.layers.Concatenate(axis=-1)([features, skip_connection])
                for op in _block.output_ops:
                    features = op(features)

        for i in range(_decoder_depth, _depth - 1):
            _block = DecoderBlock(
                num_filters=_num_filters_list[i],
                block_size=self.decoder_block_size,
                activation=self.activation,
                sampling=self.unpool_method,
                batch_normalization=self.batch_normalization,
                name='{0}_decoder_block_{1}'.format(self.name, i)
            )
            features = _block.sampling_ops(features)
            for op in _block.output_ops:
                features = op(features)

        if self.backbone_name and 'ConvNeXt' in self.backbone_name:
            features = tf.keras.layers.UpSampling2D(
                size=(2, 2),
                interpolation='bilinear',
                name='{0}_{1}'.format(self.name, 'bilinear')
            )(features)

        features = tf.keras.layers.Conv2D(
            filters=self.num_classes,
            kernel_size=(1, 1),
            activation=self.output_activation,
            name='{0}_outputs'.format(self.name)
        )(features)
        return features
