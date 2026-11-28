import tensorflow as tf

from tensorflow import keras
from keras.applications import *

from src.cnn.utils.unet.candidates import CANDIDATES_FN_MAP


def __get_network_depth(candidate, depth):
    return min(len(candidate), depth)


def __freeze_model(model, freeze_bn=False, avg_input=False):
    if freeze_bn:
        for layer in model.layers:
            if "input" in layer.name and avg_input:
                continue
            else:
                layer.trainable = False
    else:
        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = True
            else:
                layer.trainable = False
    return model


def __get_backbone_graph(backbone_name, weights, input_tensor):
    backbone_fn = eval(backbone_name)
    return backbone_fn(
        include_top=False,
        weights=weights,
        input_tensor=input_tensor,
        pooling=None,
    )


def __get_skip_connections(backbone_candidate, backbone_graph, network_depth):
    skip_connections = []
    for i in range(network_depth):
        skip_connections.append(
            backbone_graph.get_layer(backbone_candidate[i]).output
        )
    return skip_connections


def __create_keras_model(inputs, outputs, name, freeze, freeze_bn, avg_input):
    model = tf.keras.models.Model(
        inputs=inputs,
        outputs=outputs,
        name='{0}_backbone'.format(name)
    )
    return __freeze_model(model=model, freeze_bn=freeze_bn, avg_input=avg_input) if freeze else model


def get_backbone(backbone_name, depth, weights, input_tensor, freeze, freeze_bn, avg_input):
    """
    Generate specified encoder model based on `tensorflow.keras.applications`.

    Args:
        backbone_name:  The name of the base encoding model, one of the `tensorflow.keras.applications` class.
                        Supported models: `VGG16`, `VGG19`, `ResNet50`, `DenseNet121`, `EfficientNetB[0-7]`.
        depth:          Encoder depth, in other words number of encoded feature maps.
        weights:        Supported: `None` (random initializer), `imagenet` (weights for ImageNet),
                        `any path` to the weights file.
        input_tensor:   The input tensor.
        freeze:         Freeze the weights for the backbone encoder model.
        freeze_bn:      Freeze the batch normalization layers for the backbone encoder model.

    Returns:
        model:          Instance of `keras.models.Model`.
    """
    if backbone_name not in CANDIDATES_FN_MAP:
        raise ValueError('Backbone name [{0}] was not recognized.'.format(backbone_name))
    backbone_candidate = CANDIDATES_FN_MAP[backbone_name]
    network_depth = __get_network_depth(
        candidate=backbone_candidate,
        depth=depth
    )

    backbone_graph = __get_backbone_graph(
        backbone_name=backbone_name,
        weights=weights,
        input_tensor=input_tensor
    )

    skip_connections = __get_skip_connections(
        backbone_candidate=backbone_candidate,
        backbone_graph=backbone_graph,
        network_depth=network_depth
    )

    return __create_keras_model(
        inputs=input_tensor,
        outputs=skip_connections,
        name='{0}_backbone'.format(backbone_name),
        freeze=freeze,
        freeze_bn=freeze_bn,
        avg_input=avg_input
    )
