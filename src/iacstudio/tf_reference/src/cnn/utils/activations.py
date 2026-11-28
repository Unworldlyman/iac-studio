import tensorflow as tf


ACTIVATION_LAYERS_MAP = {
    'relu':
        lambda name: tf.keras.layers.ReLU(name=name),
    'elu':
        lambda name: tf.keras.layers.ELU(name=name),
    'leakyrelu':
        lambda name: tf.keras.layers.LeakyReLU(name=name),
    'prelu':
        lambda name: tf.keras.layers.PReLU(name=name),
    'softmax':
        lambda name: tf.keras.layers.Softmax(name=name),
    'sigmoid':
        lambda name: tf.keras.layers.Activation('sigmoid', name=name)
}
