import tensorflow as tf


def conv_op(x: tf.Tensor, filters: int, kernel_size: int = 3, strides: int = 1, name: str = None) -> tf.Tensor:
    x = tf.keras.layers.Conv2D(
        filters=filters,
        kernel_size=kernel_size,
        strides=strides,
        padding="same",
        use_bias=True,
        name=f"{name}_conv"
    )(x)
    x = tf.keras.layers.GroupNormalization(
        groups=filters,
        axis=-1,
        epsilon=1e-5,
        center=True,
        scale=True,
        name=f"{name}_instance_norm"
    )(x)
    x = tf.keras.layers.LeakyReLU(
        negative_slope=0.01,
        name=f"{name}_leaky_relu"
    )(x)
    return x


def conv_block(x: tf.Tensor, filters: int, kernel_size: int = 3, strides: int = 2, n_convs: int = 2, name: str = None) -> tf.Tensor:
    x = conv_op(
        x=x,
        filters=filters,
        kernel_size=kernel_size,
        strides=strides,
        name=f"{name}_block_0"
    )
    for idx in range(n_convs - 1):
        x = conv_op(
            x=x,
            filters=filters,
            kernel_size=kernel_size,
            strides=1,
            name=f"{name}_block_{idx + 1}"
        )
    return x


class nnUnet:
    def __init__(self, num_classes, num_filters_list, strides, kernel_size, n_conv_per_stage, n_conv_per_stage_decoder,
                 name, cells):
        self.num_classes = num_classes
        self.num_filters_list = num_filters_list
        self.depth = len(num_filters_list)

        self.strides = strides
        self.kernel_size = kernel_size
        self.n_conv_per_stage = n_conv_per_stage
        self.n_conv_per_stage_decoder = n_conv_per_stage_decoder
        self.name = name

        self.cells = cells

    def get_model(self, input_layer):
        x = input_layer
        skips = []
        outputs = []
        deep_supervision = []

        for idx, (f, stride, kernel, n_convs) in enumerate(zip(self.num_filters_list, self.strides, self.kernel_size, self.n_conv_per_stage)):
            x = conv_block(
                x=x,
                filters=f,
                kernel_size=kernel,
                strides=stride,
                n_convs=n_convs,
                name=f"{self.name}_encoder_{idx}"
            )
            skips.append(x)
        skips = skips[:-1][::-1]
        features = self.num_filters_list[:-1][::-1]

        for idx, (f, skip, n_convs) in enumerate(zip(features, skips, self.n_conv_per_stage_decoder)):
            x = tf.keras.layers.Conv2DTranspose(
                filters=f,
                kernel_size=2,
                strides=2,
                padding="same",
                name=f"{self.name}_decoder_{len(skips) - idx + 1}_transpose"
            )(x)
            if self.cells and self.cells[idx] is not None:  # iacstudio: None = no cell on this level
                if len(self.cells[idx]) == 1:
                    cell = self.cells[idx][0]
                    x = cell([x, skip])
                else:
                    cell, alphas_weights, betas_weights = self.cells[idx]
                    x = cell([x, skip, alphas_weights, betas_weights])
            else:
                x = tf.keras.layers.Concatenate(
                    name=f"{self.name}_decoder_{len(skips) - idx + 1}_concatenation"
                )([x, skip])
            x = conv_block(
                x=x,
                filters=f,
                kernel_size=3,
                strides=1,
                n_convs=n_convs,
                name=f"{self.name}_decoder_{len(skips) - idx}"
            )
            deep_supervision.append(x)

        deep_supervision = deep_supervision[1:]
        scale = 2 ** (len(deep_supervision) - 1)
        for stage, ds in enumerate(deep_supervision):
            ds = tf.keras.layers.Conv2D(
                filters=self.num_classes,
                kernel_size=1,
                activation="softmax",
                name=f"{self.name}_activation_{len(deep_supervision) - 1 - stage}"
            )(ds)
            if stage != len(deep_supervision) - 1:
                ds = tf.keras.layers.UpSampling2D(
                    size=(scale // (stage + 1), scale // (stage + 1)),
                    interpolation="bilinear",
                    name=f"ds_{len(deep_supervision) - 1 - stage}_up"
                )(ds)
            else:
                ds = tf.keras.layers.Identity(
                    name=f"ds_{len(deep_supervision) - 1 - stage}"
                )(ds)
            outputs.append(ds)

        return outputs
