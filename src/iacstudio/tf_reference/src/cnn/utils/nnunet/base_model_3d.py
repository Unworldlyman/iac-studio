import math

import tensorflow as tf


def _match_spatial_shape_3d(x: tf.Tensor, reference: tf.Tensor, name: str = None) -> tf.Tensor:
    def _resize(inputs):
        tensor, ref = inputs
        tensor_shape = tf.shape(tensor)
        ref_shape = tf.shape(ref)

        size_diff = ref_shape[1:4] - tensor_shape[1:4]
        pad_before = tf.maximum(size_diff // 2, 0)
        pad_after = tf.maximum(size_diff - pad_before, 0)
        tensor = tf.pad(
            tensor,
            paddings=[
                [0, 0],
                [pad_before[0], pad_after[0]],
                [pad_before[1], pad_after[1]],
                [pad_before[2], pad_after[2]],
                [0, 0],
            ],
        )

        tensor_shape = tf.shape(tensor)
        crop_total = tf.maximum(tensor_shape[1:4] - ref_shape[1:4], 0)
        crop_before = crop_total // 2
        begin = tf.stack([0, crop_before[0], crop_before[1], crop_before[2], 0])
        size = tf.stack([
            tensor_shape[0],
            ref_shape[1],
            ref_shape[2],
            ref_shape[3],
            tensor_shape[4],
        ])
        return tf.slice(tensor, begin=begin, size=size)

    return tf.keras.layers.Lambda(_resize, name=name)([x, reference])


def conv_op_3d(x: tf.Tensor, filters: int, kernel_size=3, strides=1, name: str = None) -> tf.Tensor:
    x = tf.keras.layers.Conv3D(
        filters=filters,
        kernel_size=kernel_size,
        strides=strides,
        padding="same",
        use_bias=True,
        name=f"{name}_conv",
    )(x)
    x = tf.keras.layers.GroupNormalization(
        groups=filters,
        axis=-1,
        epsilon=1e-5,
        center=True,
        scale=True,
        name=f"{name}_instance_norm",
    )(x)
    x = tf.keras.layers.LeakyReLU(
        negative_slope=0.01,
        name=f"{name}_leaky_relu",
    )(x)
    return x


def conv_block_3d(x: tf.Tensor, filters: int, kernel_size=3, strides=2, n_convs: int = 2, name: str = None) -> tf.Tensor:
    x = conv_op_3d(
        x=x,
        filters=filters,
        kernel_size=kernel_size,
        strides=strides,
        name=f"{name}_block_0",
    )
    for idx in range(n_convs - 1):
        x = conv_op_3d(
            x=x,
            filters=filters,
            kernel_size=kernel_size,
            strides=1,
            name=f"{name}_block_{idx + 1}",
        )
    return x


class nnUnet3D:
    def __init__(self, num_classes, num_filters_list, strides, kernel_size, n_conv_per_stage, n_conv_per_stage_decoder,
                 name, cells=None):
        self.num_classes = num_classes
        self.num_filters_list = num_filters_list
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

        for idx, (filters, stride, kernel, n_convs) in enumerate(
            zip(self.num_filters_list, self.strides, self.kernel_size, self.n_conv_per_stage)
        ):
            x = conv_block_3d(
                x=x,
                filters=filters,
                kernel_size=kernel,
                strides=stride,
                n_convs=n_convs,
                name=f"{self.name}_encoder_{idx}",
            )
            skips.append(x)

        skips = skips[:-1][::-1]
        features = self.num_filters_list[:-1][::-1]

        for idx, (filters, skip, n_convs) in enumerate(zip(features, skips, self.n_conv_per_stage_decoder)):
            x = tf.keras.layers.Conv3DTranspose(
                filters=filters,
                kernel_size=2,
                strides=2,
                padding="same",
                name=f"{self.name}_decoder_{len(skips) - idx + 1}_transpose",
            )(x)
            x = _match_spatial_shape_3d(
                x=x,
                reference=skip,
                name=f"{self.name}_decoder_{len(skips) - idx + 1}_match_shape",
            )
            if self.cells:
                if len(self.cells[idx]) == 1:
                    cell = self.cells[idx][0]
                    x = cell([x, skip])
                else:
                    cell, alphas_weights, betas_weights = self.cells[idx]
                    x = cell([x, skip, alphas_weights, betas_weights])
            else:
                x = tf.keras.layers.Concatenate(
                    name=f"{self.name}_decoder_{len(skips) - idx + 1}_concatenation",
                )([x, skip])
            x = conv_block_3d(
                x=x,
                filters=filters,
                kernel_size=3,
                strides=1,
                n_convs=n_convs,
                name=f"{self.name}_decoder_{len(skips) - idx}",
            )
            deep_supervision.append(x)

        if len(deep_supervision) > 4:
            deep_supervision = deep_supervision[-4:]
        for stage, ds in enumerate(deep_supervision):
            ds = tf.keras.layers.Conv3D(
                filters=self.num_classes,
                kernel_size=1,
                activation="softmax",
                name=f"{self.name}_activation_{len(deep_supervision) - 1 - stage}",
            )(ds)
            outputs.append(ds)

        return outputs


def build_nnunet_3d(input_shape, num_classes, name="nnunet3d", cells=None):
    inputs = tf.keras.Input(shape=input_shape, name=f"{name}_input")
    min_dim = min(input_shape[:3])
    num_stages = max(5, min(6, int(math.log2(min_dim)) + 1))
    num_filters_list = (32, 64, 128, 256, 320, 320)[:num_stages]
    strides = ((1, 1, 1),) + ((2, 2, 2),) * (num_stages - 1)
    model_builder = nnUnet3D(
        num_classes=num_classes,
        num_filters_list=num_filters_list,
        strides=strides,
        kernel_size=((3, 3, 3),) * num_stages,
        n_conv_per_stage=(2,) * num_stages,
        n_conv_per_stage_decoder=(2,) * (num_stages - 1),
        name=name,
        cells=cells,
    )
    return tf.keras.Model(inputs=inputs, outputs=model_builder.get_model(inputs), name=name)
