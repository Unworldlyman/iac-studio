CANDIDATES_FN_MAP = {
    'VGG16': ('block2_conv2', 'block3_conv3', 'block4_conv3', 'block5_conv3'),
    'ResNet50': ('conv1_relu', 'conv2_block3_out', 'conv3_block4_out', 'conv4_block6_out', 'conv5_block3_out'),
    # 'MobileNetV3Large': ('re_lu_2', 're_lu_6', 'multiply_1', 'multiply_13', 'multiply_19'),
    'MobileNetV3Large': ('re_lu_1', 're_lu_5', 'activation_1', 'activation_13', 'activation_19'),
    'EfficientNetV2S': ('block1b_add', 'block2b_add', 'block4a_expand_activation', 'block6a_expand_activation', 'top_activation'),
    'EfficientNetV2M': ('block1c_add', 'block2e_add', 'block4a_expand_activation', 'block6a_expand_activation', 'top_activation'),
    # 'ConvNeXtTiny': ('tf.__operators__.add_2', 'tf.__operators__.add_5', 'tf.__operators__.add_14', 'layer_normalization'),
    # 'ConvNeXtSmall': ('tf.__operators__.add_2', 'tf.__operators__.add_5', 'tf.__operators__.add_32', 'layer_normalization'),
    'ConvNeXtTiny': ('convnext_tiny_stem', 'convnext_tiny_downsampling_block_0', 'convnext_tiny_downsampling_block_1', 'convnext_tiny_downsampling_block_2'),
    'ConvNeXtSmall': ('convnext_small_stem', 'convnext_small_downsampling_block_0', 'convnext_small_downsampling_block_1', 'convnext_small_downsampling_block_2'),
    'ConvNeXtBase': ('convnext_base_stem', 'convnext_base_downsampling_block_0', 'convnext_base_downsampling_block_1', 'convnext_base_downsampling_block_2'),
}

