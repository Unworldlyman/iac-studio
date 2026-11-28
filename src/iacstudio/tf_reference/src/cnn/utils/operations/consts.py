from collections import namedtuple

PRIMITIVES = [
    'none',
    'skip_connect',
    'max_pool_3x3',
    'avg_pool_3x3',
    'conv_3x3',
    'conv_5x5',
    'conv_7x7',
    'dil_conv_3x3',
    'dil_conv_5x5',
    'conv_7x1_1x7',
    'sep_conv_3x3',
    'sep_conv_5x5',
    'sep_conv_7x7'
]

SHARP_DARTS_PRIMITIVES = [
    'none',
    'skip_connect',
    'max_pool_3x3',
    'avg_pool_3x3',
    'dil_conv_3x3',
    'sep_conv_3x3',
    'flood_conv_3x3',
    'dil_flood_conv_3x3',
    'choke_conv_3x3',
    'dil_choke_conv_3x3',
]

"""
DARTS_PRIMITIVES = [
    'none',
    'skip_connect',
    'max_pool_3x3',
    'avg_pool_3x3',
    'conv_3x3',
    'conv_5x5',
    'conv_7x7',
    'dil_conv_3x3',
    'dil_conv_5x5',
    'sep_conv_3x3',
    'sep_conv_5x5',
    'sep_conv_7x7',
    'conv_7x1_1x7',
]
"""
DARTS_PRIMITIVES = [
    # 'none',
    'skip_connect',
    'max_pool_3x3',
    'avg_pool_3x3',
    'dil_conv_3x3',
    'dil_conv_5x5',
    'sep_conv_3x3',
    'sep_conv_5x5',
]


PRIMITIVES = DARTS_PRIMITIVES

CELL_OP_THRESHOLD = 0.3
CHANNEL_PROPORTION_COEFFICIENT = 1
# iacstudio: multiplier of the inner width of the 2D cells (num_filters // 4 upstream, i.e. 1/8 of the skip channels in
# the 2D nnU-Net); the cell output width is unchanged. 1 = reference code. Set by the iacstudio driver.
CELL_WIDTH_MULTIPLIER_2D = 1
# iacstudio: number of highest-resolution skip levels of the 2D nnU-Net without a cell (plain concatenation there);
# 0 = a cell on every level (reference code). Set by the iacstudio driver.
NO_CELL_TOP_LEVELS_2D = 0
# iacstudio: edge (beta) normalisation; 'capped_tan' = StrengthEdgeWeightLayer + CustomSoftmaxLayer as in the 2024 code
# used for the IEEE Access paper, 'softmax' = masked softmax of the current code. Set by the iacstudio driver.
BETA_NORMALIZATION = 'softmax'

Genotype = namedtuple('Genotype', 'normal normal_concat')
