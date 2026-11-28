import os

# CT
KITS_LABEL_MODE = {
    'original': [],
}

# CT + MRI
AMOS_LABEL_MODE = {
    'original': [],
}

# MRI
ACDC_LABEL_MODE = {
    'original': [],
}

BRATS_LABEL_MODE = {
    'original': [],
    'necrotic': [1, ],
    'edema': [2, ],
    'enhance': [3, ],
    'core': [1, 3],
    'whole': [1, 2, 3]
}

TRAIN = 'train'
EVAL = 'eval'
TEST = 'test'
SLICE_KEEP_BG = 0.2

DATA_PATH = os.getenv('DATA_PATH')
U_NET_WEIGHTS_PATH = os.getenv('U_NET_WEIGHTS_PATH')
U_NET_WEIGHTS_PATH_GENERATED = os.getenv('U_NET_WEIGHTS_PATH_GENERATED')
MODELS_PATH = os.getenv('MODELS_PATH')
RESULTS_PATH = os.getenv('RESULTS_PATH')
TFRECORDS_PATH = os.getenv('TFRECORDS_PATH')
BUILD_RESULTS_PATH = os.getenv('BUILD_RESULTS_PATH')
for path in [RESULTS_PATH, BUILD_RESULTS_PATH]:
    if path and not os.path.exists(path):
        os.makedirs(path)

BBOX_DICT_FILENAME = 'bbox_dict.json'
STANDARDIZE_DICT_FILENAME = 'standardize_dict.json'

KITS_LBL_DATA_TYPE = 'segmentation'
KITS_DATA_TYPES = ['imaging']

AMOS_LBL_DATA_TYPE = 'labels'
AMOS_DATA_TYPES = ['images']

ACDC_LBL_DATA_TYPE = '_gt'
ACDC_DATA_TYPES = ['']

BRATS_LBL_DATA_TYPE = 'seg'
BRATS_DATA_TYPES = ['t2f', 't1c']  # ['flair' / 't2f', 't1' / 't1n', 't1ce' / 't1c', 't2' / 't2w']

WIDTH, HEIGHT, DEPTH = 240, 240, 155
CROP_SIZE = 128
IMAGE_SIZE = (WIDTH, HEIGHT)
NUM_CHANNELS = len(BRATS_DATA_TYPES)
NUM_CLASSES = 4
PATCH_SIZE_3D = (32, 128, 128)

# 3D-specific configuration
IS_3D = True


class TFRecordFields:
    height = 'image/height'
    width = 'image/width'
    channels = 'image/channels'
    classes = 'image/classes'
    label = 'image/label'
    filename = 'image/filename'
    source_id = 'image/source_id'
    image = 'image/encoded'


class TFRecordFields3D:
    depth = 'image/depth'
    height = 'image/height'
    width = 'image/width'
    channels = 'image/channels'
    classes = 'image/classes'
    filename = 'image/filename'
    case_id = 'image/case_id'
    source_id = 'image/source_id'
    fold = 'image/fold'
    spacing = 'image/spacing'
    image = 'image/encoded'
    label = 'image/label'


class BBoxStats:
    x_min = 'x_min'
    x_max = 'x_max'
    y_min = 'y_min'
    y_max = 'y_max'
    num_volumes = 'num_volumes'


class StandardizeStats:
    mean = 'mean'
    std = 'std'
