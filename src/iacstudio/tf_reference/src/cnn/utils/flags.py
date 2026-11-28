from absl import flags

flags.DEFINE_bool('upload_to_s3', False,
                  "Uploading data to AWS S3 for training in AWS SageMaker containers.")
flags.DEFINE_bool('generated_network', True,
                  "Eval model flag for create model based on simple U-Net or U-Net with generated cells.")
flags.DEFINE_bool('profiler', False,
                  "Turning on the profiler for the first few steps to evaluate the performance of the implementation.")
flags.DEFINE_bool('darts_second_order', False,
                  "Gradient calculation based on the second order method presented in DARTS publication.")
flags.DEFINE_bool('batch_normalization', True,
                  "Use batch normalization in convolutional blocks.")
flags.DEFINE_bool('freeze_backbone', True,
                  """Only used when a supported backbone name is defined (`backbone_name` is not `None`). Freeze the 
                  weights for the backbone encoder model.""")
flags.DEFINE_bool('freeze_bn', True,
                  """Only used when a supported backbone name is defined (`backbone_name` is not `None`). Freeze the 
                  batch normalization layers for the backbone encoder model.""")
flags.DEFINE_bool('initialize_alphas', True,
                  """The value responsible for initializing the architecture parameters with random values 
                  (`1e-3 * tf.random_normal_initializer()`). Usually set to `False` when clone of this network is 
                  created.""")
flags.DEFINE_bool('pass_cells', True,
                  "If the parameter is `True`, cells are passed to the U-Net model to look up their architecture.")
flags.DEFINE_bool('init_cells', True,
                  "If the parameter is `True`, cells ops are initialized.")
flags.DEFINE_bool('freeze_u_net', True,
                  "Freeze U-net weights during learning.")
flags.DEFINE_bool('shuffle', True,
                  "If the parameter is `True`, dataset shuffling every epoch.")
flags.DEFINE_bool('stratify_split', False,
                  "Use class-aware stratified case splitting for the 3D TFRecord builder.")
flags.DEFINE_bool('use_dataset_3d_config', True,
                  "Use dataset-specific 3D runtime configs for patch size, batch size and related stage parameters.")
flags.DEFINE_bool('iac_train_use_adamw', False,
                  "Use AdamW instead of Adam for final 3D IAC cell training.")
flags.DEFINE_bool('iac_train_use_cosine_decay', True,
                  "Use warmup plus cosine decay learning rate schedule for final 3D IAC cell training.")
flags.DEFINE_bool('iac_train_early_stopping', True,
                  "Enable EarlyStopping for final 3D IAC cell training.")
flags.DEFINE_bool('enable_cos_power_annealing', True,
                  "Flag responsible for enabling Cosine Power Annealing learning rate.")
flags.DEFINE_float('learning_rate', 0.025,
                   "The learning rate value for optimizer.")
flags.DEFINE_float('min_learning_rate', 0.001,
                   "The minimal learning rate value for optimizer.")
flags.DEFINE_float('momentum', 0.9,
                   "The momentum value for optimizer.")
flags.DEFINE_float('weight_decay', 3e-4,
                   "The weight_decay value for optimizer.")
flags.DEFINE_float('iac_train_learning_rate', 1e-4,
                   "Initial learning rate for final 3D IAC cell training.")
flags.DEFINE_float('iac_train_min_learning_rate', 1e-5,
                   "Minimum learning rate for final 3D IAC cosine decay.")
flags.DEFINE_float('iac_train_weight_decay', 0.0,
                   "AdamW weight decay for final 3D IAC cell training.")
flags.DEFINE_float('iac_train_warmup_fraction', 0.1,
                   "Fraction of final 3D IAC training steps used for learning-rate warmup.")
flags.DEFINE_float('iac_train_plateau_factor', 0.5,
                   "Learning-rate reduction factor for final 3D IAC ReduceLROnPlateau.")
flags.DEFINE_float('iac_train_plateau_min_delta', 1e-4,
                   "Minimum val_loss improvement required by final 3D IAC ReduceLROnPlateau.")
flags.DEFINE_float('validation_part', 0.1,
                   """The value that represents the part of the dataset that will be generated as a validation dataset. 
                   For model search, this value should be equal to `0.5`, because both sets should be equal.""")
flags.DEFINE_integer('batch_size', 96,
                     "The size of data batch for train.")
flags.DEFINE_integer('volumes_start', 14,
                     "The index of starting slice in BraTS data.")
flags.DEFINE_integer('num_volumes', 128,
                     "The number of slices getting from one BraTS data study.")
flags.DEFINE_integer('epochs', 100,
                     "The number of training epochs.")
flags.DEFINE_integer('train_cases', 6,
                     "Number of 3D cases used for the training split in the small-data pipeline.")
flags.DEFINE_integer('eval_cases', 2,
                     "Number of 3D cases used for the validation split in the small-data pipeline.")
flags.DEFINE_integer('test_cases', 2,
                     "Number of 3D cases used for the test split in the small-data pipeline.")
flags.DEFINE_integer('patch_depth', 32,
                     "Depth of 3D training/evaluation patches.")
flags.DEFINE_integer('patch_height', 128,
                     "Height of 3D training/evaluation patches.")
flags.DEFINE_integer('patch_width', 128,
                     "Width of 3D training/evaluation patches.")
flags.DEFINE_integer('num_filters', 16,
                     "The number of filters on first cell.")
flags.DEFINE_integer('iac_3d_bottleneck_divisor', 1,
                     "Divisor for internal 3D IAC channels. 1 disables channel bottleneck inside the selected cell width mode.")
flags.DEFINE_string('iac_3d_cell_width_mode', 'skip',
                    "3D IAC cell width mode: skip keeps internal width equal to decoder skip width and output 2F; legacy keeps older F/2 cell width.")
flags.DEFINE_string('iac_cell_type', 'iac',
                    "Final 3D skip-fusion type: iac uses a genotype DAG; adapter_only keeps only pointwise pre/post adapters.")
flags.DEFINE_integer('num_filters_multiplier', 3,
                     "The value that represents the multiplier for the number of filters per next cell.")
flags.DEFINE_integer('num_layers', 8,
                     "The number of cells that make up the network.")
flags.DEFINE_integer('num_nodes', 4,
                     "The number of nodes in cell.")
flags.DEFINE_integer('num_reduction_nodes', 4,
                     "The number of node's cell that make up (by concatenation) the output for this cell.")
flags.DEFINE_integer('num_classes', 10,
                     "The number of classes for the model being trained.")
flags.DEFINE_integer('encoder_block_size', 2,
                     "The number of convolutional layers in encoder (down-sampling) block.")
flags.DEFINE_integer('decoder_block_size', 2,
                     "The number of convolutional layers in decoder (up-sampling) block.")
flags.DEFINE_string('label_mode', 'original',
                    """The label mode for the list of supported datasets (and their description) see 
                    `src.cnn.utils.dataset.consts`.""")
flags.DEFINE_string('activation', 'relu',
                    """An activation function using in convolutional layers. If you don't specify anything (None), no 
                    activation is applied. For more information, see the documentation tf.keras.activations. Most 
                    popular supported functions: `relu`, `elu`, `leakyrelu`, `prelu`.""")
flags.DEFINE_string('output_activation', 'softmax',
                    """An activation function using on the last network layer. If you don't specify anything (None), 
                    then linear activation is applied. Supported/suggested functions: `softmax`,`sigmoid` and linear 
                    activation for `None`.""")
flags.DEFINE_string('pool_method', 'max',
                    """Down-sampling strategy. Supported: `max` (`tf.keras.layers.MaxPooling2D`), `avg` 
                    (`tf.keras.layers.AveragePooling2D`), `None` (for stride strategy in `tf.keras.layers.Conv2D` + 
                    batch normalization + activation function).""")
flags.DEFINE_string('unpool_method', 'bilinear',
                    """Up-sampling strategy. Supported: `bilinear` (`tf.keras.layers.UpSampling2D` with bilinear 
                    interpolation), `nearest` (`tf.keras.layers.UpSampling2D` with nearest interpolation), `None` (for
                    `tf.keras.layers.Conv2DTranspose` + batch normalization + activation function).""")
flags.DEFINE_string('backbone_name', None,
                    """The name of the base encoding model, one of the `tensorflow.keras.applications` class. Supported: 
                    `VGG16`, `VGG19`, `ResNet50`, `DenseNet121`, `EfficientNetB[0-7]`, `None` (no backbone).""")
flags.DEFINE_string('weights', 'imagenet',
                    """Only used when a supported backbone name is defined (`backbone_name` is not `None`). Supported: 
                    `None` (random initializer), `imagenet` (weights for ImageNet), `any path` to the weights file.""")
flags.DEFINE_string('unet_weights', None,
                    "The weights for full u-net model. Default: `None`.")
flags.DEFINE_string('data_path', '/data/',
                    "The path to directory, where train and eval tfrecords are stored.")
flags.DEFINE_string('tfrecords_path', '/tfrecords/',
                    "The path to directory, where train and eval tfrecords are stored.")
flags.DEFINE_string('tfrecords_3d_subdir', 'auto',
                    "3D TFRecords subdirectory name. Use `auto`, `tfrecords-3d`, or `tfrecords-3d-small`.")
flags.DEFINE_string('results_path', None,
                    "The path to directory, where training data: checkpoints, tensorboard stats will be saved.")
flags.DEFINE_string('dataset_3d_config_dir', None,
                    "Optional directory containing per-dataset 3D runtime config JSON files.")
flags.DEFINE_string('name', 'search_network',
                    "The prefix for naming all network components.")
flags.DEFINE_string('genotype', None,
                    "The genotype of generated cells. Cells format must match this implementation format.")
flags.DEFINE_string('instance_type', 'local',
                    "The AWS instance type name.")
flags.DEFINE_string('region_name', 'eu-west-1',
                    "The AWS region name.")
flags.DEFINE_string('role', None,
                    "The AWS arn role.")
flags.DEFINE_string('search_mode', 'lth',
                    "3D IAC search mode. Supported: `lth`, `shapley`, `base`.")
flags.DEFINE_integer('search_warmup_epochs', 1,
                     "Number of warm-up epochs before enabling architecture updates in 3D IAC search.")
flags.DEFINE_integer('iac_train_early_stopping_patience', 60,
                     "EarlyStopping patience for final 3D IAC cell training.")
flags.DEFINE_integer('iac_train_plateau_patience', 20,
                     "ReduceLROnPlateau patience for final 3D IAC cell training.")
flags.DEFINE_integer('eval_latency_runs', 20,
                     "Number of repeated patch-level inference runs used to estimate 3D evaluation latency.")
flags.DEFINE_string('dataset_names', 'acdc_2017,amos_2022,brats_2023,kits_2023',
                    "Comma-separated dataset names used by the 3D training/search entrypoints.")
flags.DEFINE_string('evaluation_methods', 'reference,lth,shapley,base',
                    "Comma-separated 3D nnU-Net methods evaluated by the patient-level evaluation scripts.")
flags.DEFINE_string('iac_variant_name', 'manual',
                    "Name of the 3D IAC experiment variant used in result directories.")
flags.DEFINE_string('iac_variant_names', 'lth,shapley,base',
                    "Comma-separated 3D IAC variant names used by helper scripts operating on multiple variants.")
flags.DEFINE_string('iac_search_variant_name', None,
                    "Optional 3D IAC search variant used only for loading search init weights. Defaults to --iac_variant_name.")
flags.DEFINE_string('genotype_path', None,
                    "Optional path to a text file containing a serialized genotype.")
flags.DEFINE_string('iac_train_lr_schedule', 'plateau',
                    "Learning-rate schedule for final 3D IAC training: `constant`, `cosine`, or `plateau`.")
flags.DEFINE_string('iac_train_augmentation_mode', 'light',
                    "Augmentation preset for final 3D IAC training: `none`, `light`, or `full`.")
flags.DEFINE_float('eval_overlap', 0.5,
                   "Sliding-window overlap used during full-volume 3D evaluation.")
flags.DEFINE_integer('review_export_cases', 5,
                     "Maximum number of 3D test cases exported per dataset/method for manual review.")
