import os

import tensorflow as tf

from absl import app

from src.cnn.utils.flags import *
from src.cnn.utils.utils import SEED, get_last_epoch_weights_path, get_weights_in_dir, set_global_determinism, \
    set_physical_devices
from src.cnn.utils.dataset.consts import EVAL, PATCH_SIZE_3D, RESULTS_PATH, TRAIN
from src.cnn.utils.dataset.dataset_reader_3d import DatasetReader3D
from src.cnn.utils.experiment_config_3d import resolve_stage_runtime
from src.cnn.utils.checkpoints import KeepBestCheckpointOnly
from src.cnn.utils.architecture_compatibility_3d import validate_nnunet_3d_runtime_compatibility
from src.cnn.utils.nnunet.base_model_3d import build_nnunet_3d
from src.cnn.utils.nnunet.loss import build_nnunet_loss
from src.cnn.utils.experiment_manifest_3d import write_experiment_manifest_3d
from src.cnn.utils.runtime_metadata_3d import save_runtime_metadata_3d
from src.cnn.utils.training_logs_3d import build_training_log_callbacks_3d
from src.cnn.utils.tfrecords_3d_paths import get_dataset_plan_path, resolve_tfrecords_3d_subdir

FLAGS = flags.FLAGS
tf.get_logger().setLevel("INFO")
set_physical_devices()
set_global_determinism(seed=SEED)


def build_callbacks(result_path):
    return [
        tf.keras.callbacks.ModelCheckpoint(
            mode='min',
            filepath=os.path.join(result_path, '{val_loss:.3f}_{epoch:02d}.weights.h5'),
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=True,
            save_freq='epoch',
        ),
        *build_training_log_callbacks_3d(result_path),
        KeepBestCheckpointOnly(
            checkpoints_dir=result_path,
            cleanup_interval=5,
        ),
    ]


def _parse_dataset_names():
    return [name.strip() for name in FLAGS.dataset_names.split(',') if name.strip()]


def train_nn(train_data_reader, eval_data_reader, dataset_name, patch_size, num_epochs):
    base_results_path = FLAGS.results_path or RESULTS_PATH or '/tmp/u-net-darts-results'
    result_path = os.path.join(base_results_path, dataset_name, 'nnunet3d', 'trained-u-net')
    os.makedirs(result_path, exist_ok=True)
    validate_nnunet_3d_runtime_compatibility(
        reference_dir=result_path,
        patch_size=patch_size,
        dataset_name=dataset_name,
        stage_name='train_resume',
    )
    save_runtime_metadata_3d(
        result_path=result_path,
        dataset_name=dataset_name,
        stage_name='train',
        patch_size=patch_size,
        batch_size=train_data_reader.get_batch_size(),
        num_channels=train_data_reader.get_num_channels(),
        num_classes=train_data_reader.get_num_classes(),
        augmentation_config=train_data_reader.get_augmentation_config(),
    )

    model = build_nnunet_3d(
        input_shape=patch_size + (train_data_reader.get_num_channels(),),
        num_classes=train_data_reader.get_num_classes(),
        name=f'{FLAGS.name}_{dataset_name}_3d',
    )
    losses, loss_weights, metrics = build_nnunet_loss(
        num_classes=train_data_reader.get_num_classes(),
        ds_depth=4,
        w_dice=0.5,
    )

    initial_epoch = 0
    filenames = get_weights_in_dir(result_path)
    if filenames:
        initial_epoch, weights_path = get_last_epoch_weights_path(filenames=filenames)
        model.load_weights(os.path.join(result_path, weights_path))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4, clipnorm=1.0),
        loss=losses,
        loss_weights=loss_weights,
        metrics=metrics,
    )
    model.fit(
        train_data_reader(),
        initial_epoch=initial_epoch,
        steps_per_epoch=max(1, len(train_data_reader)),
        epochs=num_epochs,
        callbacks=build_callbacks(result_path),
        validation_data=eval_data_reader(),
        validation_steps=max(1, len(eval_data_reader)),
    )
    return model


def train(_):
    for dataset_name in _parse_dataset_names():
        tfrecords_subdir = resolve_tfrecords_3d_subdir(FLAGS.tfrecords_path, dataset_name, FLAGS.tfrecords_3d_subdir)
        runtime, config_path = resolve_stage_runtime(
            dataset_name=dataset_name,
            stage_name='train',
            flags_obj=FLAGS,
            plan_path=get_dataset_plan_path(FLAGS.tfrecords_path, dataset_name, tfrecords_subdir),
        )
        batch_size = max(1, int(runtime['batch_size']))
        patch_size = (
            int(runtime['patch_depth']),
            int(runtime['patch_height']),
            int(runtime['patch_width']),
        )
        train_data_reader = DatasetReader3D(
            tfrecords_paths=os.path.join(FLAGS.tfrecords_path, dataset_name, tfrecords_subdir, TRAIN + '.tfrecords'),
            batch_size=batch_size,
            patch_size=patch_size,
            augment=True,
            dataset_name=dataset_name,
        )
        eval_data_reader = DatasetReader3D(
            tfrecords_paths=os.path.join(FLAGS.tfrecords_path, dataset_name, tfrecords_subdir, EVAL + '.tfrecords'),
            batch_size=batch_size,
            patch_size=patch_size,
            prefetch=False,
            repeat=True,
            augment=False,
            dataset_name=dataset_name,
        )
        train_nn(
            train_data_reader=train_data_reader,
            eval_data_reader=eval_data_reader,
            dataset_name=dataset_name,
            patch_size=patch_size,
            num_epochs=int(runtime['epochs']),
        )
        write_experiment_manifest_3d(
            result_path=os.path.join(FLAGS.results_path or RESULTS_PATH or '/tmp/u-net-darts-results', dataset_name, 'nnunet3d', 'trained-u-net'),
            stage_name='train',
            dataset_name=dataset_name,
            payload={
                "runtime": runtime,
                "runtime_source": config_path,
                "tfrecords_path": os.path.join(FLAGS.tfrecords_path, dataset_name, tfrecords_subdir),
                "plan_path": get_dataset_plan_path(FLAGS.tfrecords_path, dataset_name, tfrecords_subdir),
                "augmentation_config": train_data_reader.get_augmentation_config(),
                "sampling_config": train_data_reader.get_sampling_config(),
            },
        )
        if config_path:
            print(f'{dataset_name} 3D train runtime source: {config_path} batch_size={batch_size} patch_size={patch_size}')
        tf.keras.backend.clear_session()


if __name__ == '__main__':
    app.run(train)
