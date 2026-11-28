import os

import tensorflow as tf

from absl import app

from src.cnn.utils.flags import *
from src.cnn.utils.dataset.consts import EVAL, RESULTS_PATH, TRAIN
from src.cnn.utils.dataset.augmentation_3d import get_iac_augmentation_config_3d
from src.cnn.utils.dataset.dataset_reader_3d import DatasetReader3D
from src.cnn.utils.experiment_config_3d import resolve_stage_runtime
from src.cnn.utils.architecture_compatibility_3d import validate_nnunet_3d_runtime_compatibility
from src.cnn.utils.checkpoints import KeepBestCheckpointOnly
from src.cnn.utils.experiment_manifest_3d import write_experiment_manifest_3d
from src.cnn.utils.iac_training_3d import (
    build_iac_train_callbacks_3d,
    build_iac_train_optimizer_3d,
    describe_iac_train_optimizer_3d,
)
from src.cnn.utils.network_3d import AdapterOnlyNetwork3D, GeneratedNetwork3D
from src.cnn.utils.nnunet.loss import build_nnunet_loss
from src.cnn.utils.reference_weights_3d import resolve_reference_unet_weights_3d
from src.cnn.utils.runtime_metadata_3d import save_runtime_metadata_3d
from src.cnn.utils.search_init_weights_3d import resolve_search_init_weights_3d
from src.cnn.utils.training_logs_3d import build_training_log_callbacks_3d
from src.cnn.utils.tfrecords_3d_paths import get_dataset_plan_path, resolve_tfrecords_3d_subdir
from src.cnn.utils.utils import SEED, set_global_determinism, set_physical_devices

FLAGS = flags.FLAGS
tf.get_logger().setLevel("INFO")
set_physical_devices()
set_global_determinism(seed=SEED, deterministic=False)


def _parse_dataset_names():
    return [name.strip() for name in FLAGS.dataset_names.split(',') if name.strip()]


def _normalize_cell_type(value):
    cell_type = str(value or "iac").strip().lower().replace("-", "_")
    if cell_type not in {"iac", "adapter_only"}:
        raise ValueError(f"Unsupported --iac_cell_type={value}. Use iac or adapter_only.")
    return cell_type


def _load_genotype(cell_type):
    if cell_type == "adapter_only":
        return None
    if FLAGS.genotype_path:
        with open(FLAGS.genotype_path, 'r') as f:
            return f.read().strip()
    if FLAGS.genotype:
        return FLAGS.genotype
    raise ValueError('Either --genotype or --genotype_path must be provided for 3D IAC training.')


def train(_):
    cell_type = _normalize_cell_type(FLAGS.iac_cell_type)
    genotype = _load_genotype(cell_type)
    base_results_path = FLAGS.results_path or RESULTS_PATH or '/tmp/u-net-darts-results'

    for dataset_name in _parse_dataset_names():
        tfrecords_subdir = resolve_tfrecords_3d_subdir(FLAGS.tfrecords_path, dataset_name, FLAGS.tfrecords_3d_subdir)
        unet_weights_path = resolve_reference_unet_weights_3d(
            base_results_path=base_results_path,
            dataset_name=dataset_name,
            explicit_weights_path=FLAGS.unet_weights,
        )
        search_variant_name = None
        search_init_weights_path = None
        if cell_type == "iac":
            search_variant_name = FLAGS.iac_search_variant_name or FLAGS.iac_variant_name
            search_init_weights_path = resolve_search_init_weights_3d(
                base_results_path=base_results_path,
                dataset_name=dataset_name,
                variant_name=search_variant_name,
            )
        runtime, config_path = resolve_stage_runtime(
            dataset_name=dataset_name,
            stage_name='iac_train',
            flags_obj=FLAGS,
            plan_path=get_dataset_plan_path(FLAGS.tfrecords_path, dataset_name, tfrecords_subdir),
        )
        batch_size = max(1, int(runtime['batch_size']))
        patch_size = (
            int(runtime['patch_depth']),
            int(runtime['patch_height']),
            int(runtime['patch_width']),
        )
        bottleneck_divisor = max(1, int(runtime.get("iac_3d_bottleneck_divisor", FLAGS.iac_3d_bottleneck_divisor)))
        cell_width_mode = str(runtime.get("iac_3d_cell_width_mode", FLAGS.iac_3d_cell_width_mode)).lower()
        validate_nnunet_3d_runtime_compatibility(
            reference_dir=os.path.join(base_results_path, dataset_name, 'nnunet3d', 'trained-u-net'),
            patch_size=patch_size,
            dataset_name=dataset_name,
            stage_name='iac_train',
        )
        train_reader = DatasetReader3D(
            tfrecords_paths=os.path.join(FLAGS.tfrecords_path, dataset_name, tfrecords_subdir, TRAIN + '.tfrecords'),
            batch_size=batch_size,
            patch_size=patch_size,
            augment=True,
            dataset_name=dataset_name,
            augmentation_config=get_iac_augmentation_config_3d(
                dataset_name,
                runtime.get("iac_train_augmentation_mode", "light"),
            ),
        )
        eval_reader = DatasetReader3D(
            tfrecords_paths=os.path.join(FLAGS.tfrecords_path, dataset_name, tfrecords_subdir, EVAL + '.tfrecords'),
            batch_size=batch_size,
            patch_size=patch_size,
            prefetch=False,
            augment=False,
            dataset_name=dataset_name,
        )
        network_kwargs = {
            "input_shape": patch_size + (train_reader.get_num_channels(),),
            "num_classes": train_reader.get_num_classes(),
            "name": f"{FLAGS.name}_{dataset_name}_{cell_type}3d",
            "freeze_u_net": True,
            "u_net_weights": unet_weights_path,
            "bottleneck_divisor": bottleneck_divisor,
            "cell_width_mode": cell_width_mode,
        }
        if cell_type == "adapter_only":
            network = AdapterOnlyNetwork3D(**network_kwargs)
        else:
            network = GeneratedNetwork3D(
                genotype=genotype,
                search_weights_path=search_init_weights_path,
                **network_kwargs,
            )
        losses, loss_weights, metrics = build_nnunet_loss(
            num_classes=train_reader.get_num_classes(),
            ds_depth=4,
            w_dice=0.5,
        )
        result_path = os.path.join(base_results_path, dataset_name, 'nnunet3d', 'trained-with-cell', FLAGS.iac_variant_name)
        os.makedirs(result_path, exist_ok=True)
        if genotype is not None:
            with open(os.path.join(result_path, 'genotype.txt'), 'w') as f:
                f.write(genotype + '\n')
        save_runtime_metadata_3d(
            result_path=result_path,
            dataset_name=dataset_name,
            stage_name='iac_train',
            patch_size=patch_size,
            batch_size=batch_size,
            num_channels=train_reader.get_num_channels(),
            num_classes=train_reader.get_num_classes(),
            augmentation_config=train_reader.get_augmentation_config(),
            iac_3d_bottleneck_divisor=bottleneck_divisor,
            iac_3d_cell_width_mode=cell_width_mode,
            model_type=cell_type,
        )
        steps_per_epoch = max(1, len(train_reader))
        optimizer_config = describe_iac_train_optimizer_3d(runtime, steps_per_epoch)
        network.model.compile(
            optimizer=build_iac_train_optimizer_3d(runtime, steps_per_epoch),
            loss=losses,
            loss_weights=loss_weights,
            metrics=metrics,
        )
        network.model.fit(
            train_reader(),
            steps_per_epoch=steps_per_epoch,
            epochs=int(runtime['epochs']),
            validation_data=eval_reader(),
            validation_steps=max(1, len(eval_reader)),
            callbacks=[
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
                *build_iac_train_callbacks_3d(runtime),
            ],
        )
        if config_path:
            print(
                f'{dataset_name} 3D IAC train runtime source: {config_path} '
                f'batch_size={batch_size} patch_size={patch_size}'
            )
        print(f'{dataset_name} 3D IAC train backbone weights: {unet_weights_path}')
        if search_init_weights_path:
            print(f'{dataset_name} 3D IAC train cell init weights: {search_init_weights_path}')
        write_experiment_manifest_3d(
            result_path=result_path,
            stage_name='iac_train',
            dataset_name=dataset_name,
            payload={
                "runtime": runtime,
                "runtime_source": config_path,
                "tfrecords_path": os.path.join(FLAGS.tfrecords_path, dataset_name, tfrecords_subdir),
                "plan_path": get_dataset_plan_path(FLAGS.tfrecords_path, dataset_name, tfrecords_subdir),
                "backbone_weights_path": unet_weights_path,
                "search_init_weights_path": search_init_weights_path,
                "search_variant_name_for_init_weights": search_variant_name,
                "genotype_path": FLAGS.genotype_path if cell_type == "iac" else None,
                "iac_variant_name": FLAGS.iac_variant_name,
                "model_type": cell_type,
                "augmentation_config": train_reader.get_augmentation_config(),
                "sampling_config": train_reader.get_sampling_config(),
                "optimizer_config": optimizer_config,
                "iac_3d_bottleneck_divisor": bottleneck_divisor,
                "iac_3d_cell_width_mode": cell_width_mode,
            },
        )
        tf.keras.backend.clear_session()


if __name__ == '__main__':
    app.run(train)
