import os

import tensorflow as tf

from absl import app

from src.cnn.utils.architect import Architect
from src.cnn.utils.architecture_compatibility_3d import validate_nnunet_3d_runtime_compatibility
from src.cnn.utils.dataset.consts import EVAL, RESULTS_PATH, TRAIN
from src.cnn.utils.dataset.dataset_reader_3d import DatasetReader3D
from src.cnn.utils.experiment_config_3d import resolve_stage_runtime
from src.cnn.utils.flags import *
from src.cnn.utils.network_3d import SearchNetwork3D
from src.cnn.utils.nnunet.loss import build_nnunet_loss
from src.cnn.utils.experiment_manifest_3d import write_experiment_manifest_3d
from src.cnn.utils.reference_weights_3d import resolve_reference_unet_weights_3d
from src.cnn.utils.runtime_metadata_3d import save_runtime_metadata_3d
from src.cnn.utils.tfrecords_3d_paths import get_dataset_plan_path, resolve_tfrecords_3d_subdir
from src.cnn.utils.utils import SEED, set_global_determinism, set_physical_devices

FLAGS = flags.FLAGS
tf.get_logger().setLevel("INFO")
set_physical_devices()
set_global_determinism(seed=SEED)


def _parse_dataset_names():
    return [name.strip() for name in FLAGS.dataset_names.split(',') if name.strip()]


def _run_search_mode(architecture, mode, train_reader, eval_reader, warmup_epochs):
    if mode == 'lth':
        return architecture.fast_simple_search(
            train_dataset=train_reader,
            validation_dataset=eval_reader,
            warming_up_epochs=warmup_epochs,
        )
    if mode == 'shapley':
        if eval_reader is None:
            raise ValueError('`shapley` mode requires an evaluation dataset.')
        return architecture.fast_simple_search_shapley(
            train_dataset=train_reader,
            validation_dataset=eval_reader,
            warming_up_epochs=warmup_epochs,
        )
    if mode == 'base':
        if eval_reader is None:
            raise ValueError('`base` mode requires an evaluation dataset.')
        return architecture.fast_simple_search_base(
            train_dataset=train_reader,
            validation_dataset=eval_reader,
            warming_up_epochs=warmup_epochs,
        )
    raise ValueError(f'Unsupported --search_mode={mode}. Use one of: lth, shapley, base.')


def _normalize_mode(mode):
    mode = mode.strip().lower()
    if mode == 'simple':
        return 'lth'
    return mode


def search(_):
    base_results_path = FLAGS.results_path or RESULTS_PATH or '/tmp/u-net-darts-results'
    mode = _normalize_mode(FLAGS.search_mode)

    for dataset_name in _parse_dataset_names():
        base_subdir = resolve_tfrecords_3d_subdir(FLAGS.tfrecords_path, dataset_name, FLAGS.tfrecords_3d_subdir)
        tfrecords_subdir = base_subdir + '-search'
        unet_weights_path = resolve_reference_unet_weights_3d(
            base_results_path=base_results_path,
            dataset_name=dataset_name,
            explicit_weights_path=FLAGS.unet_weights,
        )
        runtime, config_path = resolve_stage_runtime(
            dataset_name=dataset_name,
            stage_name='search',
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
            stage_name='search',
        )
        train_reader = DatasetReader3D(
            tfrecords_paths=os.path.join(FLAGS.tfrecords_path, dataset_name, tfrecords_subdir, TRAIN + '.tfrecords'),
            batch_size=batch_size,
            patch_size=patch_size,
            repeat=False,
            augment=False,
            training=True,
            dataset_name=dataset_name,
        )
        eval_reader = DatasetReader3D(
            tfrecords_paths=os.path.join(FLAGS.tfrecords_path, dataset_name, tfrecords_subdir, EVAL + '.tfrecords'),
            batch_size=batch_size,
            patch_size=patch_size,
            repeat=True,
            augment=False,
            dataset_name=dataset_name,
        )
        losses, loss_weights, _ = build_nnunet_loss(
            num_classes=train_reader.get_num_classes(),
            ds_depth=4,
            w_dice=0.5,
        )
        network = SearchNetwork3D(
            input_shape=patch_size + (train_reader.get_num_channels(),),
            num_classes=train_reader.get_num_classes(),
            num_nodes=FLAGS.num_nodes,
            num_reduction_nodes=FLAGS.num_reduction_nodes,
            name=f'{FLAGS.name}_{dataset_name}_search3d',
            initialize_alphas=True,
            freeze_u_net=True,
            u_net_weights=unet_weights_path,
            bottleneck_divisor=bottleneck_divisor,
            cell_width_mode=cell_width_mode,
        )
        architecture = Architect(
            batch_size=batch_size,
            num_epochs=int(runtime['epochs']),
            network=network,
            architecture_optimizer=tf.keras.optimizers.Adam(),
            optimizer=tf.keras.optimizers.SGD(),
            loss_fn=losses[0],
            loss_fns=losses,
            loss_weights=loss_weights,
            results_path=os.path.join(base_results_path, dataset_name, 'nnunet3d', f'search-iac-{mode}'),
            learning_rate=FLAGS.learning_rate,
            min_learning_rate=FLAGS.min_learning_rate,
            cos_power=FLAGS.enable_cos_power_annealing,
            profiler=FLAGS.profiler,
        )
        result_path = os.path.join(base_results_path, dataset_name, 'nnunet3d', f'search-iac-{mode}')
        os.makedirs(result_path, exist_ok=True)
        save_runtime_metadata_3d(
            result_path=result_path,
            dataset_name=dataset_name,
            stage_name='search',
            patch_size=patch_size,
            batch_size=batch_size,
            num_channels=train_reader.get_num_channels(),
            num_classes=train_reader.get_num_classes(),
            augmentation_config=train_reader.get_augmentation_config(),
            iac_3d_bottleneck_divisor=bottleneck_divisor,
            iac_3d_cell_width_mode=cell_width_mode,
        )
        _run_search_mode(
            architecture=architecture,
            mode=mode,
            train_reader=train_reader,
            eval_reader=eval_reader,
            warmup_epochs=int(runtime['search_warmup_epochs']),
        )
        if config_path:
            print(
                f'{dataset_name} 3D search runtime source: {config_path} '
                f'batch_size={batch_size} patch_size={patch_size} '
                f'warmup={int(runtime["search_warmup_epochs"])} bottleneck_divisor={bottleneck_divisor}'
            )
        print(f'{dataset_name} 3D search backbone weights: {unet_weights_path}')
        genotype = network.get_genotype()
        with open(os.path.join(result_path, 'genotype.txt'), 'w') as f:
            f.write(str(genotype) + '\n')
        write_experiment_manifest_3d(
            result_path=result_path,
            stage_name='search',
            dataset_name=dataset_name,
            payload={
                "runtime": runtime,
                "runtime_source": config_path,
                "tfrecords_path": os.path.join(FLAGS.tfrecords_path, dataset_name, tfrecords_subdir),
                "plan_path": get_dataset_plan_path(FLAGS.tfrecords_path, dataset_name, tfrecords_subdir),
                "search_mode": mode,
                "backbone_weights_path": unet_weights_path,
                "augmentation_config": train_reader.get_augmentation_config(),
                "sampling_config": train_reader.get_sampling_config(),
                "training_sampling_without_augmentation": True,
                "iac_3d_bottleneck_divisor": bottleneck_divisor,
                "iac_3d_cell_width_mode": cell_width_mode,
            },
        )
        print(dataset_name, mode, genotype)
        tf.keras.backend.clear_session()


if __name__ == '__main__':
    app.run(search)
