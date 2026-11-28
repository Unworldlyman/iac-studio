import os

import tensorflow as tf

from absl import app

from src.cnn.eval_per_patient_nn_with_flops_3d import eval_per_patient_nn_3d
from src.cnn.utils.architecture_compatibility_3d import validate_nnunet_3d_runtime_compatibility
from src.cnn.utils.dataset.consts import RESULTS_PATH, TEST, TFRecordFields3D
from src.cnn.utils.experiment_config_3d import resolve_stage_runtime
from src.cnn.utils.experiment_manifest_3d import write_experiment_manifest_3d
from src.cnn.utils.flags import *
from src.cnn.utils.network_3d import AdapterOnlyNetwork3D, GeneratedNetwork3D
from src.cnn.utils.nnunet.base_model_3d import build_nnunet_3d
from src.cnn.utils.runtime_metadata_3d import load_runtime_metadata_3d
from src.cnn.utils.tfrecords_3d_paths import get_dataset_plan_path, resolve_tfrecords_3d_subdir
from src.cnn.utils.utils import (
    SEED,
    get_weights_in_dir,
    set_global_determinism,
    set_physical_devices,
)

FLAGS = flags.FLAGS
tf.get_logger().setLevel("INFO")
set_physical_devices()
set_global_determinism(seed=SEED)


def _parse_dataset_names():
    return [name.strip() for name in FLAGS.dataset_names.split(",") if name.strip()]


def _parse_method_names():
    methods = [name.strip() for name in FLAGS.evaluation_methods.split(",") if name.strip()]
    return ["lth" if name == "simple" else name for name in methods]


def _build_reference_model(input_shape, num_classes, weights_dir, dataset_name):
    model = build_nnunet_3d(
        input_shape=input_shape,
        num_classes=num_classes,
        name=f"{FLAGS.name}_{dataset_name}_eval3d",
    )
    weights_name = _get_best_weights_name(weights_dir)
    model.load_weights(os.path.join(weights_dir, weights_name))
    return model


def _build_iac_model(input_shape, num_classes, weights_dir, genotype_path, dataset_name, method_name, bottleneck_divisor, cell_width_mode):
    with open(genotype_path, "r") as f:
        genotype = f.read().strip()
    network = GeneratedNetwork3D(
        input_shape=input_shape,
        num_classes=num_classes,
        genotype=genotype,
        name=f"{FLAGS.name}_{dataset_name}_{method_name}_eval3d",
        freeze_u_net=False,
        bottleneck_divisor=bottleneck_divisor,
        cell_width_mode=cell_width_mode,
    )
    weights_name = _get_best_weights_name(weights_dir)
    network.model.load_weights(os.path.join(weights_dir, weights_name))
    return network.model


def _build_adapter_only_model(input_shape, num_classes, weights_dir, dataset_name, method_name,
                              bottleneck_divisor, cell_width_mode):
    network = AdapterOnlyNetwork3D(
        input_shape=input_shape,
        num_classes=num_classes,
        name=f"{FLAGS.name}_{dataset_name}_{method_name}_eval3d",
        freeze_u_net=False,
        bottleneck_divisor=bottleneck_divisor,
        cell_width_mode=cell_width_mode,
    )
    weights_name = _get_best_weights_name(weights_dir)
    network.model.load_weights(os.path.join(weights_dir, weights_name))
    return network.model


def _resolve_model_type(method_name, runtime_metadata):
    if method_name == "reference":
        return "reference"
    metadata_type = str((runtime_metadata or {}).get("model_type", "")).lower().replace("-", "_")
    if metadata_type:
        return metadata_type
    if method_name.lower().replace("-", "_") in {"adapter", "adapter_only"}:
        return "adapter_only"
    return "iac"


def _get_best_weights_name(weights_dir):
    best_name = None
    best_loss = float("inf")
    best_epoch = -1
    for filename in get_weights_in_dir(weights_dir):
        normalized = filename.removeprefix("resume_")
        stem = normalized.removesuffix(".weights.h5")
        parts = stem.split("_")
        if len(parts) != 2:
            continue
        try:
            loss = float(parts[0])
            epoch = int(parts[1])
        except ValueError:
            continue
        if loss < best_loss or (loss == best_loss and epoch > best_epoch):
            best_name = filename
            best_loss = loss
            best_epoch = epoch
    if best_name is None:
        raise FileNotFoundError(f"No compatible weights found in {weights_dir}")
    return best_name


def _read_num_channels_and_classes(tfrecord_path):
    from src.cnn.eval_per_patient_nn_with_flops_3d import KEYS_TO_FEATURES_3D

    dataset = tf.data.TFRecordDataset(tfrecord_path, compression_type="GZIP")
    sample = next(iter(dataset.take(1)))
    parsed = tf.io.parse_single_example(sample, KEYS_TO_FEATURES_3D)
    num_channels = int(parsed[TFRecordFields3D.channels].numpy())
    num_classes = int(parsed[TFRecordFields3D.classes].numpy())
    return num_channels, num_classes


def evaluate_method(dataset_name, method_name):
    base_results_path = FLAGS.results_path or RESULTS_PATH or "/tmp/u-net-darts-results"
    tfrecords_subdir = resolve_tfrecords_3d_subdir(FLAGS.tfrecords_path, dataset_name, FLAGS.tfrecords_3d_subdir)
    runtime, config_path = resolve_stage_runtime(
        dataset_name=dataset_name,
        stage_name="evaluation",
        flags_obj=FLAGS,
        plan_path=get_dataset_plan_path(FLAGS.tfrecords_path, dataset_name, tfrecords_subdir),
    )
    tfrecords_path = os.path.join(
        FLAGS.tfrecords_path,
        dataset_name,
        tfrecords_subdir,
        TEST + ".tfrecords",
    )

    if method_name == "reference":
        weights_dir = os.path.join(base_results_path, dataset_name, "nnunet3d", "trained-u-net")
    else:
        weights_dir = os.path.join(base_results_path, dataset_name, "nnunet3d", "trained-with-cell", method_name)

    runtime_metadata = load_runtime_metadata_3d(weights_dir)
    model_type = _resolve_model_type(method_name, runtime_metadata)
    if runtime_metadata and runtime_metadata.get("patch_size"):
        patch_size = tuple(int(v) for v in runtime_metadata["patch_size"])
    else:
        patch_size = (
            int(runtime["patch_depth"]),
            int(runtime["patch_height"]),
            int(runtime["patch_width"]),
        )
    validate_nnunet_3d_runtime_compatibility(
        reference_dir=weights_dir,
        patch_size=patch_size,
        dataset_name=dataset_name,
        stage_name=f'evaluation/{method_name}',
    )

    bottleneck_divisor = int((runtime_metadata or {}).get("iac_3d_bottleneck_divisor", runtime.get("iac_3d_bottleneck_divisor", FLAGS.iac_3d_bottleneck_divisor)))
    if runtime_metadata and "iac_3d_cell_width_mode" not in runtime_metadata and method_name != "reference":
        cell_width_mode = "legacy"
    else:
        cell_width_mode = str((runtime_metadata or {}).get("iac_3d_cell_width_mode", runtime.get("iac_3d_cell_width_mode", FLAGS.iac_3d_cell_width_mode))).lower()
    num_channels, num_classes = _read_num_channels_and_classes(tfrecords_path)
    input_shape = patch_size + (num_channels,)

    if model_type == "reference":
        model = _build_reference_model(input_shape, num_classes, weights_dir, dataset_name)
    elif model_type == "adapter_only":
        model = _build_adapter_only_model(
            input_shape, num_classes, weights_dir, dataset_name, method_name,
            bottleneck_divisor, cell_width_mode,
        )
    else:
        genotype_path = os.path.join(weights_dir, "genotype.txt")
        model = _build_iac_model(
            input_shape, num_classes, weights_dir, genotype_path, dataset_name, method_name,
            bottleneck_divisor, cell_width_mode,
        )

    eval_dir = os.path.join(base_results_path, dataset_name, "nnunet3d", "evaluation", method_name)
    os.makedirs(eval_dir, exist_ok=True)
    eval_per_patient_nn_3d(
        tfrecords_path=tfrecords_path,
        model=model,
        num_classes=num_classes,
        dataset_name=dataset_name,
        method_name=method_name,
        patch_size=patch_size,
        overlap=float(runtime["eval_overlap"]),
        bg_class=0,
        save_csv_path=os.path.join(eval_dir, f"{method_name}_per_patient.csv"),
        model_stats_csv_path=os.path.join(eval_dir, f"{method_name}_model_stats.csv"),
        measure_latency_runs=int(runtime["eval_latency_runs"]),
    )
    write_experiment_manifest_3d(
        result_path=eval_dir,
        stage_name='evaluation',
        dataset_name=dataset_name,
        payload={
            "method_name": method_name,
            "model_type": model_type,
            "runtime": runtime,
            "runtime_source": config_path,
            "weights_dir": weights_dir,
            "tfrecords_path": tfrecords_path,
            "patch_size": patch_size,
            "review_export": False,
            "iac_3d_bottleneck_divisor": bottleneck_divisor if method_name != "reference" else None,
            "iac_3d_cell_width_mode": cell_width_mode if method_name != "reference" else None,
        },
    )
    if config_path:
        print(
            f'{dataset_name} 3D eval runtime source: {config_path} '
            f'patch_size={patch_size} overlap={float(runtime["eval_overlap"])} '
            f'latency_runs={int(runtime["eval_latency_runs"])}'
        )


def eval_main(_):
    for dataset_name in _parse_dataset_names():
        for method_name in _parse_method_names():
            evaluate_method(dataset_name, method_name)
            tf.keras.backend.clear_session()


if __name__ == "__main__":
    app.run(eval_main)
