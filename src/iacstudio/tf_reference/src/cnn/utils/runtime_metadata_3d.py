import json
import os


def compute_nnunet_3d_num_stages(patch_size):
    min_dim = min(int(v) for v in patch_size)
    return max(5, min(6, min_dim.bit_length()))


def save_runtime_metadata_3d(result_path, dataset_name, stage_name, patch_size, batch_size,
                             num_channels=None, num_classes=None, augmentation_config=None,
                             iac_3d_bottleneck_divisor=None, iac_3d_cell_width_mode=None, model_type=None):
    metadata = {
        "dataset_name": dataset_name,
        "stage_name": stage_name,
        "patch_size": [int(v) for v in patch_size],
        "num_stages": int(compute_nnunet_3d_num_stages(patch_size)),
        "batch_size": int(batch_size) if batch_size is not None else None,
        "num_channels": int(num_channels) if num_channels is not None else None,
        "num_classes": int(num_classes) if num_classes is not None else None,
        "augmentation_config": augmentation_config,
    }
    if iac_3d_bottleneck_divisor is not None:
        metadata["iac_3d_bottleneck_divisor"] = int(iac_3d_bottleneck_divisor)
    if iac_3d_cell_width_mode is not None:
        metadata["iac_3d_cell_width_mode"] = str(iac_3d_cell_width_mode)
    if model_type is not None:
        metadata["model_type"] = str(model_type)
    os.makedirs(result_path, exist_ok=True)
    with open(os.path.join(result_path, "runtime_config.json"), "w") as f:
        json.dump(metadata, f, indent=2)


def load_runtime_metadata_3d(result_path):
    metadata_path = os.path.join(result_path, "runtime_config.json")
    if not os.path.exists(metadata_path):
        return None
    with open(metadata_path, "r") as f:
        return json.load(f)
