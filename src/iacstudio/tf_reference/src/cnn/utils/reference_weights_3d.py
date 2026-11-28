import os

from src.cnn.utils.utils import get_best_weights_path, get_weights_in_dir


def resolve_reference_unet_weights_3d(base_results_path, dataset_name, explicit_weights_path=None):
    if explicit_weights_path:
        if os.path.isdir(explicit_weights_path):
            filenames = get_weights_in_dir(explicit_weights_path)
            if not filenames:
                raise FileNotFoundError(f"No .weights.h5 files found in {explicit_weights_path}")
            return os.path.join(explicit_weights_path, get_best_weights_path(filenames))
        if os.path.exists(explicit_weights_path):
            return explicit_weights_path
        raise FileNotFoundError(explicit_weights_path)

    weights_dir = os.path.join(base_results_path, dataset_name, 'nnunet3d', 'trained-u-net')
    filenames = get_weights_in_dir(weights_dir)
    if not filenames:
        raise FileNotFoundError(
            f"Missing pretrained 3D nnU-Net weights for {dataset_name}. "
            f"Expected checkpoint in {weights_dir} or explicit --unet_weights."
        )
    return os.path.join(weights_dir, get_best_weights_path(filenames))
