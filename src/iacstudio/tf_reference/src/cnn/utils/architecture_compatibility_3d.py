from src.cnn.utils.runtime_metadata_3d import compute_nnunet_3d_num_stages, load_runtime_metadata_3d


def validate_nnunet_3d_runtime_compatibility(reference_dir, patch_size, dataset_name, stage_name):
    metadata = load_runtime_metadata_3d(reference_dir)
    if metadata is None:
        return None

    expected_patch = tuple(int(v) for v in metadata.get("patch_size", []))
    expected_num_stages = int(metadata.get("num_stages", compute_nnunet_3d_num_stages(expected_patch)))
    current_patch = tuple(int(v) for v in patch_size)
    current_num_stages = compute_nnunet_3d_num_stages(current_patch)

    if current_num_stages != expected_num_stages:
        raise ValueError(
            f"{dataset_name} {stage_name}: incompatible 3D nnU-Net architecture. "
            f"Reference patch_size={expected_patch} gives num_stages={expected_num_stages}, "
            f"but current patch_size={current_patch} gives num_stages={current_num_stages}."
        )
    return metadata
