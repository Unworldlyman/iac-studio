import json
import os

import nibabel as nib
import numpy as np


def _safe_median(values):
    if not values:
        return None
    return np.median(np.asarray(values, dtype=np.float64), axis=0)


def _round_patch_dim(value, multiple, minimum):
    value = max(int(value), minimum)
    rounded = int(np.floor(value / multiple) * multiple)
    return max(minimum, rounded)


def _scale_patch_to_budget(shape, voxel_budget, min_shape):
    shape = np.maximum(np.asarray(shape, dtype=np.int32), np.asarray(min_shape, dtype=np.int32))
    while int(np.prod(shape)) > int(voxel_budget):
        largest_axis = int(np.argmax(shape / np.asarray(min_shape, dtype=np.float64)))
        if shape[largest_axis] <= min_shape[largest_axis]:
            break
        decrement = 16 if largest_axis == 0 else 32
        shape[largest_axis] = max(min_shape[largest_axis], shape[largest_axis] - decrement)
    return shape


def _infer_stage_runtime(median_resampled_shape, target_spacing, num_modalities, stage_name, gpu_memory_gb):
    shape = np.asarray(median_resampled_shape, dtype=np.int32)
    spacing = np.asarray(target_spacing, dtype=np.float64)
    anisotropy = float(np.max(spacing) / max(np.min(spacing), 1e-8))

    min_shape = np.asarray([16, 64, 64], dtype=np.int32)
    if anisotropy >= 3.0:
        min_shape[0] = 8

    train_budget = int(1_500_000 * max(0.6, gpu_memory_gb / 24.0) / max(1.0, np.sqrt(num_modalities)))
    stage_scale = {
        "train": 1.0,
        "search": 0.55,
        "iac_train": 0.85,
        "evaluation": 1.0,
    }[stage_name]
    voxel_budget = max(262_144, int(train_budget * stage_scale))

    patch_shape = _scale_patch_to_budget(shape=shape.copy(), voxel_budget=voxel_budget, min_shape=min_shape)
    patch_shape = np.asarray([
        _round_patch_dim(patch_shape[0], multiple=8 if anisotropy >= 3.0 else 16, minimum=min_shape[0]),
        _round_patch_dim(patch_shape[1], multiple=16, minimum=min_shape[1]),
        _round_patch_dim(patch_shape[2], multiple=16, minimum=min_shape[2]),
    ], dtype=np.int32)
    patch_shape = np.minimum(patch_shape, shape)

    patch_voxels = max(1, int(np.prod(patch_shape)))
    reference_voxels = max(1, int(train_budget))
    batch_size = max(1, min(2, reference_voxels // patch_voxels))
    if stage_name in ("search", "evaluation"):
        batch_size = 1

    stage_runtime = {
        "batch_size": int(batch_size),
        "patch_size": [int(v) for v in patch_shape.tolist()],
    }
    if stage_name == "evaluation":
        stage_runtime["eval_overlap"] = 0.5
        stage_runtime["eval_latency_runs"] = 20
    if stage_name == "search":
        stage_runtime["search_warmup_epochs"] = 20
    return stage_runtime


def infer_runtime_recommendations(median_resampled_shape, target_spacing, num_modalities, gpu_memory_gb=24):
    return {
        "hardware_target": {
            "gpu_memory_gb": int(gpu_memory_gb),
        },
        "train": _infer_stage_runtime(median_resampled_shape, target_spacing, num_modalities, "train", gpu_memory_gb),
        "search": _infer_stage_runtime(median_resampled_shape, target_spacing, num_modalities, "search", gpu_memory_gb),
        "iac_train": _infer_stage_runtime(
            median_resampled_shape, target_spacing, num_modalities, "iac_train", gpu_memory_gb
        ),
        "evaluation": _infer_stage_runtime(
            median_resampled_shape, target_spacing, num_modalities, "evaluation", gpu_memory_gb
        ),
    }


def scan_training_plan(generator, train_ids):
    spacings = []
    shapes = []
    cropped_shapes = []

    for study_id in train_ids:
        img, lbl, spacing, metadata = generator.load_case_for_planning(study_id)
        spacings.append(np.asarray(spacing, dtype=np.float64))
        shapes.append(np.asarray(lbl.shape, dtype=np.int32))
        cropped_shapes.append(np.asarray(metadata["cropped_shape"], dtype=np.int32))

    if not spacings:
        raise RuntimeError("No training cases available to build the 3D nnU-Net plan.")

    target_spacing = _safe_median(spacings)
    resampled_shapes = []
    for spacing, shape in zip(spacings, cropped_shapes):
        resampled_shape = np.round(shape.astype(np.float64) * spacing / target_spacing).astype(np.int32)
        resampled_shapes.append(np.maximum(resampled_shape, 1))

    median_original_shape = _safe_median(shapes).round().astype(np.int32)
    median_cropped_shape = _safe_median(cropped_shapes).round().astype(np.int32)
    median_resampled_shape = _safe_median(resampled_shapes).round().astype(np.int32)

    plan = {
        "dataset_name": generator.get_dataset_name(),
        "normalization": generator.get_normalization_config(),
        "num_training_cases": len(train_ids),
        "num_modalities": int(len(generator.data_types)),
        "num_classes": int(generator.num_classes),
        "target_spacing": [float(v) for v in target_spacing.tolist()],
        "median_original_shape": [int(v) for v in median_original_shape.tolist()],
        "median_cropped_shape": [int(v) for v in median_cropped_shape.tolist()],
        "median_resampled_shape": [int(v) for v in median_resampled_shape.tolist()],
        "recommended_runtime": infer_runtime_recommendations(
            median_resampled_shape=median_resampled_shape,
            target_spacing=target_spacing,
            num_modalities=len(generator.data_types),
            gpu_memory_gb=24,
        ),
        "cases": [
            {
                "case_id": case_id,
                "spacing": [float(v) for v in spacing.tolist()],
                "original_shape": [int(v) for v in shape.tolist()],
                "cropped_shape": [int(v) for v in cropped_shape.tolist()],
            }
            for case_id, spacing, shape, cropped_shape in zip(train_ids, spacings, shapes, cropped_shapes)
        ],
    }
    return plan


def save_training_plan(plan, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(plan, f, indent=2)


def load_training_plan(plan_path):
    with open(plan_path, "r") as f:
        return json.load(f)


def resample_image_and_label(image, label, current_spacing, target_spacing):
    import scipy.ndimage

    current_spacing = np.asarray(current_spacing, dtype=np.float64)
    target_spacing = np.asarray(target_spacing, dtype=np.float64)
    zoom_factors = current_spacing / target_spacing

    if np.allclose(zoom_factors, 1.0, atol=1e-4):
        return image, label

    resampled_modalities = []
    for channel in range(image.shape[-1]):
        resampled_modalities.append(
            scipy.ndimage.zoom(image[..., channel], zoom=zoom_factors, order=3)
        )
    image = np.stack(resampled_modalities, axis=-1).astype(np.float32)
    label = scipy.ndimage.zoom(label, zoom=zoom_factors, order=0).astype(label.dtype)
    return image, label


def read_case_spacing_and_shape(label_path, maybe_move_axis_fn, slice_first=False, not_specified_slice=False):
    label_nii = nib.load(label_path)
    label = label_nii.get_fdata(dtype=np.float32)
    label = maybe_move_axis_fn(label, slice_first, not_specified_slice)
    spacing_xyz = label_nii.header.get_zooms()[:3]
    spacing = np.asarray([float(spacing_xyz[2]), float(spacing_xyz[1]), float(spacing_xyz[0])], dtype=np.float64)
    shape = np.asarray(np.transpose(label, (2, 0, 1)).shape, dtype=np.int32)
    return spacing, shape
