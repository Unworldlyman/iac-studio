import math
import os
import time

import nibabel as nib
import numpy as np
import pandas as pd
import tensorflow as tf

try:
    from medpy.metric.binary import hd95
except ImportError:
    hd95 = None

from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2_as_graph
from tensorflow.python.profiler.model_analyzer import profile
from tensorflow.python.profiler.option_builder import ProfileOptionBuilder

from src.cnn.utils.dataset.consts import TFRecordFields3D
from src.cnn.utils.progress_bar import SimpleProgressBar


KEYS_TO_FEATURES_3D = {
    TFRecordFields3D.depth: tf.io.FixedLenFeature([], tf.int64),
    TFRecordFields3D.height: tf.io.FixedLenFeature([], tf.int64),
    TFRecordFields3D.width: tf.io.FixedLenFeature([], tf.int64),
    TFRecordFields3D.channels: tf.io.FixedLenFeature([], tf.int64),
    TFRecordFields3D.classes: tf.io.FixedLenFeature([], tf.int64),
    TFRecordFields3D.filename: tf.io.FixedLenFeature([], tf.string),
    TFRecordFields3D.case_id: tf.io.FixedLenFeature([], tf.string),
    TFRecordFields3D.source_id: tf.io.FixedLenFeature([], tf.string),
    TFRecordFields3D.fold: tf.io.FixedLenFeature([], tf.string),
    TFRecordFields3D.spacing: tf.io.FixedLenFeature([3], tf.float32),
    TFRecordFields3D.image: tf.io.FixedLenFeature([], tf.string),
    TFRecordFields3D.label: tf.io.FixedLenFeature([], tf.string),
}


def _parse_case(serialized):
    parsed = tf.io.parse_single_example(serialized, KEYS_TO_FEATURES_3D)
    depth = tf.cast(parsed[TFRecordFields3D.depth], tf.int32)
    height = tf.cast(parsed[TFRecordFields3D.height], tf.int32)
    width = tf.cast(parsed[TFRecordFields3D.width], tf.int32)
    channels = tf.cast(parsed[TFRecordFields3D.channels], tf.int32)

    image = tf.io.decode_raw(parsed[TFRecordFields3D.image], tf.float16)
    image = tf.cast(image, tf.float32)
    image = tf.reshape(image, [depth, height, width, channels])

    label = tf.io.decode_raw(parsed[TFRecordFields3D.label], tf.uint8)
    label = tf.reshape(label, [depth, height, width])

    meta = {
        "case_id": parsed[TFRecordFields3D.case_id].numpy().decode("utf-8"),
        "filename": parsed[TFRecordFields3D.filename].numpy().decode("utf-8"),
        "spacing": parsed[TFRecordFields3D.spacing].numpy().astype(np.float32),
        "shape": (int(depth.numpy()), int(height.numpy()), int(width.numpy())),
    }
    return image.numpy(), label.numpy(), meta


def _iter_cases(tfrecords_path):
    dataset = tf.data.TFRecordDataset(tfrecords_path, compression_type="GZIP")
    for serialized in dataset:
        yield _parse_case(serialized)


def _compute_starts(size, patch, stride):
    if size <= patch:
        return [0]
    starts = [0]
    while starts[-1] + patch < size:
        next_start = starts[-1] + stride
        if next_start + patch >= size:
            starts.append(size - patch)
            break
        starts.append(next_start)
    return starts


def _pad_case(image, label, patch_size):
    orig_shape = image.shape[:3]
    pad_d = max(0, patch_size[0] - orig_shape[0])
    pad_h = max(0, patch_size[1] - orig_shape[1])
    pad_w = max(0, patch_size[2] - orig_shape[2])
    image = np.pad(image, ((0, pad_d), (0, pad_h), (0, pad_w), (0, 0)), mode="constant")
    label = np.pad(label, ((0, pad_d), (0, pad_h), (0, pad_w)), mode="constant")
    return image, label, orig_shape


def _gaussian_patch_weights(patch_size):
    axes = [np.linspace(-1.0, 1.0, num=s, dtype=np.float32) for s in patch_size]
    zz, yy, xx = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    sigma = 0.5
    weights = np.exp(-(zz ** 2 + yy ** 2 + xx ** 2) / (2.0 * sigma ** 2)).astype(np.float32)
    weights = np.maximum(weights, 1e-4)
    return weights[..., np.newaxis]


def _extract_reference_patch(image, patch_size):
    padded, _, _ = _pad_case(image, np.zeros(image.shape[:3], dtype=np.uint8), patch_size)
    return padded[:patch_size[0], :patch_size[1], :patch_size[2], :]


def _count_records(tfrecords_path):
    return sum(1 for _ in tf.data.TFRecordDataset(tfrecords_path, compression_type="GZIP"))


def _profile_model(model, sample_patch, measure_latency_runs):
    x0 = tf.convert_to_tensor(sample_patch[np.newaxis, ...], dtype=tf.float32)

    try:
        num_params = int(model.count_params())
    except Exception:
        num_params = 0
        for variable in model.trainable_variables + model.non_trainable_variables:
            num_params += int(np.prod(variable.shape))

    flops = None
    try:
        @tf.function
        def forward(x):
            y = model(x, training=False)
            if isinstance(y, (tuple, list)):
                y = y[-1]
            return y

        concrete_func = forward.get_concrete_function(tf.TensorSpec(shape=x0.shape, dtype=x0.dtype))
        frozen_func, _ = convert_variables_to_constants_v2_as_graph(concrete_func)
        run_meta = tf.compat.v1.RunMetadata()
        opts = ProfileOptionBuilder.float_operation()
        opts["output"] = "none"
        flops_res = profile(
            graph=frozen_func.graph,
            run_meta=run_meta,
            cmd="scope",
            options=opts,
        )
        flops = int(flops_res.total_float_ops)
    except Exception:
        flops = None

    @tf.function(jit_compile=False)
    def infer_argmax(x):
        y = model(x, training=False)
        if isinstance(y, (tuple, list)):
            y = y[-1]
        return tf.argmax(y, axis=-1)

    for _ in range(5):
        _ = infer_argmax(x0)

    t0 = time.time()
    for _ in range(measure_latency_runs):
        _ = infer_argmax(x0)
    t1 = time.time()

    return {
        "num_params": num_params,
        "flops": flops,
        "latency_batch_sec": (t1 - t0) / float(measure_latency_runs),
        "latency_sample_sec": (t1 - t0) / float(measure_latency_runs),
        "batch_size": 1,
    }


def _compute_patient_metrics(prediction, target, spacing, num_classes, bg_class):
    rows = []
    dice_values = []
    hd95_values = []
    eps = 1e-7

    for class_id in range(num_classes):
        if class_id == bg_class:
            continue

        pred_mask = prediction == class_id
        target_mask = target == class_id

        intersection = float(np.logical_and(pred_mask, target_mask).sum())
        pred_sum = float(pred_mask.sum())
        target_sum = float(target_mask.sum())
        dice = (2.0 * intersection + eps) / (pred_sum + target_sum + eps)

        if not np.any(target_mask):
            hd95_value = float("nan")
        elif not np.any(pred_mask):
            hd95_value = float("nan")
        elif hd95 is None:
            hd95_value = float("nan")
        else:
            hd95_value = float(hd95(pred_mask, target_mask, voxelspacing=tuple(float(v) for v in spacing)))

        rows.append({
            "class": class_id,
            "dice": float(dice),
            "hd95": hd95_value,
        })
        if np.any(target_mask):
            dice_values.append(float(dice))
            if not math.isnan(hd95_value):
                hd95_values.append(hd95_value)

    rows.append({
        "class": "fg_mean",
        "dice": float(np.mean(dice_values)) if dice_values else float("nan"),
        "hd95": float(np.mean(hd95_values)) if hd95_values else float("nan"),
    })
    return rows


def sliding_window_predict_3d(model, image, patch_size, num_classes, overlap=0.5):
    image, _, orig_shape = _pad_case(image, np.zeros(image.shape[:3], dtype=np.uint8), patch_size)
    stride = tuple(max(1, int(round(size * (1.0 - overlap)))) for size in patch_size)
    starts = [
        _compute_starts(image.shape[axis], patch_size[axis], stride[axis])
        for axis in range(3)
    ]
    weights = _gaussian_patch_weights(patch_size)
    logits_sum = np.zeros(image.shape[:3] + (num_classes,), dtype=np.float32)
    weight_sum = np.zeros(image.shape[:3] + (1,), dtype=np.float32)

    @tf.function(jit_compile=False)
    def infer_probs(x):
        y = model(x, training=False)
        if isinstance(y, (tuple, list)):
            y = y[-1]
        return tf.nn.softmax(y, axis=-1)

    for d0 in starts[0]:
        d1 = d0 + patch_size[0]
        for h0 in starts[1]:
            h1 = h0 + patch_size[1]
            for w0 in starts[2]:
                w1 = w0 + patch_size[2]
                patch = image[d0:d1, h0:h1, w0:w1, :]
                patch = tf.convert_to_tensor(patch[np.newaxis, ...], dtype=tf.float32)
                probs = infer_probs(patch)[0].numpy()
                logits_sum[d0:d1, h0:h1, w0:w1, :] += probs * weights
                weight_sum[d0:d1, h0:h1, w0:w1, :] += weights

    prediction = np.argmax(logits_sum / np.maximum(weight_sum, 1e-6), axis=-1).astype(np.uint8)
    return prediction[:orig_shape[0], :orig_shape[1], :orig_shape[2]]


def eval_per_patient_nn_3d(
        tfrecords_path,
        model,
        num_classes,
        dataset_name,
        method_name,
        patch_size,
        overlap=0.5,
        bg_class=0,
        save_csv_path=None,
        model_stats_csv_path=None,
        measure_latency_runs=20,
        save_review_dir=None,
        max_review_cases=None,
):
    sample_patch = None
    for image, _, _ in _iter_cases(tfrecords_path):
        sample_patch = _extract_reference_patch(image, patch_size)
        break

    if sample_patch is None:
        raise RuntimeError(f"No cases found in TFRecords: {tfrecords_path}")

    if model_stats_csv_path is not None:
        stats = _profile_model(model, sample_patch, measure_latency_runs)
        stats_row = {
            "dataset": dataset_name,
            "method": method_name,
            **stats,
        }
        os.makedirs(os.path.dirname(model_stats_csv_path), exist_ok=True)
        pd.DataFrame([stats_row]).to_csv(model_stats_csv_path, index=False)

    rows = []
    prog = SimpleProgressBar(
        name=f"Eval3D {dataset_name}/{method_name}:",
        total=max(1, _count_records(tfrecords_path)),
        training=False,
    )

    for case_index, (image, label, meta) in enumerate(_iter_cases(tfrecords_path)):
        t0 = time.time()
        prediction = sliding_window_predict_3d(
            model=model,
            image=image,
            patch_size=patch_size,
            num_classes=num_classes,
            overlap=overlap,
        )
        inference_time_sec = time.time() - t0
        patient_rows = _compute_patient_metrics(
            prediction=prediction,
            target=label,
            spacing=meta["spacing"],
            num_classes=num_classes,
            bg_class=bg_class,
        )
        for row in patient_rows:
            rows.append({
                "dataset": dataset_name,
                "patient_id": meta["case_id"],
                "method": method_name,
                "class": row["class"],
                "dice": row["dice"],
                "hd95": row["hd95"],
                "inference_time_sec": inference_time_sec,
            })
        if save_review_dir is not None and (max_review_cases is None or case_index < max_review_cases):
            _save_review_case_3d(
                review_dir=save_review_dir,
                dataset_name=dataset_name,
                method_name=method_name,
                image=image,
                label=label,
                prediction=prediction,
                meta=meta,
            )
        prog.next()
    prog.end()

    df = pd.DataFrame(rows)
    if save_csv_path:
        os.makedirs(os.path.dirname(save_csv_path), exist_ok=True)
        df.to_csv(save_csv_path, index=False)
    return df


def _save_review_case_3d(review_dir, dataset_name, method_name, image, label, prediction, meta):
    case_dir = os.path.join(review_dir, dataset_name, method_name, meta["case_id"].replace("/", "__"))
    os.makedirs(case_dir, exist_ok=True)
    spacing = np.asarray(meta["spacing"], dtype=np.float32)
    affine = np.diag([float(spacing[2]), float(spacing[1]), float(spacing[0]), 1.0]).astype(np.float32)

    np.savez_compressed(
        os.path.join(case_dir, "review_case.npz"),
        image=image.astype(np.float32),
        label=label.astype(np.uint8),
        prediction=prediction.astype(np.uint8),
        spacing=spacing,
        case_id=meta["case_id"],
    )

    nib.save(nib.Nifti1Image(prediction.transpose(2, 1, 0).astype(np.uint8), affine), os.path.join(case_dir, "prediction.nii.gz"))
    nib.save(nib.Nifti1Image(label.transpose(2, 1, 0).astype(np.uint8), affine), os.path.join(case_dir, "label.nii.gz"))
    for channel in range(image.shape[-1]):
        nib.save(
            nib.Nifti1Image(image[..., channel].transpose(2, 1, 0).astype(np.float32), affine),
            os.path.join(case_dir, f"image_channel_{channel}.nii.gz"),
        )
