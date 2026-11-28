"""Stage driver executed with the Python interpreter of the TensorFlow environment.

This file must only depend on the standard library at import time: it is copied/executed outside the iacstudio
environment (``<tf python> driver.py job.json``) with the TF reference repository on ``sys.path``. TensorFlow and the
reference code are imported inside the stage functions.

Every stage reuses the reference implementation (models, cells, Architect search loops, losses, TFRecord generators,
patient-level evaluation). 3D stages call the entry points of the reference repository with absl flags; the 2D
entry points of the reference repository hard-code datasets, paths and genotypes, so the corresponding glue
(around 30 lines each, mirroring ``search_in_nnunet_model.py``, ``train_nnunet_model.py``,
``train_nnunet_iac_model.py`` and ``eval_nnunet_model_patient_level.py``) is reproduced here with parameters.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import traceback

DONE = "iacstudio_done_{stage}.json"
RUNNING = "iacstudio_running_{stage}.json"


# ---------------------------------------------------------------------------------------------- shared helpers
def tf_case_group(dataset_kind: str, tf_id: str) -> str:
    """Patient identifier of a case id used by the TF generators (matches the groups of the iacstudio readers)."""
    tf_id = tf_id.replace("\\", "/")
    if dataset_kind == "acdc":
        return tf_id.split("/")[0]
    if dataset_kind == "brats2023":
        return re.sub(r"-\d{3}$", "", tf_id.split("/")[0])
    if dataset_kind == "amos22":
        return tf_id.split("/")[-1]
    return tf_id.split("/")[0]


def _split_ids(cases, job):
    """Assign TF case ids to train / eval / test according to the study split (group -> split)."""
    groups = job["split"]
    kind = job["dataset_kind"]
    out = {"train": [], "eval": [], "test": []}
    for c in cases:
        s = groups.get(tf_case_group(kind, c))
        if s is not None:
            out[{"val": "eval"}.get(s, s)].append(c)
    return out["train"], out["eval"], out["test"]


def _mark(path, stage, kind, payload=None):
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, kind.format(stage=stage)), "w") as fh:
        json.dump(payload or {}, fh, indent=2)


def _unmark(path, stage):
    p = os.path.join(path, RUNNING.format(stage=stage))
    if os.path.exists(p):
        os.remove(p)


def _flags(job, extra=None):
    """Parse absl flags of the reference repository from the job."""
    import src.cnn.utils.flags  # noqa: F401  (defines the flags)
    from absl import flags

    argv = ["iacstudio-tf-driver"]
    values = {**job.get("flags", {}), **(extra or {})}
    for k, v in values.items():
        if v is None:
            continue
        if isinstance(v, bool):
            argv.append(f"--{k}={'true' if v else 'false'}")
        else:
            argv.append(f"--{k}={v}")
    flags.FLAGS.unparse_flags()
    flags.FLAGS(argv)
    return flags.FLAGS


def _apply_reference_settings(job):
    """Settings of the published experiments, written into the constants module of the reference code before the
    modules that read them are imported.

    * ``pc_k``: PC-DARTS partial-channel factor (``CHANNEL_PROPORTION_COEFFICIENT``; 4 in the 2D experiments of the
      IAC papers, 1 in 3D).
    * ``beta_normalization``: ``capped_tan`` = edge weights of the 2024 code used for the IEEE Access paper
      (``StrengthEdgeWeightLayer`` + ``CustomSoftmaxLayer``), ``softmax`` = masked softmax. Read by ``SplitSoftmax`` of
      the bundled copy (``BETA_NORMALIZATION``); an external checkout without that constant keeps its masked softmax.
    * ``cell_width_multiplier_2d``: inner width of the 2D cells relative to the reference code (``num_filters // 4``,
      1/8 of the skip channels of the 2D nnU-Net); read by the cells of the bundled copy (``CELL_WIDTH_MULTIPLIER_2D``).
    * ``no_cell_top_levels_2d``: highest-resolution skip levels of the 2D nnU-Net without a cell
      (``NO_CELL_TOP_LEVELS_2D`` of the bundled copy).
    """
    import src.cnn.utils.operations.consts as consts

    if job.get("pc_k"):
        consts.CHANNEL_PROPORTION_COEFFICIENT = int(job["pc_k"])
    consts.BETA_NORMALIZATION = job.get("beta_normalization") or "softmax"
    consts.CELL_WIDTH_MULTIPLIER_2D = float(job.get("cell_width_multiplier_2d") or 1)
    consts.NO_CELL_TOP_LEVELS_2D = int(job.get("no_cell_top_levels_2d") or 0)


def _is_cell_name(name):
    return any(t in (name or "") for t in ("cell", "alphas", "betas"))


def _trainable_summary(model):
    import numpy as np

    n = lambda vs: int(sum(int(np.prod(v.shape)) for v in vs))  # noqa: E731
    tv = model.trainable_variables
    return {"trainable": n(tv), "trainable_cell": n([v for v in tv if _is_cell_name(getattr(v, "path", v.name))]),
            "total": n(model.weights)}


def stage_freeze_probe(job, flags_obj):
    """Trainable parameters of the search supernet and of a discrete-cell network built with ``freeze_u_net=True``
    (no data, no weights; 3D also the adapter-only network): only the cell weights may be trainable."""
    if job.get("dim") == 3:
        from src.cnn.utils.network_3d import AdapterOnlyNetwork3D, GeneratedNetwork3D, SearchNetwork3D

        shape = tuple(job.get("patch_size") or (64, 64, 64)) + (1,)
        s = SearchNetwork3D(input_shape=shape, num_classes=4, num_nodes=flags_obj.num_nodes,
                            num_reduction_nodes=flags_obj.num_reduction_nodes, freeze_u_net=True)
        out = {"search": _trainable_summary(s.model)}
        out["search"]["optimised_cell_weights"] = int(sum(int(v.numpy().size) for v in s.cell_weights))
        out["train"] = _trainable_summary(GeneratedNetwork3D(input_shape=shape, num_classes=4, genotype=job["genotype"],
                                                             freeze_u_net=True).model)
        out["adapter_only"] = _trainable_summary(AdapterOnlyNetwork3D(input_shape=shape, num_classes=4,
                                                                      freeze_u_net=True).model)
        return out
    from src.cnn.utils.network import GeneratedNetwork, Network

    kw = _network_kwargs_2d(flags_obj, 1, 4)
    s = Network(**kw, num_nodes=flags_obj.num_nodes, num_reduction_nodes=flags_obj.num_reduction_nodes,
                freeze_backbone=True, initialize_alphas=True, pass_cells=True, init_cells=True, freeze_u_net=True,
                u_net_weights=None)
    out = {"search": _trainable_summary(s.model)}
    out["search"]["optimised_cell_weights"] = int(sum(int(v.numpy().size) for v in s.cell_weights))
    g = GeneratedNetwork(**kw, cells_genotype=job["genotype"], freeze_backbone=True, freeze_u_net=True)
    out["train"] = _trainable_summary(g.model)
    return out


def _set_seed(seed):
    import src.cnn.utils.utils as tf_utils

    tf_utils.SEED = int(seed)  # read by the modules imported afterwards (``from ... import SEED``)
    if hasattr(tf_utils, "set_global_determinism"):
        tf_utils.set_global_determinism(seed=int(seed), deterministic=False)


def _model_dir(job, *parts):
    sub = "nnunet3d" if job["dim"] == 3 else "nnunet"
    return os.path.join(job["results_path"], job["dataset_name"], sub, *parts)


def _best_weights(path):
    from src.cnn.utils.utils import get_best_weights_path, get_weights_in_dir

    files = get_weights_in_dir(path)
    if not files:
        raise FileNotFoundError(f"no .weights.h5 in {path}")
    return os.path.join(path, get_best_weights_path(files))


# ---------------------------------------------------------------------------------------------- build TFRecords
_GENERATORS_2D = {"acdc_2017": "ACDCTFRecordsGenerator", "amos_2022": "AMOSTFRecordsGenerator",
                  "brats_2023": "BraTSTFRecordsGenerator", "kits_2023": "KiTSTFRecordsGenerator"}


def stage_build(job):
    import src.cnn.utils.dataset.generators as gens

    name = job["dataset_name"]
    if job["dim"] == 3:
        from src.cnn.utils.dataset.generators.tfrecords_3d import TFRecordsGenerator3D

        if job.get("split"):
            def _build_split(self, seed=None):
                return _split_ids(self.list_all_cases(), job)

            TFRecordsGenerator3D._build_split = _build_split
        cls = getattr(gens, _GENERATORS_2D[name].replace("Generator", "Generator3D"))
        gen = cls(data_path=job["data_dir"], validation_part=job.get("validation_part", 0.1), shuffle=True,
                  normalize=True, test=True, stratify=False)
        out = os.path.join(job["tfrecords_path"], name, "tfrecords-3d")
    else:
        from src.cnn.utils.dataset.generators.tfrecords import TFRecordsGenerator

        if job.get("split"):
            def _init_ids(self, seed=None, stratify=True):
                return _split_ids(self.list_all_cases(), job)

            TFRecordsGenerator.init_train_and_val_ids = _init_ids
        cls = getattr(gens, _GENERATORS_2D[name])
        gen = cls(data_path=job["data_dir"], validation_part=job.get("validation_part", 0.1), shuffle=True,
                  standardize=False, normalize=True, crop=True, test=True)
        out = os.path.join(job["tfrecords_path"], name, "tfrecords")
    counts = {k: len(v) for k, v in gen.dataset.items()}
    print(f"[iacstudio] TFRecords split (cases): {counts}", flush=True)
    gen.generate_tfrecords(result_path=out)
    return {"path": out, "cases": counts, "case_ids": {k: list(v) for k, v in gen.dataset.items()}}


# ---------------------------------------------------------------------------------------------- 2D glue
def _network_kwargs_2d(flags_obj, num_channels, num_classes):
    from src.cnn.utils.dataset.consts import CROP_SIZE

    return dict(input_shape=(CROP_SIZE, CROP_SIZE, int(num_channels)), num_filters_list=[32, 64, 128, 256, 512, 512],
                num_classes=int(num_classes), encoder_block_size=flags_obj.encoder_block_size,
                decoder_block_size=flags_obj.decoder_block_size, activation=flags_obj.activation,
                output_activation=flags_obj.output_activation, pool_method=flags_obj.pool_method,
                unpool_method=flags_obj.unpool_method, backbone_name="nnunet", weights=flags_obj.weights,
                batch_normalization=flags_obj.batch_normalization, freeze_bn=flags_obj.freeze_bn, name=flags_obj.name)


def _random_crop_reader(DatasetReader, p_fg):
    """``DatasetReader`` variant for ``dataset.train_crop = random`` (IAC Studio): the records are shuffled every epoch
    and each slice gets a new 128x128 crop, centred on a random foreground pixel with probability ``p_fg`` and placed
    uniformly otherwise (``_biased_crop`` of the reference code, without the other augmentations)."""
    import tensorflow as tf
    from src.cnn.utils.dataset.consts import CROP_SIZE
    from src.cnn.utils.dataset.dataset_reader import _biased_crop

    class RandomCropReader(DatasetReader):
        def _random_crop(self, img, lbl_tuple):
            lbl = lbl_tuple[0]
            h, w = tf.shape(img)[0], tf.shape(img)[1]
            th, tw = tf.maximum(h, CROP_SIZE), tf.maximum(w, CROP_SIZE)
            img = tf.image.resize_with_crop_or_pad(img, th, tw)
            lbl = tf.image.resize_with_crop_or_pad(lbl, th, tw)
            img, lbl = _biased_crop(img, lbl, CROP_SIZE, p_fg=p_fg)
            img = tf.ensure_shape(img, (CROP_SIZE, CROP_SIZE, self.num_channels))
            lbl = tf.ensure_shape(lbl, (CROP_SIZE, CROP_SIZE, self.num_classes))
            return img, (lbl, lbl, lbl, lbl)

        def __call__(self, meta=False, *args, **kwargs):
            ds = tf.data.TFRecordDataset(self.tfrecords_paths, compression_type="GZIP")
            ds = ds.shuffle(max(self.num_records, 1), reshuffle_each_iteration=True)
            ds = ds.map(self._process_example, num_parallel_calls=tf.data.AUTOTUNE)
            ds = ds.map(self._random_crop, num_parallel_calls=tf.data.AUTOTUNE)
            if self.repeat:
                ds = ds.repeat()
            ds = ds.batch(self.batch_size, drop_remainder=False)
            return ds.prefetch(tf.data.AUTOTUNE) if self.prefetch else ds

    return RandomCropReader


def _readers_2d(job, subdir, batch_size, train_repeat=True, eval_repeat=False, eval_batch_size=None):
    from src.cnn.utils.dataset.consts import EVAL, TRAIN
    from src.cnn.utils.dataset.dataset_reader import DatasetReader

    root = os.path.join(job["tfrecords_path"], job["dataset_name"], subdir)
    # train_crop = fixed: the readers of the 2D scripts (same crop around the foreground centroid, file order)
    reader = (_random_crop_reader(DatasetReader, float(job.get("foreground_probability", 0.66)))
              if job.get("train_crop", "fixed") == "random" else DatasetReader)
    tr = reader(tfrecords_paths=os.path.join(root, TRAIN + ".tfrecords"), batch_size=batch_size, augment=False,
                repeat=train_repeat)
    ev = DatasetReader(tfrecords_paths=os.path.join(root, EVAL + ".tfrecords"), batch_size=eval_batch_size or batch_size,
                       prefetch=False, repeat=eval_repeat)
    return tr, ev


def _jit_compile(job):
    """``jit_compile`` of ``Model.compile`` for the 2D reference and final training.

    Under ``mixed_float16`` the XLA-compiled train step accumulates the weight gradient of the first convolution
    (1 input channel, a sum over batch x 128 x 128 positions) in float16, which overflows. The loss-scale optimiser then
    skips the step and halves the scale on almost every step, and training stalls (seen with ``train_crop = random``:
    the reference stayed at val_loss ~1.0, Dice 0.07). Without XLA, cuDNN accumulates in float32. Keras' default
    (``"auto"``, XLA on GPU) is kept in float32.
    """
    return False if job.get("mixed_precision") else "auto"


def _callbacks(result_path, early_stopping_patience=None):
    import tensorflow as tf

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(mode="min", filepath=os.path.join(result_path, "{val_loss:.3f}_{epoch:02d}.weights.h5"),
                                           monitor="val_loss", save_best_only=True, save_weights_only=True, save_freq="epoch"),
        tf.keras.callbacks.TensorBoard(log_dir=os.path.join(result_path, "logs"), histogram_freq=0),
        tf.keras.callbacks.CSVLogger(os.path.join(result_path, "training_log.csv"),
                                     append=os.path.exists(os.path.join(result_path, "training_log.csv"))),
    ]
    try:  # keep only the best checkpoint (each 2D file holds weights + optimiser state, ~250 MB), as the 3D scripts do
        from src.cnn.utils.checkpoints import KeepBestCheckpointOnly

        callbacks.append(KeepBestCheckpointOnly(checkpoints_dir=result_path, cleanup_interval=5))
    except ImportError:
        pass
    if early_stopping_patience:  # the best val-loss checkpoint is kept and evaluated either way
        callbacks.append(tf.keras.callbacks.EarlyStopping(monitor="val_loss", mode="min",
                                                          patience=int(early_stopping_patience)))
    return callbacks


def _reference_2d(job, flags_obj):
    import tensorflow as tf
    from src.cnn.utils.network import Network
    from src.cnn.utils.nnunet.loss import build_nnunet_loss
    from src.cnn.utils.utils import get_last_epoch_weights_path, get_weights_in_dir

    tr, ev = _readers_2d(job, "tfrecords", job["batch_size"])
    result_path = _model_dir(job, "trained-u-net")
    os.makedirs(result_path, exist_ok=True)
    losses, loss_weights, metrics = build_nnunet_loss(num_classes=tr.get_num_classes(), ds_depth=4, w_dice=0.5)
    network = Network(**_network_kwargs_2d(flags_obj, tr.get_num_channels(), tr.get_num_classes()),
                      num_nodes=flags_obj.num_nodes, num_reduction_nodes=flags_obj.num_reduction_nodes,
                      freeze_backbone=False, initialize_alphas=False, pass_cells=False, init_cells=False, freeze_u_net=False)
    initial_epoch = 0
    files = get_weights_in_dir(result_path)
    if files:
        initial_epoch, w = get_last_epoch_weights_path(filenames=files)
        network.model.load_weights(os.path.join(result_path, w))
    network.model.compile(optimizer=tf.keras.optimizers.Adam(1e-4, clipnorm=1.0), loss=losses, loss_weights=loss_weights,
                          metrics=metrics, jit_compile=_jit_compile(job))
    network.model.fit(tr(), initial_epoch=initial_epoch, steps_per_epoch=len(tr), epochs=job["epochs"],
                      callbacks=_callbacks(result_path), validation_data=ev(), verbose=2)
    return {"path": result_path}


def _search_2d(job, flags_obj):
    import tensorflow as tf
    from src.cnn.utils.architect import Architect
    from src.cnn.utils.network import Network
    from src.cnn.utils.nnunet.loss import build_nnunet_loss

    # Shapley: the validation reader also provides the Monte Carlo batches (batch 16 in the Scientific Reports paper)
    tr, ev = _readers_2d(job, "tfrecords-search", job["batch_size"], train_repeat=False, eval_repeat=True,
                         eval_batch_size=job.get("shapley_batch_size") if job["mode"] == "shapley" else None)
    result_path = _model_dir(job, f"search-iac-{job['mode']}")
    os.makedirs(result_path, exist_ok=True)
    losses, loss_weights, _ = build_nnunet_loss(num_classes=tr.get_num_classes(), ds_depth=4, w_dice=0.5)
    network = Network(**_network_kwargs_2d(flags_obj, tr.get_num_channels(), tr.get_num_classes()),
                      num_nodes=flags_obj.num_nodes, num_reduction_nodes=flags_obj.num_reduction_nodes,
                      freeze_backbone=flags_obj.freeze_backbone, initialize_alphas=True, pass_cells=True, init_cells=True,
                      freeze_u_net=True, u_net_weights=job["reference_weights"])
    arch = Architect(batch_size=job["batch_size"], num_epochs=job["epochs"], network=network,
                     architecture_optimizer=tf.keras.optimizers.Adam(), optimizer=tf.keras.optimizers.SGD(),
                     loss_fn=losses[0], loss_fns=losses, results_path=result_path, learning_rate=flags_obj.learning_rate,
                     min_learning_rate=flags_obj.min_learning_rate, cos_power=flags_obj.enable_cos_power_annealing,
                     profiler=False, monte_carlo_samples=int(job.get("shapley_mc_samples", 10)),
                     loss_weights=loss_weights)
    arch.shapley_cache_encoder = bool(job.get("shapley_cache_encoder", False))  # IAC Studio speed-ups (same values)
    if job["mode"] == "lth":
        arch.fast_simple_search(train_dataset=tr, validation_dataset=ev, warming_up_epochs=job["warmup_epochs"])
    elif job["mode"] == "shapley":
        arch.fast_simple_search_shapley(train_dataset=tr, validation_dataset=ev, warming_up_epochs=job["warmup_epochs"])
    else:
        arch.fast_simple_search_base(train_dataset=tr, validation_dataset=ev, warming_up_epochs=job["warmup_epochs"])
    genotype = str(network.get_genotype())
    with open(os.path.join(result_path, "genotype.txt"), "w") as fh:
        fh.write(genotype + "\n")
    return {"path": result_path, "genotype": genotype}


def _train_2d(job, flags_obj):
    import tensorflow as tf
    from src.cnn.utils.network import GeneratedNetwork
    from src.cnn.utils.nnunet.loss import build_nnunet_loss

    tr, ev = _readers_2d(job, "tfrecords", job["batch_size"])
    result_path = _model_dir(job, "trained-with-cell", job["tf_name"])
    os.makedirs(result_path, exist_ok=True)
    with open(os.path.join(result_path, "genotype.txt"), "w") as fh:
        fh.write(job["genotype"] + "\n")
    losses, loss_weights, metrics = build_nnunet_loss(num_classes=tr.get_num_classes(), ds_depth=4, w_dice=0.5)
    epochs = job["epochs"]
    steps = len(tr)
    total = epochs * steps
    warmup = int(round(job.get("warmup_fraction", 0.1) * epochs)) * steps
    lr0 = job.get("lr", 1e-3)

    class WarmUpThenCosine(tf.keras.optimizers.schedules.LearningRateSchedule):  # as in train_nnunet_iac_model.py
        def __init__(self, initial_lr, warmup_steps, total_steps, alpha=1e-6):
            self.initial_lr = tf.cast(initial_lr, tf.float32)
            self.warmup_steps = tf.cast(max(warmup_steps, 1), tf.float32)
            self.cosine_fn = tf.keras.optimizers.schedules.CosineDecay(
                initial_learning_rate=self.initial_lr, decay_steps=tf.cast(max(total_steps - warmup_steps, 1), tf.int32),
                alpha=alpha)

        def __call__(self, step):
            step_f = tf.cast(step, tf.float32)
            return tf.where(step_f < self.warmup_steps, (step_f / self.warmup_steps) * self.initial_lr,
                            self.cosine_fn(tf.cast(step, tf.int32)))

    init = None
    if job.get("search_init"):
        cand = os.path.join(_model_dir(job, f"search-iac-{job['search_init']}"), "init_weights", "1.000_00.weights.h5")
        init = cand if os.path.exists(cand) else None
    network = GeneratedNetwork(**_network_kwargs_2d(flags_obj, tr.get_num_channels(), tr.get_num_classes()),
                               cells_genotype=job["genotype"], freeze_backbone=flags_obj.freeze_backbone,
                               u_net_weights=job["reference_weights"], freeze_u_net=True, search_weights_path=init)
    network.model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=WarmUpThenCosine(lr0, warmup, total)),
                          loss=losses, loss_weights=loss_weights, metrics=metrics, jit_compile=_jit_compile(job))
    network.model.fit(tr(), steps_per_epoch=steps, epochs=epochs, validation_data=ev(), verbose=2,
                      callbacks=_callbacks(result_path, job.get("early_stopping_patience")))
    return {"path": result_path, "search_init_weights": init}


def _eval_2d(job, flags_obj):
    import pandas as pd
    import tensorflow as tf
    from src.cnn.eval_hd95_only import eval_per_patient_hd95_only
    from src.cnn.eval_per_patient_nn_with_flops import eval_per_patient_nn
    from src.cnn.utils.dataset.consts import TEST
    from src.cnn.utils.dataset.dataset_reader import DatasetReader
    from src.cnn.utils.network import GeneratedNetwork, Network

    root = os.path.join(job["tfrecords_path"], job["dataset_name"], "tfrecords")
    test = DatasetReader(tfrecords_paths=os.path.join(root, TEST + ".tfrecords"), batch_size=job["batch_size"],
                         prefetch=False, repeat=False)
    _, _, num_channels, num_classes = test.get_images_dimensions()
    num_channels, num_classes = int(num_channels.numpy()), int(num_classes.numpy())
    name = job["tf_name"]
    if name == "reference":
        weights = _best_weights(_model_dir(job, "trained-u-net"))
        network = Network(**_network_kwargs_2d(flags_obj, num_channels, num_classes), num_nodes=flags_obj.num_nodes,
                          num_reduction_nodes=flags_obj.num_reduction_nodes, freeze_backbone=False, u_net_weights=weights,
                          initialize_alphas=False, pass_cells=False, init_cells=False, freeze_u_net=False)
    else:
        wdir = _model_dir(job, "trained-with-cell", name)
        with open(os.path.join(wdir, "genotype.txt")) as fh:
            genotype = fh.read().strip()
        network = GeneratedNetwork(**_network_kwargs_2d(flags_obj, num_channels, num_classes), cells_genotype=genotype,
                                   freeze_backbone=flags_obj.freeze_backbone, u_net_weights=_best_weights(wdir),
                                   freeze_u_net=True, evaluation=True)
    out = _model_dir(job, "evaluation", name)
    os.makedirs(out, exist_ok=True)
    dice_csv = os.path.join(out, f"{name}_per_patient_dice.csv")
    hd_csv = os.path.join(out, f"{name}_per_patient_hd95.csv")
    stats_csv = os.path.join(out, f"{name}_model_stats.csv")
    if os.path.exists(stats_csv):
        os.remove(stats_csv)
    dice = eval_per_patient_nn(test, network.model, num_classes=num_classes, dataset_name=job["dataset_name"],
                               method_name=name, bg_class=0, save_csv_path=dice_csv, model_stats_csv_path=stats_csv,
                               measure_latency_runs=job.get("latency_runs", 10))
    hd = eval_per_patient_hd95_only(test, network.model, num_classes=num_classes, dataset_name=job["dataset_name"],
                                    method_name=name, bg_class=0, save_csv_path=hd_csv)
    keys = ["dataset", "patient_id", "method", "class"]
    merged = pd.merge(pd.DataFrame(dice), pd.DataFrame(hd)[keys + ["hd95"]], on=keys, how="left")
    merged.to_csv(os.path.join(out, f"{name}_per_patient.csv"), index=False)
    tf.keras.backend.clear_session()
    return {"path": out}


def _gaussian_np(patch, sigma_scale=0.125):
    import numpy as np

    g = np.ones(patch, dtype=np.float32)
    for ax, p in enumerate(patch):
        r = np.exp(-((np.arange(p) - (p - 1) / 2) ** 2) / (2 * (p * sigma_scale) ** 2)).astype(np.float32)
        g = g * r.reshape([-1 if i == ax else 1 for i in range(len(patch))])
    return np.maximum(g / g.max(), 1e-3)


def _starts(size, patch, overlap):
    step = max(1, int(patch * (1 - overlap)))
    pos = list(range(0, max(size - patch, 0) + 1, step))
    if pos[-1] != size - patch:
        pos.append(size - patch)
    return pos


def _slice_axis_order(gen, shape):
    """Axis order applied by the TF generators to the NIfTI arrays (slice axis moved last)."""
    order = [0, 1, 2]
    if gen.is_slice_first:
        order = [1, 2, 0]
    elif gen.is_not_specified_slice:
        k = min(range(3), key=lambda i: shape[i])
        order = [i for i in range(3) if i != k] + [k]
    return order


def stage_predict_2d(job, flags_obj):
    """IAC Studio evaluation of the TF 2D models on whole test volumes: every slice of every test case (not only the
    stored slices), covered with 128x128 windows (overlap, Gaussian weighting) as in the PyTorch evaluation. Writes
    the predicted and ground-truth label volumes with the voxel spacing; the metrics are computed by IAC Studio
    with the same code for both backends."""
    import nibabel as nib
    import numpy as np
    import src.cnn.utils.dataset.generators as gens
    import tensorflow as tf
    from src.cnn.utils.dataset.consts import CROP_SIZE, TEST
    from src.cnn.utils.dataset.dataset_reader import DatasetReader
    from src.cnn.utils.dataset.generators.tfrecords import TFRecordsGenerator
    from src.cnn.utils.network import GeneratedNetwork, Network

    if job.get("split"):  # the patient split of the study, as in stage_build
        def _init_ids(self, seed=None, stratify=True):
            return _split_ids(self.list_all_cases(), job)
    else:  # explicit case ids (tfrecords_cases.json); skip the generator's own split
        def _init_ids(self, seed=None, stratify=True):
            return [], [], []
    TFRecordsGenerator.init_train_and_val_ids = _init_ids
    gen = getattr(gens, _GENERATORS_2D[job["dataset_name"]])(data_path=job["data_dir"], validation_part=0.1,
                                                              shuffle=True, standardize=False, normalize=True,
                                                              crop=True, test=True)
    case_ids = list(gen.dataset.get(TEST, [])) if job.get("split") else list(job["case_ids"])
    root = os.path.join(job["tfrecords_path"], job["dataset_name"], "tfrecords")
    probe = DatasetReader(tfrecords_paths=os.path.join(root, TEST + ".tfrecords"), batch_size=1, prefetch=False,
                          repeat=False)
    num_channels, num_classes = int(probe.get_num_channels()), int(probe.get_num_classes())
    name = job["tf_name"]
    if name == "reference":
        network = Network(**_network_kwargs_2d(flags_obj, num_channels, num_classes), num_nodes=flags_obj.num_nodes,
                          num_reduction_nodes=flags_obj.num_reduction_nodes, freeze_backbone=False,
                          u_net_weights=_best_weights(_model_dir(job, "trained-u-net")), initialize_alphas=False,
                          pass_cells=False, init_cells=False, freeze_u_net=False)
    else:
        wdir = _model_dir(job, "trained-with-cell", name)
        with open(os.path.join(wdir, "genotype.txt")) as fh:
            genotype = fh.read().strip()
        network = GeneratedNetwork(**_network_kwargs_2d(flags_obj, num_channels, num_classes), cells_genotype=genotype,
                                   freeze_backbone=flags_obj.freeze_backbone, u_net_weights=_best_weights(wdir),
                                   freeze_u_net=True, evaluation=True)
    model = network.model

    @tf.function
    def infer(x):
        y = model(x, training=False)
        return tf.cast(y[-1] if isinstance(y, (list, tuple)) else y, tf.float32)  # full-resolution head

    p, bs = CROP_SIZE, int(job.get("batch_size", 32))
    overlap = float(job.get("overlap", 0.5))
    weight = _gaussian_np((p, p)) if job.get("gaussian", True) else np.ones((p, p), np.float32)
    out_dir = os.path.join(job["out_dir"], "cases")
    os.makedirs(out_dir, exist_ok=True)
    cases = []
    for sid in case_ids:
        t0 = time.time()
        img, lbl = gen.get_study(sid)  # (H, W, Z, C) normalised as for training, one-hot (H, W, Z, K)
        img = np.transpose(np.asarray(img, np.float32), (2, 0, 1, 3))  # (Z, H, W, C)
        gt = np.argmax(np.transpose(np.asarray(lbl), (2, 0, 1, 3)), axis=-1).astype(np.uint8)
        z, h, w = img.shape[:3]
        ph, pw = max(h, p), max(w, p)
        top, left = (ph - h) // 2, (pw - w) // 2
        x = np.zeros((z, ph, pw, img.shape[3]), np.float32)
        x[:, top:top + h, left:left + w] = img
        acc = np.zeros((z, ph, pw, num_classes), np.float32)
        norm = np.zeros((ph, pw), np.float32)
        for y0 in _starts(ph, p, overlap):
            for x0 in _starts(pw, p, overlap):
                for z0 in range(0, z, bs):
                    prob = infer(tf.constant(x[z0:z0 + bs, y0:y0 + p, x0:x0 + p])).numpy()
                    acc[z0:z0 + bs, y0:y0 + p, x0:x0 + p] += prob * weight[None, :, :, None]
                norm[y0:y0 + p, x0:x0 + p] += weight
        pred = np.argmax(acc[:, top:top + h, left:left + w] / norm[top:top + h, left:left + w, None], -1)
        ref = nib.load(gen.images_path_pattern.format(sid, gen.lbl_data_type))
        zooms = [float(v) for v in ref.header.get_zooms()[:3]]
        order = _slice_axis_order(gen, ref.shape[:3])
        spacing = [zooms[order[2]], zooms[order[0]], zooms[order[1]]]  # (Z, H, W)
        patient = tf_case_group(job["dataset_kind"], sid)
        case_id = sid.replace("/", "_")
        if job["dataset_kind"] == "acdc" and hasattr(gen, "_patient_frames"):  # same ids as the PyTorch reader
            frames = gen._patient_frames(patient)
            case_id = f"{patient}_{'ED' if sid == frames[0] else 'ES'}"
        path = os.path.join(out_dir, case_id + ".npz")
        np.savez_compressed(path, pred=pred.astype(np.uint8), gt=gt, spacing=np.asarray(spacing))
        cases.append({"case_id": case_id, "group": patient, "file": path, "seconds": time.time() - t0})
        print(f"[iacstudio] predicted {case_id} ({z} slices) in {time.time() - t0:.1f}s", flush=True)
    tf.keras.backend.clear_session()
    return {"cases": cases, "num_classes": num_classes, "num_params": int(model.count_params())}


# ---------------------------------------------------------------------------------------------- 3D (reference entry points)
def _reference_3d(job, flags_obj):
    import src.cnn.train_nnunet_3d_model as m

    m.train(None)
    return {"path": _model_dir(job, "trained-u-net")}


def _search_3d(job, flags_obj):
    import src.cnn.search_nnunet_3d_iac_model as m

    m.search(None)
    path = _model_dir(job, f"search-iac-{job['mode']}")
    with open(os.path.join(path, "genotype.txt")) as fh:
        return {"path": path, "genotype": fh.read().strip()}


def _train_3d(job, flags_obj):
    import src.cnn.train_nnunet_3d_iac_model as m

    m.train(None)
    return {"path": _model_dir(job, "trained-with-cell", job["tf_name"])}


def _eval_3d(job, flags_obj):
    import src.cnn.eval_nnunet_3d_model_patient_level as m

    cases, info = [], {}
    if job.get("volumes_dir"):  # IAC Studio: keep the label volumes so that the metrics use the shared code
        import numpy as np
        import src.cnn.eval_per_patient_nn_with_flops_3d as e3

        out_dir = os.path.join(job["volumes_dir"], "cases")
        os.makedirs(out_dir, exist_ok=True)
        current, iter_cases, metrics = {}, e3._iter_cases, e3._compute_patient_metrics

        def _iter(path):
            for image, label, meta in iter_cases(path):
                current.update(meta=meta, t0=time.time())
                yield image, label, meta

        def _metrics(prediction, target, spacing, num_classes, bg_class):
            cid = str(current["meta"]["case_id"])
            path = os.path.join(out_dir, cid.replace("/", "_") + ".npz")
            np.savez_compressed(path, pred=np.asarray(prediction).astype(np.uint8),
                                gt=np.asarray(target).astype(np.uint8), spacing=np.asarray(spacing, np.float64))
            cases.append({"case_id": cid, "group": tf_case_group(job["dataset_kind"], cid), "file": path,
                          "seconds": time.time() - current["t0"]})
            info["num_classes"] = int(num_classes)
            return metrics(prediction, target, spacing, num_classes, bg_class)

        e3._iter_cases, e3._compute_patient_metrics = _iter, _metrics
    m.evaluate_method(job["dataset_name"], job["tf_name"])
    return {"path": _model_dir(job, "evaluation", job["tf_name"]), "cases": cases, **info}


# ---------------------------------------------------------------------------------------------- search history
def stage_export_search(job):
    """Per-epoch genotype and scalars from the TensorBoard logs of a search (``@epoch=N`` genotypes, curves)."""
    import tensorflow as tf

    logdir = os.path.join(job["search_dir"], "logs")
    epochs: dict[int, dict] = {}
    tags = {"darts-search/epoch/genotype": "genotype", "darts-search/epoch/train_loss": "train_loss",
            "darts-search/epoch/val_loss": "val_loss", "darts-search/epoch/val_dice_coef": "val_dice",
            "darts-search/epoch/train_dice_coef": "train_dice"}
    files = sorted(os.path.join(logdir, f) for f in os.listdir(logdir)) if os.path.isdir(logdir) else []
    for f in files:
        for event in tf.compat.v1.train.summary_iterator(f):
            for v in event.summary.value:
                key = tags.get(v.tag)
                if key is None:
                    continue
                rec = epochs.setdefault(int(event.step), {"epoch": int(event.step)})
                if v.HasField("tensor"):
                    val = tf.make_ndarray(v.tensor)
                    val = val.item() if hasattr(val, "item") and val.size == 1 else val
                    rec[key] = val.decode() if isinstance(val, bytes) else (float(val) if key != "genotype" else str(val))
                else:
                    rec[key] = float(v.simple_value)
    out = [epochs[k] for k in sorted(epochs)]
    with open(os.path.join(job["search_dir"], "iacstudio_search_history.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return {"epochs": len(out)}


# ---------------------------------------------------------------------------------------------- dispatch
def stage_info(job):
    import tensorflow as tf

    return {"tensorflow": tf.__version__, "gpus": [d.name for d in tf.config.list_physical_devices("GPU")],
            "python": sys.version.split()[0]}


def stage_build_probe(job, flags_obj):
    """Build the 2D search supernet once (no data, no weights): does the configured K / edge normalisation build in
    this TensorFlow environment?"""
    import traceback as tb

    try:
        from src.cnn.utils.network import Network

        net = Network(**_network_kwargs_2d(flags_obj, 1, 4), num_nodes=flags_obj.num_nodes,
                      num_reduction_nodes=flags_obj.num_reduction_nodes, freeze_backbone=True, initialize_alphas=True,
                      pass_cells=True, init_cells=True, freeze_u_net=False, u_net_weights=None)
        import gc

        import src.cnn.utils.operations.consts as consts
        from src.cnn.utils.operations.modules import SplitSoftmax

        split = [o for o in gc.get_objects() if isinstance(o, SplitSoftmax)]
        return {"ok": True, "parameters": int(net.model.count_params()),
                "beta_normalization": getattr(consts, "BETA_NORMALIZATION", "softmax (external checkout)"),
                "capped_edge_layers": sum(bool(getattr(o, "capped", False)) for o in split), "edge_layers": len(split)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                "where": tb.format_exc().strip().splitlines()[-6:]}


_STAGES = {"reference": (_reference_2d, _reference_3d), "search": (_search_2d, _search_3d),
           "train": (_train_2d, _train_3d), "eval": (_eval_2d, _eval_3d)}


def main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    with open(argv[0]) as fh:
        job = json.load(fh)
    stage = job["stage"]
    repo = os.path.expanduser(job["repo"])
    if repo not in sys.path:
        sys.path.insert(0, repo)  # the working directory stays outside the repository (nothing is written there)
    if job.get("gpu_memory_limit_mb"):  # before TensorFlow initialises the GPU (runtime.gpu_memory_limit_mb)
        import tensorflow as tf

        for gpu in tf.config.list_physical_devices("GPU"):
            tf.config.set_logical_device_configuration(
                gpu, [tf.config.LogicalDeviceConfiguration(memory_limit=int(job["gpu_memory_limit_mb"]))])
    if job["stage"] not in ("info", "export_search"):
        _apply_reference_settings(job)
    marker_dir = job.get("marker_dir")
    t0 = time.time()
    try:
        if marker_dir:
            _mark(marker_dir, stage, RUNNING, {"started": t0, "pid": os.getpid()})
        if stage == "info":
            result = stage_info(job)
        elif stage == "export_search":
            result = stage_export_search(job)
        else:
            _set_seed(job.get("seed", 1))
            if job.get("mixed_precision"):
                # The 2D scripts of the IAC papers set this policy at import (not in the published repository).
                from tensorflow.keras import mixed_precision
                mixed_precision.set_global_policy(mixed_precision.Policy("mixed_float16"))
            flags_obj = _flags(job)
            if stage == "build":
                result = stage_build(job)
            elif stage == "build_probe":
                result = stage_build_probe(job, flags_obj)
            elif stage == "freeze_probe":
                result = stage_freeze_probe(job, flags_obj)
            elif stage == "predict_2d":
                result = stage_predict_2d(job, flags_obj)
            else:
                result = _STAGES[stage][0 if job["dim"] == 2 else 1](job, flags_obj)
        result = {"stage": stage, "seconds": time.time() - t0, "finished": time.time(), **(result or {})}
        if marker_dir:
            _unmark(marker_dir, stage)
            _mark(marker_dir, stage, DONE, result)
        if job.get("result_file"):
            with open(job["result_file"], "w") as fh:
                json.dump(result, fh, indent=2)
        return 0
    except KeyboardInterrupt:
        print("[iacstudio] interrupted", flush=True)
        return 130
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
