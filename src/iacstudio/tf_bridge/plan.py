"""Mapping of a study onto the TensorFlow reference implementation and the compatibility report.

The report lists, for every setting of the study, whether the TF backend honours it (``mapped``), whether it is fixed
in the TF code and differs from the study (``warning``: the TF value is used), whether it cannot be expressed at all
(``error``: the study does not run) or a protocol difference worth knowing when comparing backends (``info``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

from iacstudio.config import CellMethod, StudyConfig, VariantConfig
from iacstudio.search_space.primitives import DEFAULT_PRIMITIVES
from iacstudio.tf_reference import UPSTREAM_COMMIT, is_bundled, resolve_repo

DATASET_NAMES = {"acdc": "acdc_2017", "amos22": "amos_2022", "brats2023": "brats_2023", "kits23": "kits_2023"}
SEARCH_MODES = {CellMethod.IAC: "base", CellMethod.IAC_LTH: "lth", CellMethod.IAC_SHAPLEY: "shapley"}
TF_BRATS_MODALITIES = ["t2f", "t1c"]
TF_2D_PATCH = [128, 128]


@dataclass
class CompatItem:
    level: str  # mapped | warning | error | info
    field: str
    message: str


@dataclass
class TFVariant:
    name: str
    method: CellMethod
    tf_name: str  # trained-with-cell/<tf_name>, evaluation/<tf_name>
    mode: str | None = None  # search mode (lth / base) for searched variants
    assignment: dict = field(default_factory=dict)


@dataclass
class TFPlan:
    dataset_name: str | None
    dim: int
    items: list[CompatItem] = field(default_factory=list)
    variants: list[TFVariant] = field(default_factory=list)

    @property
    def errors(self) -> list[CompatItem]:
        return [i for i in self.items if i.level == "error"]

    def to_dict(self) -> dict:
        return {"dataset_name": self.dataset_name, "dim": self.dim, "items": [asdict(i) for i in self.items],
                "variants": [{**asdict(v), "method": v.method.value} for v in self.variants]}

    def format(self) -> str:
        order = {"error": 0, "warning": 1, "info": 2, "mapped": 3}
        lines = []
        for i in sorted(self.items, key=lambda i: order[i.level]):
            lines.append(f"{i.level.upper():8s} {i.field:38s} {i.message}")
        return "\n".join(lines)


def cell_width_multiplier_2d(cfg: StudyConfig) -> float:
    """Inner width of the TF 2D cells relative to the reference code (num_filters // 4 = 1/8 of the skip channels of
    the 2D nnU-Net): 1 for width_ratio auto / 1/8, 8 for width_ratio 1."""
    r = cfg.cell.width_ratio
    return 1.0 if r == "auto" else float(r) / 0.125


NNUNET_2D_SKIPS = 5  # skip connections of the TF 2D nnU-Net (6 levels)


def _top_none_levels(v: VariantConfig, n_skips: int) -> int:
    """k when the per-skip overrides of a variant are exactly `method: none` on the k highest-resolution skips
    (indices n_skips - k ... n_skips - 1), else -1 (0 without overrides)."""
    if not v.skips:
        return 0
    idx = sorted(s.index for s in v.skips)
    k = len(idx)
    if idx != list(range(n_skips - k, n_skips)) or any(s.method != CellMethod.NONE for s in v.skips):
        return -1
    return k


def no_cell_top_levels_2d(cfg: StudyConfig) -> int:
    """Highest-resolution skip levels without a cell (bundled TF copy: NO_CELL_TOP_LEVELS_2D), taken from the enabled
    variants with cells; they must all use the same k."""
    if cfg.dataset.dimensionality != 2:
        return 0
    ks = {_top_none_levels(v, NNUNET_2D_SKIPS) for v in cfg.variants
          if v.enabled and v.default.method != CellMethod.NONE}
    ks.discard(-1)
    return ks.pop() if len(ks) == 1 else 0


def _uniform_assignment(v: VariantConfig, n_skips: int | None) -> tuple[dict | None, str | None]:
    """The TF code implants one cell type (one genotype) into every skip connection (the bundled copy can leave the
    highest-resolution levels of the 2D nnU-Net without a cell)."""
    base = v.default.model_dump(mode="json")
    if n_skips and _top_none_levels(v, n_skips) > 0:
        return base, None
    for s in v.skips:
        a = s.model_dump(mode="json", exclude={"index"})
        if a != base:
            return None, f"skip {s.index} differs from the default assignment"
    return base, None


def build_plan(cfg: StudyConfig) -> TFPlan:
    from iacstudio.engine.study import variant_order

    dim = cfg.dataset.dimensionality
    items: list[CompatItem] = []

    def add(level, fld, msg):
        items.append(CompatItem(level, fld, msg))

    def fixed(fld, value, tf_value, what=""):
        if value == tf_value:
            add("mapped", fld, f"{value!r} (fixed in the TF code{what})")
        else:
            add("warning", fld, f"{value!r} is ignored; the TF code uses {tf_value!r}{what}")

    # ---------------------------------------------------------------- dataset / split
    name = DATASET_NAMES.get(cfg.dataset.kind)
    if name is None:
        add("error", "dataset.kind", f"{cfg.dataset.kind!r} has no TF generator (supported: {', '.join(DATASET_NAMES)})")
    else:
        add("mapped", "dataset.kind", f"{cfg.dataset.kind} -> TF dataset {name}")
    if dim == 2:
        if list(cfg.dataset.patch_size) != TF_2D_PATCH:
            add("error", "dataset.patch_size", f"the TF 2D pipeline stores {TF_2D_PATCH} crops (CROP_SIZE)")
        for st in ("search", "train", "reference"):
            if getattr(cfg, st).patch_size not in (None, TF_2D_PATCH):
                add("error", f"{st}.patch_size", f"the TF 2D pipeline uses {TF_2D_PATCH}")
        fixed("dataset.background_slice_fraction", cfg.dataset.background_slice_fraction, 0.2, ", SLICE_KEEP_BG")
        if cfg.dataset.train_crop == "fixed":
            add("mapped", "dataset.train_crop", "fixed -> DatasetReader(augment=False) of the 2D scripts: the same crop "
                "around the foreground centroid in every epoch, records in file order")
        else:
            add("mapped", "dataset.train_crop", f"random -> training records shuffled every epoch, new crop per slice "
                f"(_biased_crop, foreground probability {cfg.dataset.foreground_probability:g}); the batches of the "
                "validation split used by the search (architecture steps, Shapley) keep the fixed crops")
        if cfg.backend.tensorflow.evaluation == "volumes":
            add("mapped", "backend.tensorflow.evaluation", "volumes: the TF models predict every slice of the test "
                "volumes (sliding window of 128x128), IAC Studio computes Dice/HD95 (mm) with the PyTorch code")
        else:
            add("warning", "backend.tensorflow.evaluation", "paper_crops: the stored test slices only (all foreground "
                "slices + 20% of the background slices), a 128x128 crop centred on the ground-truth foreground, classes "
                "absent in the ground truth ignored, HD95 in voxels; optimistic and not comparable with PyTorch")
    if cfg.dataset.kind == "brats2023" and (cfg.dataset.modalities or TF_BRATS_MODALITIES) != TF_BRATS_MODALITIES:
        add("error", "dataset.modalities", f"the TF generators read {TF_BRATS_MODALITIES}")
    fixed("dataset.normalization", cfg.dataset.normalization, "auto", " (TF generators normalise: z-score MRI, "
          "clipped z-score CT)")
    if cfg.dataset.target_spacing is not None:
        add("warning", "dataset.target_spacing", "ignored; the TF generators keep the native spacing")
    tfc = cfg.backend.tensorflow
    if is_bundled(tfc.repo):
        add("info", "backend.tensorflow.repo", f"bundled copy of the reference code ({UPSTREAM_COMMIT}) with the "
            "changes listed in iacstudio/tf_reference/UPSTREAM.md (2D backbone freezing, Keras 3 MixedOp weights, "
            "capped-tan option)")
    else:
        add("warning", "backend.tensorflow.repo", f"external checkout {tfc.repo} used as is: the corrections of the "
            "bundled copy (UPSTREAM.md) are not applied, e.g. the explicit 2D freezing of freeze_u_net")
    if tfc.results_dir and "{seed}" not in tfc.results_dir and len(cfg.runtime.seeds) > 1:
        add("error", "backend.tensorflow.results_dir", "several seeds need '{seed}' in the results directory")
    if tfc.use_app_split:
        add("mapped", "split", f"patient-level split of this study ({cfg.split.source}, seed {cfg.split.seed}) is "
            "injected into the TF generators; max_cases / case_filter restrict the cases")
    else:
        add("warning", "split", "TF generator split (validation_part, generator seed); patients differ from the "
            "PyTorch backend, so paired comparisons across backends use only the common test patients")
    if cfg.split.search_data == "train_halves":
        add("info", "split.search_data", "both backends search on two halves of the training data (weights / "
            "architecture); TF halves the training volumes, PyTorch the training patients")
    else:
        add("info", "split.search_data", "TF search uses the training data split in two halves (weights / "
            "architecture); PyTorch uses train / validation patients (train_val)")

    # ---------------------------------------------------------------- backbone / cells
    if cfg.backbone.kind != "nnunet_port" or cfg.backbone.preset not in ("auto", "tf2d", "tf3d"):
        add("error", "backbone", "the TF backend provides only the reference nnU-Net (nnunet_port, preset auto/tf2d/tf3d)")
    else:
        add("mapped", "backbone", f"reference {dim}D nnU-Net of the TF implementation")
    if cfg.backbone.weights:
        add("error", "backbone.weights", "PyTorch checkpoints cannot be loaded by the TF code; leave empty (the reference "
            "is trained by TF or imported from backend.tensorflow.results_dir)")
    c = cfg.cell
    if list(c.primitives) != list(DEFAULT_PRIMITIVES):
        add("error", "cell.primitives", f"the TF search space is fixed to {list(DEFAULT_PRIMITIVES)}")
    if c.edges_per_node != 2:
        add("error", "cell.edges_per_node", "the TF genotype keeps 2 inputs per node")
    if c.num_concat != c.num_nodes:
        add("error", "cell.num_concat", "TF concatenates all intermediate nodes")
    else:
        add("mapped", "cell.num_nodes", f"--num_nodes={c.num_nodes}")
    add("mapped", "cell.partial_channels", f"K = {c.partial_channels} (CHANNEL_PROPORTION_COEFFICIENT is set for the run)")
    fixed("cell.alpha_normalization", c.alpha_normalization, "global")
    fixed("cell.weight_init", c.weight_init, "glorot_uniform", ", Keras default of the TF cell layers")
    if c.op_style == "darts":
        add("error", "cell.op_style", "'darts' is implemented in PyTorch only; the TF cells use the reference layer order")
    if c.input_adapter != "style":
        add("error", "cell.input_adapter", f"{c.input_adapter!r} is implemented in PyTorch only")
    if c.output_adapter != "style":
        add("error", "cell.output_adapter", f"{c.output_adapter!r} is implemented in PyTorch only")
    if c.fusion != "replace":
        add("error", "cell.fusion", f"{c.fusion!r} is implemented in PyTorch only; the TF cells replace the concatenation")
    if c.beta_normalization == "capped_tan":
        if dim == 3:
            add("error", "cell.beta_normalization", "capped_tan exists only in the 2D TF code")
        else:
            add("mapped", "cell.beta_normalization", "capped_tan: SplitSoftmax uses StrengthEdgeWeightLayer + "
                "CustomSoftmaxLayer (2024 code of the IEEE Access paper)")
    else:
        add("mapped", "cell.beta_normalization", "softmax (masked softmax of SplitSoftmax)")
    if dim == 2:
        m = cell_width_multiplier_2d(cfg)
        if m != 1 and is_bundled(cfg.backend.tensorflow.repo):
            add("mapped", "cell.width_ratio", f"{c.width_ratio:g} -> inner width of the 2D cells x{m:g} "
                "(CELL_WIDTH_MULTIPLIER_2D of the bundled copy; cell output width unchanged)")
        elif m != 1:
            add("warning", "cell.width_ratio", f"{c.width_ratio!r} is ignored by an external checkout; its 2D cells use "
                "1/8 of the skip width")
    else:
        r = 1.0 if c.width_ratio == "auto" else float(c.width_ratio)
        div = round(1 / r) if r > 0 else 0
        if r <= 1 and div >= 1 and abs(1 / div - r) < 1e-6:
            add("mapped", "cell.width_ratio", f"{r:g} -> --iac_3d_cell_width_mode=skip --iac_3d_bottleneck_divisor={div}")
        else:
            add("error", "cell.width_ratio", "3D TF cells support ratios 1/k (k = 1, 2, ...)")

    # ---------------------------------------------------------------- search
    s = cfg.search
    add("mapped", "search.batch_size / warmup_epochs / epochs", f"batch {s.batch_size}, warm-up {s.warmup_epochs}, "
        f"IAC budget {s.iac_epochs}, IAC-LTH cap {s.lth_max_epochs}")
    if dim == 3:
        add("mapped", "search.patch_size", f"{cfg.stage_patch('search')}")
    wo = s.weights_optimizer
    fixed("search.weights_optimizer", (wo.name, wo.lr, wo.momentum, wo.weight_decay), ("sgd", 0.01, 0.0, 0.0),
          ", Keras SGD defaults")
    ao = s.arch_optimizer
    fixed("search.arch_optimizer", (ao.name, ao.lr), ("adam", 0.001), ", Keras Adam defaults")
    fixed("search.lth (eps0, kappa, z)", (s.lth_eps0, s.lth_kappa, s.lth_z_threshold), (1e-6, 2.0, 2.0))
    fixed("search.genotype_op_threshold", s.genotype_op_threshold, 0.3, ", CELL_OP_THRESHOLD")
    fixed("search.augmentation", s.augmentation, "none")
    if any(CellMethod(v.default.method) == CellMethod.IAC_SHAPLEY for v in cfg.variants if v.enabled):
        add("mapped", "search.shapley_max_epochs", f"{s.shapley_max_epochs} (search epochs of the Shapley mode)")
        fixed("search.shapley (ema_start, decay, z)",
              (s.shapley_ema_start_epoch, s.shapley_decay, s.shapley_z_threshold),
              (50, 0.3, 2.0), ", Architect.fast_simple_search_shapley")
        add("mapped", "search.shapley_mc_samples", f"{s.shapley_mc_samples} Monte Carlo samples per epoch")
        add("mapped", "search.shapley_cache_encoder",
            ("on: the frozen encoder is evaluated once per Monte Carlo batch (same values)" if s.shapley_cache_encoder
             else "off") + ("" if dim == 2 else "; 2D only, the 3D Shapley search uses the whole network"))
        if dim == 2:
            add("mapped", "search.shapley_batch_size", f"{s.shapley_batch_size} (batch of the search-validation reader, "
                "which also provides the Monte Carlo batches)")
        elif s.shapley_batch_size != s.batch_size:
            add("info", "search.shapley_batch_size", f"TF 3D draws the Shapley batches from the search-validation reader "
                f"(batch {s.batch_size}), not {s.shapley_batch_size}")
    if s.iterations_per_epoch:
        add("warning", "search.iterations_per_epoch", "ignored; TF iterates over the whole search split")

    # ---------------------------------------------------------------- training
    t = cfg.train
    add("mapped", "train.epochs / batch_size", f"{t.epochs} epochs, batch {t.batch_size}")
    if dim == 2:
        fixed("train.optimizer", t.optimizer.name, "adam")
        add("mapped", "train.optimizer.lr / schedule.warmup_fraction", f"Adam {t.optimizer.lr:g}, warm-up "
            f"{t.schedule.warmup_fraction:g} then cosine decay (as in train_nnunet_iac_model.py)")
        fixed("train.schedule.name", t.schedule.name, "warmup_cosine")
        fixed("train.augmentation", t.augmentation, "none", " (2D cell training)")
        add("mapped", "train.early_stopping_patience", f"{t.early_stopping_patience or 'off'} (val loss; the best "
            "val-loss checkpoint is evaluated)")
    else:
        add("mapped", "train.patch_size", f"{cfg.stage_patch('train')}")
        if t.optimizer.name not in ("adam", "adamw"):
            add("warning", "train.optimizer.name", f"{t.optimizer.name!r} is not available; TF uses Adam")
        sched = {"constant": "constant", "warmup_cosine": "cosine", "plateau": "plateau"}.get(t.schedule.name)
        if sched is None:
            add("warning", "train.schedule.name", f"{t.schedule.name!r} is not available; TF uses cosine")
        add("mapped", "train.optimizer / schedule", f"{t.optimizer.name} lr {t.optimizer.lr:g} -> {sched or 'cosine'}, "
            f"min lr {t.schedule.min_lr:g}, augmentation {t.augmentation}, early stopping "
            f"{t.early_stopping_patience or 'off'}")
    add("info", "train.grad_clip_norm", "TF cell training clips the gradient norm at 1.0" if dim == 3 else
        "TF 2D cell training does not clip gradients")
    if t.data != "train" or cfg.split.reference_fraction < 1:
        add("error", "train.data", "split.reference_fraction / train.data are implemented in PyTorch only")
    if t.anchor_l2 > 0:
        add("error", "train.anchor_l2", "L2-SP is implemented in PyTorch only")
    if t.cell_init == "identity":
        add("error", "train.cell_init", "'identity' is implemented in PyTorch only")
    elif t.cell_init == "search_final":
        add("warning", "train.cell_init", "'search_final' is not available; TF rewinds to the search initialisation")
    else:
        add("mapped", "train.cell_init", f"{t.cell_init} (search_init loads search-iac-<mode>/init_weights)")
    rewound = {CellMethod.IAC, CellMethod.IAC_SHAPLEY}
    if t.cell_init != "random" and any(a.method in rewound for v in cfg.variants if v.enabled
                                       for a in [v.default, *v.skips]):
        add("warning", "train.cell_init", "the TF search saves its initial cell weights only in IAC-LTH mode: IAC and "
            "IAC+Shapley cells are trained from a random initialisation in TF (as in the published runs), whereas "
            "PyTorch rewinds them; use train.cell_init: random for a like-for-like comparison of the backends")
    fixed("train.freeze_backbone", t.freeze_backbone, True)
    r = cfg.reference
    add("mapped", "reference.epochs / batch_size", f"{r.epochs} epochs, batch {r.batch_size}")
    fixed("reference.optimizer", (r.optimizer.name, r.optimizer.lr), ("adam", 0.0001), ", constant LR, clipnorm 1.0")
    lo = cfg.loss
    fixed("loss", (lo.dice_weight, lo.deep_supervision, lo.ignore_lowest_resolution), (0.5, True, False),
          ", nnU-Net Dice+CE with 4 deep-supervision heads")
    ev = cfg.evaluation
    if ev.split != "test":
        add("error", "evaluation.split", "the TF evaluation uses the test split")
    if dim == 3:
        add("mapped", "evaluation.sliding_window_overlap", f"{ev.sliding_window_overlap:g}")
    paper_eval = cfg.backend.tensorflow.evaluation == "paper_crops"
    if paper_eval:
        add("info", "evaluation.dice", "patient Dice of the TF evaluation scripts: TF averages the foreground classes "
            "present in the ground truth; PyTorch averages the classes present in the ground truth or the prediction "
            "(false positives of absent classes count as 0)")
        if ev.hd95:
            add("info", "evaluation.hd95", "TF computes HD95 with medpy (NaN when medpy is not installed in the TF "
                "environment)" + ("; in 2D without the voxel spacing (voxels), so not comparable with PyTorch (mm)"
                                  if dim == 2 else ""))
    add("mapped", "runtime.amp", "Keras global policy mixed_float16 (set in the 2D scripts of the IAC papers)" if cfg.runtime.amp
        else "float32 (Keras default; the 3D reference scripts use float32)")
    add("mapped", "runtime.seeds", f"{cfg.runtime.seeds} (src.cnn.utils.utils.SEED is set per run)")

    # ---------------------------------------------------------------- variants
    variants: list[TFVariant] = []
    modes_used: dict[str, str] = {}
    try:
        ordered = variant_order(cfg)
    except ValueError as exc:
        add("error", "variants", str(exc))
        ordered = []
    top_none = {}
    if dim == 2 and is_bundled(cfg.backend.tensorflow.repo):
        top_none = {v.name: _top_none_levels(v, NNUNET_2D_SKIPS) for v in ordered if v.default.method != CellMethod.NONE}
        ks = {k for k in top_none.values() if k >= 0}
        if len(ks) > 1:
            add("error", "variants", "the TF code builds one network layout per study: every variant with cells must "
                f"leave the same highest-resolution levels without a cell (found {sorted(ks)})")
        elif ks and ks.pop() > 0:
            add("mapped", "variants.skips", f"no cell on the {no_cell_top_levels_2d(cfg)} highest-resolution skip level(s) "
                "of the 2D nnU-Net (NO_CELL_TOP_LEVELS_2D of the bundled copy; plain concatenation there)")
    for v in ordered:
        a, why = _uniform_assignment(v, NNUNET_2D_SKIPS if top_none.get(v.name, 0) > 0 else None)
        if a is None:
            add("error", f"variants.{v.name}", f"per-skip assignments are not supported by the TF code ({why}); the same "
                "cell is implanted into every skip connection")
            continue
        m = CellMethod(a["method"])
        if a.get("width_ratio") is not None or a.get("inner_channels") is not None:
            add("error", f"variants.{v.name}", "per-variant cell widths are not supported; use cell.width_ratio")
        if m == CellMethod.NONE:
            add("info", f"variants.{v.name}", "no cell: identical to the reference model (reported as reference)")
            continue
        if m.is_skip_module:
            add("error", f"variants.{v.name}", f"{m.value} is a PyTorch skip module; the TF nnU-Net pipelines have no "
                "counterpart")
            continue
        if m == CellMethod.ADAPTER and dim == 2:
            add("error", f"variants.{v.name}", "adapter-only cells exist only in the 3D TF code")
            continue
        mode = SEARCH_MODES.get(m)
        if mode:
            if mode in modes_used:
                add("error", f"variants.{v.name}", f"TF stores searches per mode (search-iac-{mode}); variant "
                    f"{modes_used[mode]!r} already searches with this mode")
                continue
            modes_used[mode] = v.name
        tf_name = tfc.variant_dirs.get(v.name) or (mode if mode else v.name)
        if m in (CellMethod.RANDOM, CellMethod.RANDOM_MATCHED, CellMethod.RANDOM_BUDGET):
            add("info", f"variants.{v.name}", f"{m.value}: genotype drawn by iacstudio (same generator as the PyTorch "
                "backend), trained and evaluated by TF")
        else:
            add("mapped", f"variants.{v.name}", f"{m.value} -> {'search mode ' + mode if mode else 'TF training'} "
                f"(trained-with-cell/{tf_name})")
        if m == CellMethod.IAC_LTH:
            add("info", f"variants.{v.name}", "experimental method (preprint arXiv:2604.14849, not peer-reviewed)")
        variants.append(TFVariant(v.name, m, tf_name, mode, a))
    return TFPlan(name, dim, items, variants)


def tf_paths(cfg: StudyConfig, out: Path, seed: int) -> dict[str, Path]:
    tfc = cfg.backend.tensorflow
    base = out / "tensorflow"
    results = tfc.results_dir.replace("{seed}", str(seed)) if tfc.results_dir else str(base / f"seed_{seed}")
    return {
        "base": base,
        "repo": resolve_repo(tfc.repo),
        "tfrecords": Path(tfc.tfrecords_dir).expanduser() if tfc.tfrecords_dir else base / "tfrecords",
        "results": Path(results).expanduser(),
        "data": Path(tfc.data_dir or cfg.dataset.root).expanduser(),
    }
