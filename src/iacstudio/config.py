"""Study configuration (single source of truth for the CLI, the GUI and the YAML study files)."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from iacstudio.search_space.primitives import AVAILABLE_PRIMITIVES, DEFAULT_PRIMITIVES

SCHEMA_VERSION = 1


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# ============================================================================================ data
class SplitConfig(_Model):
    source: Literal["random", "nnunet_fold", "tf_reference", "file"] = Field(
        "random",
        description="random: patient-level random split; nnunet_fold: test = validation cases of the nnU-Net fold "
        "(avoids leakage when importing nnU-Net v2 models), validation carved from the fold's training cases; "
        "tf_reference: the split of the TF generators of the IAC papers (sorted patients, Python and NumPy shuffles "
        "with split.seed, greedy class-presence stratification of the test, then the validation patients), to "
        "reproduce the published experiments (checked on ACDC against a saved TF test list); file: the patient lists "
        "of split.file.",
    )
    file: str | None = Field(
        None, description="source = file: JSON {\"train\": [...], \"val\": [...], \"test\": [...]} with patient (group) "
        "ids; every patient of the dataset must be listed exactly once (e.g. the train/eval/test lists saved by the 3D TF "
        "generators of the IAC papers).")
    val_fraction: float = Field(0.2, ge=0.0, lt=1.0, description="Fraction of patients used for validation.")
    test_fraction: float = Field(0.2, ge=0.0, lt=1.0, description="Fraction of patients used for testing (random split).")
    seed: int = Field(1, description="Seed of the patient-level split (independent of training seeds).")
    fold: int = Field(0, description="nnU-Net fold (source = nnunet_fold).")
    search_train_fraction: float = Field(
        1.0, gt=0.0, le=1.0, description="Fraction of training patients used during the architecture search."
    )
    reference_fraction: float = Field(
        1.0, gt=0.0, le=1.0, description="Fraction of the training patients (patient-level, seeded) used to train the "
        "reference network (split train_ref); the remaining training patients (train_rest) are never seen by the "
        "reference, so that Stage III can be trained on data the backbone has not fitted (train.data: train_rest).")
    search_data: Literal["train_halves", "train_val"] = Field(
        "train_halves", description="Data of the architecture search. train_halves (IAC papers): the training patients "
        "are split into two halves; cell weights are trained on one, the architecture (alpha/beta, Shapley values) is "
        "optimised on the other, and the validation patients stay unseen until checkpoint selection. train_val: "
        "weights on the training patients, architecture on the validation patients (earlier IAC Studio default).")


class DatasetConfig(_Model):
    kind: Literal["nnunet_raw", "nnunet_preprocessed", "acdc", "brats2023", "kits23", "amos22", "synthetic"] = Field(
        "synthetic", description="Dataset reader: public benchmark layouts, nnU-Net raw/preprocessed folders or generated data."
    )
    root: str = Field("", description="Dataset root on the execution host.")
    dimensionality: Literal[2, 3] = Field(2, description="2: slice-wise model; 3: volumetric model.")
    patch_size: list[int] = Field(default_factory=lambda: [128, 128], description="Training patch (2D: [Y, X], 3D: [Z, Y, X]).")
    modalities: list[str] | None = Field(None, description="BraTS: modality suffixes, e.g. ['t2f', 't1c'].")
    normalization: Literal["auto", "zscore", "ct", "none"] = Field(
        "auto", description="auto: CT channels use dataset-level clipping + z-score (nnU-Net style), others per-case "
        "foreground z-score; none for nnU-Net preprocessed data."
    )
    crop_to_nonzero: bool = Field(True, description="Crop each case to the bounding box of non-zero voxels.")
    target_spacing: list[float] | Literal["median"] | None = Field(None, description="Optional resampling (z, y, x).")
    slice_axis: Literal["auto", 0, 1, 2] = Field("auto", description="Array axis used as Z (auto: largest voxel spacing).")
    case_filter: str | None = Field(None, description="Optional regular expression selecting case ids.")
    group_regex: str | None = Field(None, description="nnunet_raw / nnunet_preprocessed: regex extracting the patient id from a case id "
                               "(e.g. ^patient\\d+ for ACDC, whose two frames per patient are separate nnU-Net cases).")
    max_cases: int | None = Field(None, ge=2, description="Use only the first N patients (quick experiments).")
    background_slice_fraction: float = Field(0.2, ge=0.0, le=1.0, description="2D: fraction of background-only slices kept.")
    cache_slices: Literal["all", "used", "foreground_crops"] = Field(
        "all", description="2D: slices stored in the preprocessing cache. all: whole volumes (float32). used: only the "
        "slices the 2D pipeline uses, every slice with foreground and a fixed background_slice_fraction of the others "
        "(drawn once per case), float16, as the TFRecords of the TF code 63e4834 (saves disk: KiTS about 100 GB -> "
        "20 GB). foreground_crops: only slices with foreground, each cropped to patch_size around the centre of the "
        "bounding box of its labels (slices where the crop does not fit are dropped), float16, as the TF generators "
        "with crop=True between 485bd8e (2024-09) and 17a9cf3 (2025-08). With used / foreground_crops the evaluation "
        "covers the stored slices only and HD95 is not computed.")
    ct_statistics: dict[Literal["lower", "upper", "mean", "std"], float] | None = Field(
        None, description="Fixed intensity statistics (lower, upper, mean, std) of the ct normalisation, for all CT "
        "channels, e.g. from the plan of a published run. None: computed from the foreground of the training cases. "
        "Check the computed values (ct_statistics in the cache index) when a dataset mixes CT and MR.")
    foreground_probability: float = Field(0.66, ge=0.0, le=1.0, description="2D: probability of foreground-centred patches.")
    foreground_probability_3d: float = Field(
        0.33, ge=0.0, le=1.0, description="3D: probability of foreground-centred training patches. The TensorFlow 3D "
        "code uses 0.66, for AMOS 0.75.")
    class_balanced_foreground: bool = Field(
        False, description="3D: draw the class of a foreground-centred training patch first (uniformly among the classes "
        "of the case), then one of its voxels, as the TensorFlow 3D code for AMOS. Off: any foreground voxel.")
    train_crop: Literal["random", "fixed"] = Field(
        "random", description="2D training patches. random: a new patch for every sample (centred on a random foreground "
        "pixel with foreground_probability, otherwise anywhere in the slice), samples shuffled. fixed: as the 2D scripts "
        "of the IAC papers, the same patch around the foreground centroid in every epoch and the slices in file order.")
    cache_dir: str | None = Field(None, description="Preprocessing cache (default: <output>/cache).")
    plans_identifier: str = Field("nnUNetPlans", description="nnunet_preprocessed: plans identifier.")
    nnunet_configuration: str = Field("2d", description="nnunet_preprocessed: configuration folder suffix.")
    synthetic_cases: int = Field(12, ge=4, description="synthetic: number of generated cases.")
    synthetic_shape: list[int] = Field(default_factory=lambda: [16, 64, 64], description="synthetic: volume shape [Z, Y, X].")
    synthetic_classes: int = Field(3, ge=2, description="synthetic: number of classes including background.")

    @field_validator("patch_size")
    @classmethod
    def _positive(cls, v):
        if any(int(s) <= 0 for s in v):
            raise ValueError("patch sizes must be positive")
        return [int(s) for s in v]

    @model_validator(mode="after")
    def _check_dims(self):
        if self.cache_slices != "all" and self.dimensionality != 2:
            raise ValueError("dataset.cache_slices used / foreground_crops are for 2D datasets")
        if self.class_balanced_foreground and self.dimensionality != 3:
            raise ValueError("dataset.class_balanced_foreground is for 3D datasets")
        if self.ct_statistics is not None:
            if set(self.ct_statistics) != {"lower", "upper", "mean", "std"}:
                raise ValueError("dataset.ct_statistics needs lower, upper, mean and std")
            if self.ct_statistics["std"] <= 0 or self.ct_statistics["lower"] >= self.ct_statistics["upper"]:
                raise ValueError("dataset.ct_statistics needs std > 0 and lower < upper")
        if len(self.patch_size) != self.dimensionality:
            raise ValueError(f"patch_size must have {self.dimensionality} elements for a {self.dimensionality}D study")
        return self


# ============================================================================================ backbone
class BackboneConfig(_Model):
    kind: Literal["nnunet_port", "nnunetv2", "smp_unet"] = Field(
        "nnunet_port", description="nnunet_port: PyTorch port of the reference nnU-Net (2D/3D); nnunetv2: import a trained "
        "nnU-Net v2 model; smp_unet: 2D U-Net with a pretrained encoder (segmentation_models_pytorch)."
    )
    preset: Literal["auto", "tf2d", "tf3d", "custom"] = Field(
        "auto", description="nnunet_port: tf2d / tf3d reproduce the reference networks; custom uses the fields below."
    )
    features: list[int] | None = Field(None, description="custom preset: feature maps per encoder stage.")
    strides: list[int] | None = Field(None, description="custom preset: stride of every encoder stage (first is 1).")
    num_ds_heads: int = Field(4, ge=1, description="custom preset: number of deep-supervision outputs.")
    weights: str | None = Field(None, description="Reference (trained) U-Net checkpoint (.pt) for nnunet_port / smp_unet.")
    train_reference_if_missing: bool = Field(True, description="Train the reference U-Net when no weights are given.")
    reference_init: str | None = Field(
        None, description="Start the reference training from this checkpoint (.pt) instead of a random initialisation, "
        "e.g. to continue training an existing reference with data augmentation or for more epochs (nnunet_port / "
        "smp_unet; used only when the reference is trained, i.e. backbone.weights is not set).")
    # nnU-Net v2 import
    nnunet_model_dir: str | None = Field(None, description="nnU-Net results folder <trainer>__<plans>__<configuration>.")
    nnunet_configuration: str | None = Field(None, description="nnU-Net configuration (default: from the folder name).")
    nnunet_fold: int = Field(0, description="nnU-Net fold whose checkpoint is imported.")
    nnunet_checkpoint: str = Field("checkpoint_final.pth", description="Checkpoint file inside fold_<k>.")
    # segmentation_models_pytorch
    encoder_name: str = Field("resnet34", description="smp_unet: encoder (e.g. vgg16, resnet34, efficientnet-b0).")
    encoder_weights: str | None = Field("imagenet", description="smp_unet: public encoder weights (None = random init).")
    decoder_channels: list[int] = Field(default_factory=lambda: [256, 128, 64, 32, 16], description="smp_unet: decoder widths.")


# ============================================================================================ cells
class CellMethod(str, Enum):
    NONE = "none"  # original concatenation
    ADAPTER = "adapter"  # pointwise adapters only (ablation)
    IAC = "iac"  # full differentiable search (fixed budget)
    IAC_LTH = "iac_lth"  # JS-stability pruning, early termination (experimental, preprint)
    IAC_SHAPLEY = "iac_shapley"  # Shapley-guided pruning of operations and edges (Scientific Reports 2026)
    RANDOM = "random"  # uniform random genotype
    RANDOM_MATCHED = "random_matched"  # shuffled operation multiset of a source genotype
    RANDOM_BUDGET = "random_budget"  # uniform random, parameter/FLOP-matched to a source genotype
    FIXED = "fixed"  # user-provided genotype
    ATTENTION_GATE = "attention_gate"  # baseline: additive attention gate (Attention U-Net)
    RESIDUAL_ATTENTION = "residual_attention"  # baseline: residual channel attention on the skip path
    NESTED = "nested"  # baseline: UNet++-style nested node with the next deeper encoder features
    RESPATH = "respath"  # baseline: residual path of MultiResUNet on the skip features
    DROP = "drop"  # ablation: the skip features are replaced by zeros (no parameters; UCTransNet-style analysis)

    @property
    def is_search(self) -> bool:
        return self in (CellMethod.IAC, CellMethod.IAC_LTH, CellMethod.IAC_SHAPLEY)

    @property
    def is_skip_module(self) -> bool:
        """Hand-designed skip-connection modules (no genotype)."""
        return self in (CellMethod.ATTENTION_GATE, CellMethod.RESIDUAL_ATTENTION, CellMethod.NESTED, CellMethod.RESPATH,
                        CellMethod.DROP)

    @property
    def needs_source(self) -> bool:
        return self in (CellMethod.RANDOM_MATCHED, CellMethod.RANDOM_BUDGET)


class CellConfig(_Model):
    num_nodes: int = Field(4, ge=1, le=8, description="Intermediate nodes of the cell DAG.")
    num_concat: int = Field(4, ge=1, description="Number of last node states concatenated at the cell output.")
    edges_per_node: int = Field(2, ge=1, description="Inputs kept per node after discretisation.")
    primitives: list[str] = Field(default_factory=lambda: list(DEFAULT_PRIMITIVES), description="Candidate operations on every edge.")
    op_style: Literal["auto", "tf2d", "tf3d", "darts"] = Field(
        "auto", description="Layer order inside the cell. auto: tf2d for 2D, tf3d for 3D studies (reference code). tf2d: "
        "separable conv -> ReLU, pooling without BN, adapters conv -> ReLU -> BN; tf3d: conv -> BN -> ReLU, pooling + BN; "
        "darts: ReLU -> separable conv -> BN, pooling + BN, adapters ReLU -> conv -> BN (DARTS practice).")
    input_adapter: Literal["style", "linear"] = Field(
        "style", description="Input 1x1 adapters of the cell (decoder and skip). style: as the reference (conv, ReLU, BN in "
        "2D); linear: a single 1x1 convolution with bias. train.cell_init: identity needs linear input and output adapters.")
    output_adapter: Literal["style", "linear"] = Field(
        "style", description="Output 1x1 adapter of the cell. style: as the input adapters (ends in BN or ReLU); linear: "
        "a single 1x1 convolution with bias, so the cell output is not normalised before the decoder that reads it.")
    alpha_normalization: Literal["global", "per_edge"] = Field(
        "global", description="global reproduces the reference implementation; per_edge is standard DARTS."
    )
    beta_normalization: Literal["softmax", "capped_tan"] = Field(
        "softmax", description="Edge weights of each node. softmax: masked softmax (PC-DARTS); capped_tan: tan-sharpened "
        "logits and softmax capped at 0.5 per node, the edge normalisation of the published IAC experiments (IEEE Access; "
        "StrengthEdgeWeightLayer + CustomSoftmaxLayer of the reference code), used by the 2D paper presets."
    )
    width_ratio: float | Literal["auto"] = Field(
        "auto",
        description="Inner cell feature maps = ratio x skip channels. auto: 1/8 in 2D (reference 2D setting), "
        "1.0 in 3D (reference 'skip' width mode).",
    )
    weight_init: Literal["glorot_uniform", "he_normal", "pytorch"] = Field(
        "glorot_uniform", description="Initialisation of the cell weights (search supernet and trained cells). "
        "glorot_uniform: Keras default used by the TF reference code (biases zero, Keras fan convention); he_normal: "
        "Kaiming (truncated normal on fan-in); pytorch: PyTorch layer defaults (earlier behaviour of IAC Studio).")
    fusion: Literal["replace", "residual"] = Field(
        "replace", description="How a cell enters the skip connection. replace (IAC papers): the cell output replaces "
        "the concatenation of decoder and skip features. residual: concat + g * cell with a per-channel gate g "
        "initialised to 0, so the network starts as the reference U-Net (PyTorch only).")
    partial_channels: int = Field(1, ge=1, description="PC-DARTS partial channel factor K during search (1 = off; the "
                                  "2D experiments of the IAC papers used K = 4, the 3D experiments K = 1).")

    @field_validator("primitives")
    @classmethod
    def _known(cls, v):
        unknown = [p for p in v if p not in AVAILABLE_PRIMITIVES]
        if unknown:
            raise ValueError(f"unknown primitives {unknown}; available {list(AVAILABLE_PRIMITIVES)}")
        if not v:
            raise ValueError("at least one primitive is required")
        return v

    @model_validator(mode="after")
    def _concat(self):
        if self.num_concat > self.num_nodes:
            raise ValueError("num_concat cannot exceed num_nodes")
        return self


class SkipAssignment(_Model):
    method: CellMethod = Field(CellMethod.NONE, description="What is implanted into this skip connection.")
    group: str | None = Field(None, description="Search group; skips of one group share alpha/beta (default: method).")
    width_ratio: float | None = Field(None, gt=0, description="Overrides the cell width ratio for this skip.")
    inner_channels: int | None = Field(None, ge=1, description="Absolute number of inner feature maps (overrides ratio).")
    genotype: str | None = Field(
        None,
        description="fixed: genotype string, file:<path> or variant:<name>[:<group>][@epoch=N | @epoch=stop:<variant>] "
        "(e.g. budget-matched truncated IAC: variant:iac:iac@epoch=stop:iac-lth).",
    )
    source: str | None = Field(
        None,
        description="random_matched / random_budget: 'group:<name>' (search group of this variant), "
        "'variant:<name>[:<group>][@epoch=N]', 'file:<path>' or a genotype string.",
    )
    seed: int | None = Field(None, description="Seed of random genotypes (default derived from the study seed).")
    budget_tolerance: float = Field(0.05, gt=0, lt=1)


class SkipOverride(SkipAssignment):
    index: int = Field(..., ge=0, description="Skip index in decoder order (0 = deepest).")


class VariantConfig(_Model):
    name: str = Field(..., description="Unique variant name (also the output sub-directory).")
    description: str = ""
    default: SkipAssignment = Field(default_factory=SkipAssignment, description="Assignment of skips without an override.")
    skips: list[SkipOverride] = Field(default_factory=list, description="Per-skip overrides.")
    enabled: bool = True

    def assignment(self, index: int) -> SkipAssignment:
        for s in self.skips:
            if s.index == index:
                return SkipAssignment(**s.model_dump(exclude={"index"}))
        return self.default

    def group_of(self, index: int) -> str | None:
        a = self.assignment(index)
        if not a.method.is_search:
            return None
        return a.group or a.method.value


# ============================================================================================ optimisation
class OptimizerConfig(_Model):
    name: Literal["sgd", "adam", "adamw"] = "adam"
    lr: float = Field(1e-3, gt=0)
    momentum: float = 0.0
    nesterov: bool = False
    weight_decay: float = 0.0
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-7


class ScheduleConfig(_Model):
    name: Literal["constant", "warmup_cosine", "poly", "plateau"] = "warmup_cosine"
    warmup_fraction: float = Field(0.1, ge=0, lt=1)
    min_lr: float = 1e-6
    poly_exponent: float = 0.9
    plateau_factor: float = 0.5
    plateau_patience: int = 20


class LossConfig(_Model):
    dice_weight: float = Field(0.5, ge=0, le=1, description="loss = w * (1 - softDice) + (1 - w) * CE")
    deep_supervision: bool = True
    ignore_lowest_resolution: bool = Field(False, description="nnU-Net v2 convention: weight 0 for the lowest output.")


class SearchConfig(_Model):
    batch_size: int = Field(16, ge=1)
    patch_size: list[int] | None = Field(None, description="Search patch (default: dataset.patch_size); smaller patches reduce memory.")
    iterations_per_epoch: int | None = Field(None, ge=1, description="None = one pass over the search training data.")
    warmup_epochs: int = Field(15, ge=0, description="Epochs training only cell weights before architecture updates.")
    iac_epochs: int = Field(200, ge=1, description="Search budget of the full IAC search.")
    lth_max_epochs: int = Field(200, ge=1, description="Safety cap for IAC-LTH (normally stops much earlier).")
    lth_eps0: float = Field(1e-6, gt=0, description="Initial per-edge JS stability threshold.")
    lth_kappa: float = Field(2.0, gt=1, description="Threshold relaxation factor for unstable edges.")
    lth_z_threshold: float = Field(2.0, gt=0, description="Lower-outlier z-score for operation pruning.")
    genotype_op_threshold: float | None = Field(0.3, description="IAC discretisation: extra ops above this weight.")
    shapley_max_epochs: int = Field(90, ge=1, description="Shapley-guided search: maximum number of epochs.")
    shapley_mc_samples: int = Field(10, ge=1, description="Monte Carlo samples (validation batches) per operation and epoch.")
    shapley_batch_size: int = Field(16, ge=1, description="Batch size of the Shapley evaluation batches.")
    shapley_ema_start_epoch: int = Field(50, ge=1, description="Shapley values are recomputed from scratch before this "
                                         "epoch; afterwards Θ ← Θ_new + decay · Θ_previous (reference code).")
    shapley_decay: float = Field(0.3, ge=0, le=1, description="Weight of the previous Shapley values after the start epoch.")
    shapley_z_threshold: float = Field(2.0, gt=0, description="Lower-outlier z-score for Shapley pruning of operations/edges.")
    shapley_cache_encoder: bool = Field(True, description="Monte Carlo speed-up: compute the frozen encoder once per "
                                        "Shapley batch and reuse its features for every coalition (same values; added "
                                        "by IAC Studio, not part of the reference implementation).")
    weights_optimizer: OptimizerConfig = Field(default_factory=lambda: OptimizerConfig(name="sgd", lr=0.01))
    arch_optimizer: OptimizerConfig = Field(default_factory=lambda: OptimizerConfig(name="adam", lr=1e-3))
    augmentation: Literal["none", "light", "full"] = "none"
    val_every: int = Field(1, ge=1)
    val_max_batches: int | None = Field(None, ge=1)


class TrainConfig(_Model):
    epochs: int = Field(100, ge=1)
    batch_size: int = Field(16, ge=1)
    patch_size: list[int] | None = Field(None, description="Training patch (default: dataset.patch_size).")
    iterations_per_epoch: int | None = Field(None, ge=1)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    augmentation: Literal["none", "light", "full"] = "light"
    cell_init: Literal["search_init", "search_final", "random", "identity"] = Field(
        "search_init", description="search_init rewinds the selected cell to its search initialisation (LTH). identity: "
        "function-preserving start, the cell outputs exactly cat(decoder, skip) so that Stage III starts from the "
        "reference prediction (2D reference ops, linear input and output adapters; per-channel input shifts are "
        "estimated on training batches; some genotypes need a wider cell)."
    )
    data: Literal["train", "train_ref", "train_rest"] = Field(
        "train", description="Training patients of Stage III: all training patients, those of the reference "
        "(split.reference_fraction) or the rest, which the reference has not seen.")
    anchor_l2: float = Field(
        0.0, ge=0.0, description="L2-SP regularisation: adds anchor_l2 * sum((w - w0)^2) over the trainable parameters, "
        "w0 = their values at the start of the stage (e.g. a function-preserving cell init), instead of pulling the "
        "weights towards zero as weight decay does. 0 = off.")
    cell_match_epochs: int = Field(
        0, ge=0, description="Before Stage III, train the cells for N epochs to reproduce the concatenation "
        "cat(decoder, skip) that they replace (relative MSE at every cell), so that the frozen decoder starts from "
        "(approximately) its original input; the task training then continues from there. 0 = off.")
    freeze_backbone: bool = True
    freeze_norm_stats: bool = True
    early_stopping_patience: int | None = Field(None, ge=1)
    grad_clip_norm: float | None = Field(None, gt=0, description="Optional gradient-norm clipping (off in the reference).")
    select: Literal["val_loss", "val_dice", "last"] = "val_loss"
    save_every: int | None = Field(
        None, ge=1, description="Also keep the trainable weights (cells; the whole network when nothing is frozen) every "
        "N epochs in train/epochs/, for checkpoint selection after training.")
    val_every: int = Field(1, ge=1)
    val_max_batches: int | None = Field(None, ge=1)


class ReferenceTrainConfig(TrainConfig):
    epochs: int = 200
    freeze_backbone: bool = False
    freeze_norm_stats: bool = False


class EvalConfig(_Model):
    enabled: bool = True
    split: Literal["test", "val"] = Field("test", description="Split evaluated at patient level.")
    sliding_window_overlap: float = Field(0.5, ge=0, lt=1)
    gaussian_weighting: bool = True
    batch_size: int = Field(8, ge=1)
    hd95: bool = Field(True, description="Compute the 95th-percentile Hausdorff distance (mm, uses voxel spacing).")
    hd95_empty: Literal["penalty", "nan"] = Field(
        "penalty", description="HD95 of a class present in only one of prediction and ground truth. penalty: the "
        "diagonal of the volume in mm (worst case, as in BraTS and Metrics Reloaded); nan: excluded from the means "
        "(optimistic). The number of such cases is reported either way.")
    classes: Literal["present_or_predicted", "gt_present"] = Field(
        "present_or_predicted", description="Classes scored per case (Dice and HD95). present_or_predicted: every "
        "class present in the ground truth or in the prediction (nnU-Net convention; a class predicted but absent from "
        "the ground truth scores Dice 0); gt_present: only the classes present in the ground truth of the case, as the "
        "evaluation of the TensorFlow IAC code (use it to compare with published IAC results).")
    inference_2d: Literal["sliding_window", "full_slice"] = Field(
        "sliding_window", description="2D inference. sliding_window: each slice is covered with windows of the "
        "training patch (overlap, Gaussian weighting), as nnU-Net predicts; full_slice: the whole padded slice at once.")


class RuntimeConfig(_Model):
    device: str = Field("auto", description="auto | cuda | cuda:N | cpu")
    require_gpu: bool = Field(False, description="With device auto: stop the study instead of running it on the CPU "
                              "when no CUDA GPU is available (for example after an NVIDIA driver update without a "
                              "reboot). Without it the study runs on the CPU and a warning is logged.")
    amp: bool = Field(False, description="Mixed precision. PyTorch: autocast + GradScaler in every stage (reference "
                      "and cell training, search including the Shapley Monte Carlo passes, evaluation). TF backend: Keras policy mixed_float16 in every stage, as set by the 2D "
                      "scripts of the IAC papers (the 3D scripts use float32).")
    num_workers: int = Field(4, ge=0, description="DataLoader worker processes.")
    seeds: list[int] = Field(default_factory=lambda: [1], description="Independent search/training seeds (reference trained once).")
    gpu_memory_limit_mb: int | None = Field(
        None, ge=256, description="Upper limit of GPU memory for this study (shared GPUs). PyTorch: per-process memory "
        "fraction (allocations above it fail with out-of-memory); TF backend: a logical GPU with this memory limit. "
        "Choose batch sizes that fit.")
    deterministic: bool = False
    cuda_memory_overhead_mb: int = Field(600, ge=0, description="CUDA context/allocator overhead used in estimates.")


class TensorFlowBackendConfig(_Model):
    repo: str = Field("", description="Optional external checkout of the TensorFlow reference implementation "
                      "(u-net-darts-tensorflow) on the execution host. Empty: the copy bundled with iacstudio "
                      "(commit 63e4834 with the corrections in tf_reference/UPSTREAM.md).")
    python: str = Field("python", description="Python interpreter of the TensorFlow environment on the execution host "
                        "(e.g. ~/miniconda3/envs/iac-tf/bin/python).")
    data_dir: str | None = Field(None, description="Folder with the raw cases in the layout read by the TF generators "
                                 "(<DATA_PATH>/<dataset>/train). Default: dataset.root.")
    tfrecords_dir: str | None = Field(None, description="TFRecords root (default: <output>/tensorflow/tfrecords). Existing "
                                      "TFRecords are reused.")
    results_dir: str | None = Field(None, description="TF results root; '{seed}' is replaced by the seed (default: "
                                    "<output>/tensorflow/seed_{seed}). Point it to existing TF results to import them.")
    use_app_split: bool = Field(True, description="Build the TFRecords with the patient-level split of this study "
                                "(same patients as the PyTorch backend); false keeps the split of the TF generators.")
    reuse_existing: bool = Field(True, description="Skip TF stages whose outputs already exist (import mode).")
    evaluation: Literal["volumes", "paper_crops"] = Field(
        "volumes", description="Evaluation of the TF models. volumes: whole test volumes, sliding window of the "
        "training patch (2D: every slice, predicted by the IAC Studio driver; 3D: the sliding window of the TF "
        "evaluation script), metrics computed by IAC Studio with the same code as for PyTorch. paper_crops: the "
        "metrics of the evaluation scripts of the IAC papers (2D: stored test slices only, a 128x128 crop centred on "
        "the ground-truth foreground, HD95 in voxels; 2D and 3D: classes absent in the ground truth ignored, HD95 "
        "dropped when a class is missed); not comparable with the PyTorch numbers.")
    variant_dirs: dict[str, str] = Field(default_factory=dict, description="Variant name -> TF result directory name "
                                         "(trained-with-cell/<name>, evaluation/<name>); default: lth / base for searched "
                                         "variants, the variant name otherwise.")
    env: dict[str, str] = Field(default_factory=dict, description="Extra environment variables for the TF processes "
                                "(e.g. CUDA_VISIBLE_DEVICES).")


class BackendConfig(_Model):
    engine: Literal["pytorch", "tensorflow"] = Field(
        "pytorch", description="pytorch: this package; tensorflow: run (or import) the original TensorFlow implementation "
        "of the IAC / IAC-LTH papers through a bridge. The bridge maps the study onto the TF scripts and reports every "
        "setting it cannot honour (see 'iacstudio tf-check')."
    )
    tensorflow: TensorFlowBackendConfig = Field(default_factory=TensorFlowBackendConfig)


class StudyConfig(_Model):
    schema_version: int = SCHEMA_VERSION
    name: str = "study"
    output_dir: str = Field("runs/study", description="Output directory on the execution host.")
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    backbone: BackboneConfig = Field(default_factory=BackboneConfig)
    cell: CellConfig = Field(default_factory=CellConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    reference: ReferenceTrainConfig = Field(default_factory=ReferenceTrainConfig)
    loss: LossConfig = Field(default_factory=LossConfig)
    evaluation: EvalConfig = Field(default_factory=EvalConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    backend: BackendConfig = Field(default_factory=BackendConfig)
    variants: list[VariantConfig] = Field(default_factory=list)

    def stage_patch(self, stage: str) -> list[int]:
        override = {"search": self.search.patch_size, "train": self.train.patch_size,
                    "reference": self.reference.patch_size}.get(stage)
        return list(override or self.dataset.patch_size)

    @model_validator(mode="after")
    def _variants(self):
        for name, patch in (("search", self.search.patch_size), ("train", self.train.patch_size),
                            ("reference", self.reference.patch_size)):
            if patch is not None and len(patch) != self.dataset.dimensionality:
                raise ValueError(f"{name}.patch_size must have {self.dataset.dimensionality} elements")
        names = [v.name for v in self.variants]
        if len(names) != len(set(names)):
            raise ValueError("variant names must be unique")
        if self.backbone.kind == "smp_unet" and self.dataset.dimensionality != 2:
            raise ValueError("smp_unet backbones are 2D only")
        return self

    # ------------------------------------------------------------------ io
    @classmethod
    def load(cls, path: str | Path) -> StudyConfig:
        data = yaml.safe_load(Path(path).read_text()) or {}
        return cls.model_validate(data)

    def dump_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False, allow_unicode=True)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(self.dump_yaml())

    def variant(self, name: str) -> VariantConfig:
        for v in self.variants:
            if v.name == name:
                return v
        raise KeyError(name)
