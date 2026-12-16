# Changelog

## 0.1.3 (2026-12-16)

* Example outside medical imaging (`examples/oxford_pets`): converter of the Oxford-IIIT Pet photographs to the
  nnU-Net raw layout and a study with a pretrained-encoder U-Net.
* Repository: license file as `LICENSE.txt`, code of conduct, issue templates, CI badge, Zenodo DOI in
  `CITATION.cff` and the README.
* CI: torchvision installed from the PyTorch CPU index together with torch.

## 0.1.2 (2026-12-14)

* Packaging for PyPI (`pip install "iacstudio[all]"`): SPDX license expression, project URLs, release workflow
  that builds the package and uploads it to PyPI on a GitHub release (TestPyPI when run by hand).
* `CITATION.cff`: software type, abstract, repository and release date (used for the Zenodo record of a release).
* README: installation from PyPI.

## 0.1.1 (2026-12-10)

* `dataset.ct_statistics`: fixed CT normalisation values (lower, upper, mean, std) instead of the statistics computed
  on the training foreground, e.g. the values of a published plan, or when a few cases with unusual intensity scaling
  (the AMOS MR cases) distort the computed statistics.
* `dataset.foreground_probability_3d` (default 0.33, as before) and `dataset.class_balanced_foreground`: probability
  of a foreground-centred 3D training patch and, optionally, a class drawn uniformly among the classes present in the
  case before its voxel is drawn (as the 3D TF reader for AMOS). Neither changes the cache key.
* `evaluation.classes: gt_present`: the Dice and HD95 of a case are averaged over the classes present in its ground
  truth only, as in the evaluation of the TensorFlow IAC code; needed to compare with published results on datasets
  where not every case contains every class (AMOS, KiTS). The default (`present_or_predicted`) is unchanged.
* `runtime.require_gpu`: with `runtime.device: auto` a study that finds no CUDA GPU (for example after an NVIDIA
  driver update without a reboot) logs a warning and reports it on stderr; with `require_gpu: true` it stops instead
  of running on the CPU.
* `dataset.group_regex` also applies to `nnunet_preprocessed` datasets, so the cases of one patient (for example the
  two ACDC frames) stay in the same part of the patient-level split and of the search halves.

## 0.1.0 (2026-11-28)

* PyTorch implementation of Implantable Adaptive Cells (search cell, discrete cell, adapters) for 2D and 3D.
* Search strategies: IAC (fixed budget) and IAC-LTH (JS-stability pruning); mixed in one supernet via groups.
* Random-cell controls: uniform, operation-matched, parameter/FLOP-budget-matched; budget-matched truncated IAC.
* Backbones: port of the reference 2D/3D nnU-Net, nnU-Net v2 import, segmentation_models_pytorch U-Nets.
* Datasets: ACDC, BraTS 2023, KiTS23, AMOS22, nnU-Net raw/preprocessed, synthetic; patient-level splits.
* Patient-level evaluation (Dice, HD95, bootstrap CIs, paired differences against the reference).
* Analytic (meta-device) and measured (CUDA) cost estimation per stage.
* Local and SSH execution with live event streaming; resumable studies.
* PySide6 desktop application; CLI; presets; test suite.
* TensorFlow backend: runs (or imports) the original TensorFlow implementation of the IAC papers from the same study
  file with the same patient split and variants, with a compatibility report (`iacstudio tf-check`, GUI page *Backend*).
* `iacstudio compare` and *Results ▸ Compare with …*: paired patient-level comparison of two study folders.
* Settings of the published experiments: PC-DARTS partial channels (`cell.partial_channels`, K = 4 in the 2D
  presets) and the capped tan edge normalisation of the IEEE Access paper (`cell.beta_normalization: capped_tan`),
  checked against the TensorFlow layers.
* Shapley-guided pruning search (`iac_shapley`, Scientific Reports 2026) in PyTorch and in the TensorFlow backend;
  pruning decisions checked against the reference code.
* `scripts/setup_host.sh`, `iacstudio setup-host` and *Set up host …* in the GUI: environments with pinned versions
  (`environments/`), optional TensorFlow backend, site configuration (`site.yaml`) with host-specific paths.
* `tf-check --probe` builds the 2D search supernet in the TF environment (reference code as is and with the bridge
  patch for K > 1).
* 2D paper presets use the capped edge normalisation of the published IAC experiments.
* Package renamed to `iacstudio` (application: IAC Studio).
* IAC-LTH marked experimental (preprint arXiv:2604.14849): hidden in the GUI unless *Settings ▸ Show experimental
  methods* is enabled, `enabled: false` in the presets, warning when a study uses it.
* Paper presets use the optimiser settings of the TF code (reference: Adam 1e-4, constant, clipping 1.0; 3D cell
  training: Adam 1e-4, ReduceLROnPlateau, early stopping 60).
* Search time of IAC+Shapley now includes the Monte Carlo Shapley evaluation (previously only the training steps).
* With `train.freeze_backbone: false` a variant without cells (`method: none`) runs the same train stage, giving a
  "fine-tune only" control for the extra training that a cell variant receives.
* TensorFlow backend: the reference code is bundled (`src/iacstudio/tf_reference`, 66 modules of commit `63e4834`;
  checksums and full diff in `upstream.sha256` / `upstream.diff`), so nothing is cloned. Documented, marked
  corrections replace the bridge's former run-time patches: explicit freezing of the 2D U-Net with `freeze_u_net`
  (as in 3D), scalar `MixedOp` weights for Keras 3,
  and `BETA_NORMALIZATION` (capped-tan) as a setting. `doctor --tf` / `tf-check --probe` fail unless only the cell
  weights are trainable. An external checkout (`backend.tensorflow.repo`) still works and runs as is, with a warning.
* The freeze probe also covers 3D (search supernet, discrete cell, adapter-only). The compatibility report warns that TF trains IAC / IAC+Shapley cells from a random
  initialisation (the search saves its initial cell weights only in IAC-LTH mode) when `train.cell_init` is not
  `random`.
* TensorFlow search: the Shapley Monte Carlo `tf.function`s are built once per search instead of in every epoch,
  each Monte Carlo sample runs as one compiled graph, and the validation pass after each search epoch uses a compiled
  forward pass (upstream these ran eagerly or were re-traced, leaving the GPU mostly idle). Under the global seed, the
  re-created random ops used to repeat the same coalitions in every epoch; now each epoch draws new ones.
* `search.shapley_cache_encoder` (default on): the Shapley Monte Carlo passes evaluate the frozen encoder once per
  batch and reuse its features for every coalition, in PyTorch (`SkipUNet.encode` / `decode`, nnU-Net port) and in
  the TensorFlow 2D backend. The Shapley values are unchanged (tests compare both paths). This optimisation is not
  part of the published implementation. PyTorch also reads the Monte Carlo losses once per sample instead of
  synchronising after every pass, and the TF backend now passes `search.shapley_mc_samples` (was fixed at 10).
* TensorFlow 2D cell training honours `train.early_stopping_patience` (val loss; the best val-loss checkpoint is
  evaluated). Previously it was ignored with a warning.
* `cell.weight_init` (default `glorot_uniform`): PyTorch cells are initialised like the Keras layers of the TF
  reference code (Glorot-uniform kernels, zero biases, Keras fans for depthwise convolutions) instead of the PyTorch
  defaults (regular 3x3 kernels started about 1.7x smaller, depthwise kernels sqrt((C+1)/6) times larger, C =
  channels). `he_normal` and `pytorch` are available (TF: glorot_uniform only).
* PyTorch `runtime.amp` also covers the search (weight and architecture steps with GradScaler, Shapley Monte Carlo
  passes), matching the TF backend, where the Keras policy applies to every stage.
* TensorFlow backend: `runtime.amp` sets the Keras policy `mixed_float16` in every stage, as the 2D scripts of the
  IAC papers did (the published repository has no such line; the 3D scripts use float32). The Dice and
  cross-entropy losses of the reference code cast the predictions to float32 for this. Previously `runtime.amp` was
  ignored with a warning.
* Compatibility report and docs: in 2D the TF reference evaluation computes HD95 without the voxel spacing (voxels of
  the TF slices), PyTorch in mm, so the 2D HD95 of the two backends is not comparable.
* `dataset.train_crop` (default `random`, an improvement over the published 2D pipeline): every 2D training sample
  gets a new 128x128 crop (centred on a random foreground pixel with `foreground_probability`, otherwise anywhere in
  the slice) and the samples are shuffled, in PyTorch and in the TensorFlow backend. `fixed` reproduces the 2D
  scripts of the IAC papers (`DatasetReader(augment=False)`: the same crop around the foreground centroid in every
  epoch, slices in file order). In a check on ACDC 2D (one seed, 20 test patients, the same four genotypes),
  `random` raised the TF Dice of the cell variants by 0.04-0.07; PyTorch trained with `fixed` fell to 0.40-0.58,
  because its evaluation covers whole slices that the fixed crops never show.
* The Dice + cross-entropy deep-supervision loss and the bilinear upsampling of the auxiliary outputs were checked
  against the TF reference on the same tensors (equal to 1e-7).
* Evaluation protocol (both backends, 2D and 3D): metrics are computed per case on the whole volume (every slice,
  full field of view) and aggregated per patient, the unit of analysis (`summary.json`: `unit: patient`, plus
  case-level Dice, per-class Dice/HD95 and, for ACDC, end-diastole and end-systole separately). A class predicted
  but absent in the ground truth scores Dice 0; absent in both is excluded (nnU-Net convention). HD95 of a class
  present in only one of prediction and ground truth is set to the diagonal of the volume in mm
  (`evaluation.hd95_empty: penalty`, Metrics Reloaded / BraTS practice) instead of being dropped silently; the number
  of such cases is reported. Paired comparisons give the bootstrap 95 % CI (10 000 resamples) and the Wilcoxon
  signed-rank p-value.
* 2D inference uses a sliding window of the training patch with 50 % overlap and Gaussian weighting
  (`evaluation.inference_2d: sliding_window`, as nnU-Net predicts) instead of whole padded slices; the instance
  normalisation of the backbone then sees inputs of the size it was trained on. `full_slice` keeps the old behaviour.
* TensorFlow 2D evaluation (`backend.tensorflow.evaluation: volumes`, default): the TF models predict every slice of
  the test volumes with the same sliding window, and IAC Studio computes the metrics with the PyTorch code, so both
  backends are measured identically. The evaluation scripts of the IAC papers remain available as `paper_crops`
  (stored test slices only, a 128x128 crop centred on the ground-truth foreground, classes absent in the ground
  truth ignored, HD95 in voxels); they overestimate the Dice of models trained on fixed crops.
* `cell.fusion: residual` (PyTorch, optional): `concat(dec, skip) + g * cell(dec, skip)` with a per-channel gate `g`
  initialised to 0 (ReZero / LayerScale), so a network with cells starts exactly as the reference U-Net. `replace`
  (default) is the fusion of the IAC papers.
* `runtime.gpu_memory_limit_mb`: upper limit of the GPU memory of a study (PyTorch per-process memory fraction, TF
  logical device), for shared GPUs.
* Fixes: `iacstudio run --stages eval` now loads the trained cells (previously the untrained cells were evaluated
  when the train stage was not selected); the preprocessing index stores the array paths relative to the cache, so
  a study folder can be moved or resumed from another working directory.
* Fix (TensorFlow backend, `runtime.amp`): the 2D reference and final training compile without XLA under
  `mixed_float16`. With XLA (Keras default on GPU) the weight gradient of the first convolution overflowed in
  float16 on almost every step; the loss-scale optimiser skipped those steps, so the reference trained on random
  crops stalled (val_loss ~1.0, Dice 0.07). float32 runs keep XLA.
* `split.search_data` (default `train_halves`, as the IAC papers): the search trains the cell weights on one half of
  the training patients and optimises the architecture (alpha/beta, Shapley values) on the other half, so the
  validation patients are used only for checkpoint selection. Previously PyTorch optimised the architecture on the
  validation patients (`train_val`, still available).
* TensorFlow backend: `cell.width_ratio` now applies to the 2D cells as well (bundled copy only): the input adapters and operations of a cell use `width_ratio / (1/8)` times the reference width (`num_filters // 4`, 1/8 of the skip channels of the 2D nnU-Net) through the new constant `CELL_WIDTH_MULTIPLIER_2D`; the cell output width is unchanged and the default reproduces the reference code. Previously the setting was ignored in 2D with a warning.
* TensorFlow backend (bundled copy, 2D nnU-Net): variants that set `method: none` on the k highest-resolution skip levels (and the same k in every variant with cells) run with `NO_CELL_TOP_LEVELS_2D = k`: no cell on those levels, plain concatenation there, as in the schematic of the IEEE Access paper. Previously any per-skip assignment was an error.
* Preset `acdc_2d_nnunet_reproduction.yaml` and `docs/reproduction.md`: reproduction of the published 2D results (IEEE Access Table 4, Scientific Reports Table 1; ACDC, no augmentation) with a frozen U-Net, in both backends: TF split, fixed crops, search on training halves, cell width 1 and batches 32/64 (the committed TF code uses width 1/8 and 128/256, with which the frozen cells stay below the reference).
* `dataset.cache_slices` (2D): `used` stores only the slices the 2D pipeline uses (foreground + a fixed `background_slice_fraction` of the others) in float16, as the TFRecords of the TF code `63e4834` (KiTS: about 36 GB instead of 100 GB); `foreground_crops` stores only foreground slices, each cropped to the patch around the centre of its labels, as the TF generators with `crop=True` between `485bd8e` (2024-09) and `17a9cf3` (2025-08), the period of the published 2D experiments. With either, the evaluation covers the stored slices and HD95 is not computed.
* Skip-module baselines per skip connection (PyTorch, all backbones, 2D and 3D): `attention_gate` (Attention U-Net), `residual_attention` (channel attention on the skip path) and `nested` (UNet++-style node using the next deeper encoder features). They keep the concatenation width of the U-Net, so the backbone can stay frozen; skip points expose `deeper_channels` and fusion modules can request the deeper encoder tensor (`needs_deeper`).
* `split.source: tf_reference`: the patient split of the TF generators of the IAC papers (sorted patients, Python
  and NumPy shuffles with `split.seed`, greedy class-presence stratification of the test and then the validation
  patients), so that published experiments can be repeated on the same patients. Checked on ACDC: with the 150
  patients of the TF data folder it gives exactly the 30 test patients of a saved TF evaluation.
* `train.save_every`: keeps the trainable weights (the cells when the backbone is frozen) every N epochs in
  `train/epochs/`, so that a checkpoint can be selected after training with another criterion.
* `train.cell_match_epochs`: before Stage III, trains the cells for N epochs to reproduce the concatenation
  cat(decoder, skip) they replace, so the frozen decoder starts close to its original input (off by default).
* `cell.op_style: darts`: layer order of common NAS practice inside the cell (ReLU -> separable conv -> BN, pooling
  + BN, adapters ReLU -> conv -> BN); PyTorch only. The default (`auto`) keeps the order of the reference code.
* `cell.output_adapter: linear`: the output 1x1 adapter of the cell is a single convolution with bias (no ReLU / BN),
  so the cell output is not normalised before the decoder layer that reads it; PyTorch only (default `style`).
* `cell.input_adapter: linear`: the decoder and skip 1x1 adapters of the cell are single convolutions with bias;
  PyTorch only (default `style`).
* `train.cell_init: identity`: function-preserving start of Stage III. With linear input and output adapters and the
  2D reference operations, each cell is set to output exactly cat(decoder, skip) (per-channel input shifts estimated
  on training batches keep the ReLU inputs positive), so training starts from the reference prediction. Genotypes in
  which an input reaches the cell only through pooling cannot start as the identity (reported as an error); some need
  a cell at least as wide as decoder + skip channels. PyTorch only.
* `split.reference_fraction` and `train.data`: the reference can be trained on a fraction of the training patients
  (`train_ref`) and Stage III on the others (`train_rest`), which the backbone has not fitted. PyTorch only.
* `train.anchor_l2`: L2-SP regularisation towards the weights at the start of the stage (e.g. the identity cell
  init) instead of towards zero. PyTorch only.
* `split.source: file` with `split.file`: patient lists {train, val, test} from a JSON file, e.g. the lists saved by
  the 3D TF generators of the IAC papers, to evaluate on exactly the published test patients.
* Fix: new split fields no longer change the cache key of existing preprocessing caches (the cache index is reused).
