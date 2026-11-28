# Fidelity to the TensorFlow reference implementation

The toolkit re-implements, in PyTorch, the code used for the IAC and IAC-LTH studies
(`u-net-darts-tensorflow`). This page lists every behaviour that was reproduced on purpose and every known
difference, so that results can be interpreted correctly.

## Reproduced

| aspect | reference behaviour | where |
|---|---|---|
| operation set | `skip_connect, max_pool_3x3, avg_pool_3x3, dil_conv_3x3, dil_conv_5x5, sep_conv_3x3, sep_conv_5x5` | `search_space/primitives.py` |
| 2D operations | `sep/dil_conv` = one depthwise-separable conv + ReLU (Keras `SeparableConv2D(activation='relu')`), pooling without BN | `OpStyle.TF2D` |
| 3D operations | `sep/dil_conv` = full 3D conv + BN + ReLU, pooling + BN | `OpStyle.TF3D` |
| "same" average pooling | padded values excluded from the mean (also for maps smaller than the kernel) | `SameAvgPool` |
| cell | 2 inputs (decoder, skip) → 1x1 adapters → 4 nodes, 14 edges → concat of the last 4 nodes → 1x1 adapter to the original concat width | `search_space/cells.py` |
| adapter order | 2D: conv → ReLU → BN; 3D: conv → BN → ReLU | `PointwiseAdapter` |
| cell width | 2D nnU-Net: skip/8 inner maps (`width_ratio: auto`); 3D: equal to the skip width ("skip" mode) | `engine/assembly.py` |
| α/β initialisation | constant 1.0 | `ArchitectureParameters` |
| cell weight initialisation | Glorot-uniform kernels and zero biases, the Keras default of the TF cell layers, with the Keras fan convention for depthwise convolutions (`cell.weight_init: glorot_uniform`); `he_normal` and the PyTorch defaults are available | `search_space/weight_init.py` |
| α normalisation | one masked softmax over all active (edge, op) entries (`alpha_normalization: global`); `per_edge` (standard DARTS) is available | `arch_params.py` |
| β normalisation | masked softmax over the incoming edges of each node | `normalized_betas` |
| IAC search | warm-up (cell weights only), then per step: architecture step on a validation batch, weight step on a training batch | `engine/search.py` |
| IAC-LTH search | joint weight + architecture step on the training batch; importance Θ = α·β on raw parameters (masked); JS between successive epochs; ε₀ = 1e-6, κ = 2, z = 2; lower-outlier pruning or weakest op; ε reset after pruning; stop when every edge has one op; keep the 2 strongest inputs per node | `nas/lth.py` |
| IAC discretisation | per-edge softmax(α) × node-softmax(β); 2 strongest edges per node; ops with weight > 0.3 or the best one | `derive_genotype` |
| optimisers | search: SGD lr 0.01 (cell weights), Adam lr 1e-3 eps 1e-7 (α, β), the Keras defaults used by the reference; cell training: Adam 1e-3, 10 % linear warm-up + cosine decay to 1e-6 | `config.py` |
| loss | w·(1 − soft Dice over present foreground classes) + (1 − w)·CE, w = 0.5; deep-supervision weights ∝ 1/2ⁱ | `engine/losses.py` |
| deep supervision | 2D: auxiliary softmax outputs upsampled bilinearly to the label size; 3D: labels downsampled | `deep_supervision_mode` |
| normalisation layers | InstanceNorm (affine, eps 1e-5) in the backbone (Keras `GroupNormalization(groups=filters)`); Keras BN defaults (momentum 0.99, eps 1e-3) in cells | |
| 2D sampling | background-only slices kept with p = 0.2; foreground-biased crops (p = 0.66; `dataset.train_crop: fixed` gives the fixed centroid crops of the 2D scripts, see Known differences); light augmentation (flips, rot90, ±15° with p = 0.2, scale 0.7–1.4 always, gamma 0.7–1.5 with p = 0.3, noise with p = 0.15); scaling is an affine zoom instead of resize + crop | `data/` |
| frozen backbone | only the cells (and α, β) are trained in search and cell training; normalisation statistics of the backbone fixed (`train.freeze_backbone`, `freeze_norm_stats`) | `freeze_backbone` |
| cell initialisation for training | rewinding to the search initialisation (`cell_init: search_init`) | `engine/study.py` |
| random controls | operation-matched shuffling and uniform budget-matched sampling (±5 % operation parameters and FLOP proxy, source histogram excluded) | `nas/random_cells.py` |
| PC-DARTS partial channels | first C/K channels through the operations, the rest forwarded, channel shuffle with K groups; K = 4 in the 2D experiments of the IAC papers, 1 in 3D (`cell.partial_channels`) | `MixedOp` |
| capped edge normalisation (IEEE Access) | `tan(pi/2.4 (x - 1)) + 1` with +0.2 for the two strongest entries, softmax capped at 0.5 per node (`cell.beta_normalization: capped_tan`); values and gradients equal to the TF layers to float32 precision (`tests/test_shapley_and_beta.py`) | `capped_tan_softmax` |
| Shapley-guided search (Scientific Reports) | warm-up, then per epoch: joint step on the search-training data; Monte Carlo Shapley values (10 batches, random coalitions of edges/operations, supernet in inference mode with binary masks); recomputed before epoch 50, then Θ ← Θ_new + 0.3 Θ_prev; operation outliers (z < -2) or the weakest operation; edges removed when their last operation goes, keeping two edges per node; stop at 2 × nodes operations. Pruning decisions equal to the reference code on 3000 random states | `nas/shapley.py` |
| weight transfer with K > 1 | search ops are smaller than final ops; their weights are written into the leading channels (as `Network.load_weights`) | `DiscreteCell.load_from_search_cell` |
| genotype strings | `Genotype(normal=[(op, node, source), ...], normal_concat=range(2, 6))` | `search_space/genotype.py` |

## Known differences

* **Framework numerics.** Random number generators, cuDNN kernels and data loading differ between Keras and PyTorch;
  published numbers are not expected to be reproduced bit-for-bit.
* **Epoch counting.** Epochs are counted from 1; the reference loop started at epoch 0, i.e. it ran one more
  warm-up epoch for the same nominal `warmup_epochs`.
* **Data pipeline.** TFRecords are replaced by a memory-mapped `.npy` cache. In 3D an epoch is a fixed number
  of random patches (`iterations_per_epoch`), whereas the reference iterated once over pre-extracted patches.
* **2D training crops** (`dataset.train_crop`). The 2D scripts of the IAC papers read the training slices with
  `DatasetReader(augment=False)`: every epoch shows the same 128x128 crop around the foreground centroid, in file
  order. IAC Studio defaults to `random` in both backends: a new crop per sample (foreground-centred with
  `foreground_probability`, otherwise anywhere in the slice) and shuffled samples. `fixed` reproduces the published
  pipeline. On ACDC 2D (one seed, 20 test patients, four genotypes) `random` gave the TF backend 0.04-0.07 higher
  Dice for the cell variants. With `fixed`, PyTorch dropped to 0.40-0.58 Dice: its evaluation uses whole slices,
  while TF evaluates centre crops like the ones it was trained on. In the TF backend the validation batches of the
  search (architecture steps, Shapley) always keep the fixed crops; in PyTorch they follow `train_crop`.
* **Evaluation (2D).** The evaluation scripts of the IAC papers score the stored test slices (all foreground
  slices and 20 % of the background slices) inside a 128x128 crop centred on the ground-truth foreground, ignore
  classes absent in the ground truth and compute HD95 in voxels. IAC Studio evaluates every slice of the whole
  volume with a sliding window, counts false positives everywhere, reports HD95 in mm and aggregates per patient,
  in both backends with the same code (`backend.tensorflow.evaluation: volumes`; the paper scripts as
  `paper_crops`). Models trained on fixed crops look good only under the paper protocol: on ACDC 2D the TF
  reference trained with fixed crops scored Dice 0.81 there and 0.13 on whole volumes.
* **Input normalisation (2D).** Both use a per-case foreground z-score; the TF generators then set the voxels that
  were 0 back to 0 and store the slices as float16, PyTorch keeps the normalised value of those voxels.
* **Pruned operations are skipped.** Operations/edges with a zero mask are not computed (identical forward
  result, less compute); the reference evaluated them with weight 0.
* **Validation during search** uses soft-maxed weights; in the reference the masked softmax returned raw
  logits when called in inference mode, which affected only the logged validation Dice.
* **Budget-matched cost proxy** is computed for the actual operation style (separable 2D or full 3D) at the
  training patch size; the reference proxy was defined for 3D full convolutions only (identical in that case).
* **Gradient clipping.** Keras `clipnorm=1.0` (reference U-Net training, 3D cell training) clips every gradient
  tensor separately; `grad_clip_norm` clips the global norm of all trainable parameters.
* **Training hyper-parameters.** The papers do not list the optimiser settings of the reference U-Net and of the
  cell training; the paper presets use those of the TF code (reference: Adam 1e-4, constant, clipping 1.0; 2D cells:
  Adam 1e-3 with 10 % warm-up and cosine decay; 3D cells: Adam 1e-4 with ReduceLROnPlateau and early stopping 60).
* **Shapley Monte Carlo sampling** uses NumPy's generator instead of TensorFlow's; coalitions follow the same rules
  (sampling distributions checked against the reference) but are not the same random draws.
* **Shapley encoder reuse** (`search.shapley_cache_encoder`, default on; not in the reference implementation). The
  backbone is frozen during search, so its encoder features of a Monte Carlo batch are the same for every coalition.
  They are computed once per batch, and only the cells, decoder and heads run per coalition. The Shapley values are
  identical with and without it (`tests/test_shapley_and_beta.py`); the TF backend uses the same split.
* **Shapley edge outliers.** The reference compares the index of an edge within its node with the absolute edge
  range; the port reproduces this. For 4-node cells such edge outliers cannot occur in practice
  (|z| ≤ √(n − 1) ≤ 2 for at most five edges per node).
* **Skip-module baselines.** The attention-gate, residual-attention and nested skip modules of the TF code exist only
  for its plain U-Net backbones and change the decoder input (the attention cell outputs the gated skip alone). IAC
  Studio provides `attention_gate`, `residual_attention` and `nested` as PyTorch fusion modules for every backbone,
  following the original formulations and keeping the concatenation width, so they are comparable with IACs on a
  frozen backbone; they are not numerical ports of the TF cells.
* **Not ported:** the TF attention-gate cells, AWS/SageMaker scripts and import of
  Keras `.h5` weights (reference U-Nets are trained, or imported from nnU-Net v2, inside the toolkit).

## Running the original implementation

When a difference matters for a result, run the same study with `backend.engine: tensorflow`: the bridge executes
the TensorFlow code with the same split and variants and imports the results for a paired comparison
([tensorflow_backend.md](tensorflow_backend.md)).
