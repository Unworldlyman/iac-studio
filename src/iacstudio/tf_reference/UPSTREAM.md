# Bundled TensorFlow reference code

`src/` holds the TensorFlow implementation of the IAC papers (IEEE Access 2026, Scientific Reports 2026) from
<https://gitlab.com/emil-benedykciuk/u-net-darts-tensorflow>, commit `63e4834` (2026-10-02). Only the 66 modules the
TensorFlow backend of IAC Studio imports are included. The code runs in the TensorFlow interpreter of the study
(`backend.tensorflow.python`, environment `environments/iac-tf.yml`) with this directory on `sys.path`. The PyTorch
side never imports it.

`upstream.sha256` lists the SHA-256 checksums of the original files at `63e4834`. `upstream.diff` is the full diff of
this copy against them. Twelve files differ, and every change is marked `# iacstudio:` in the code:

| file | change | why |
|---|---|---|
| `src/cnn/utils/network.py` | `freeze_u_net=True` freezes every non-cell layer of `Network` (search supernet) and `GeneratedNetwork` (network with the discrete cell) through `freeze_all_but_cells`. The U-Net's BatchNormalization layers are frozen too, so their statistics stay fixed. | The IAC method trains only the cell. The change makes the freezing of the 2D networks explicit and checkable (`iacstudio doctor --tf`), as in the 3D networks (`network_3d.py`). |
| `src/cnn/utils/cell.py` | The input adapters and operations of the 2D cells use `_inner_filters()`: `num_filters // 4` as upstream unless `CELL_WIDTH_MULTIPLIER_2D` (consts) is not 1; the output width (`num_filters * 4`) is unchanged. | `cell.width_ratio` in 2D (upstream fixed at 1/8 of the skip channels of the 2D nnU-Net). The driver sets the multiplier (`width_ratio / (1/8)`); with the default the cells are identical to upstream. |
| `src/cnn/utils/architect.py` | (1) The Shapley `tf.function`s of `fast_simple_search_shapley` (`random_edges_tf`, `random_operations_tf`, `compute_shapley_for_operation_tf[_with_ds]`) are created once per search instead of inside `pruning_by_shapley_values`; their bodies are unchanged. (2) One Monte Carlo sample (`tf.map_fn` over the analysed operations) runs as one compiled graph. (3) `_evaluate_search_dataset` (validation after every search epoch, all search modes) runs the forward pass as a compiled graph built once per network. (4) Optional, off unless the driver sets `shapley_cache_encoder`: `_split_at_cells` splits the 2D supernet into the frozen encoder and the rest (cells, decoder, heads; same layers and weights), and each Monte Carlo sample evaluates the encoder once for all coalitions. | Upstream, these parts ran eagerly or were re-traced in every epoch, dispatched from one Python thread while the GPU was mostly idle. With the global seed set by the search scripts, the re-created random ops also restarted their random stream, so every epoch drew the same Monte Carlo coalitions; now each epoch draws new ones. |
| `src/cnn/utils/mixed_operations.py` | `MixedOp` multiplies by scalar operation weights (`tf.reshape(w, [])`). The values are unchanged. | Under Keras 3 a `(None,)`-shaped weight hides the channel count of the 1-channel partial operations of the last 2D nnU-Net level when K > 1. `Lambda(channel_shuffle)` then cannot be built. |
| `src/cnn/utils/nnunet/base_model.py` and `src/cnn/utils/network.py` (`_no_cell_level`) | With `NO_CELL_TOP_LEVELS_2D = k > 0` (consts), the 2D nnU-Net gets no cell on its k highest-resolution skip levels; the decoder concatenates the decoder and skip features there, as the network without cells. 0 (default) keeps a cell on every level. | The TF code puts a cell on all five skip levels of the 2D nnU-Net, while the schematic of the IEEE Access paper (Fig. 1) shows no cell on the highest level; this reproduces the schematic. |
| `src/cnn/utils/nnunet/loss.py` | `soft_dice` and `categorical_ce` cast the predictions to the dtype of the labels (float32). Without mixed precision this does nothing. | With `runtime.amp` the driver sets the Keras policy `mixed_float16` (as the 2D scripts of the IAC papers did), and the float16 outputs could not be multiplied by the float32 labels. |
| `src/cnn/utils/operations/consts.py` | New constants `BETA_NORMALIZATION` (default `'softmax'`), `CELL_WIDTH_MULTIPLIER_2D` (default 1) and `NO_CELL_TOP_LEVELS_2D` (default 0). The driver sets them, together with `CHANNEL_PROPORTION_COEFFICIENT` (K). | K and the edge normalisation are settings of the published experiments that are constants in the reference code; the width multiplier and the cell-free top levels are IAC Studio options (see `cell.py`, `network.py`). |
| `src/cnn/utils/operations/modules.py` | With `BETA_NORMALIZATION = 'capped_tan'`, `SplitSoftmax` uses `StrengthEdgeWeightLayer` + `CustomSoftmaxLayer`. Masks are not used, as in that version. | These are the edge weights of the 2024 code used for the IEEE Access paper. Both layers are unchanged from upstream. |
| `src/cnn/utils/dataset/generators/{acdc,amos,brats,kits}_tfrecords.py` | The example `test()` functions use neutral paths (`/path/to/data/...`, `/path/to/tfrecords/...`). | Upstream they contained the author's local data and output folders; the functions are not used by IAC Studio. |

The build probe of `iacstudio doctor --tf` checks the trainable parameters with `freeze_u_net=True` (2D nnU-Net,
K = 4, ACDC):

| network | parameters | trainable (= cell) |
|---|---|---|
| search supernet | 21.48 M | 0.49 M |
| network with the discrete cell | 21.10 M | 0.48 M |

The search stage updates only the cell weights (`Architect` applies gradients to `cell_weights`); with the
BatchNormalization layers frozen, their moving statistics also stay fixed although the model is called with
`training=True`.

An external checkout can still be used through `backend.tensorflow.repo`. It is then run as is, without these
changes, and the plan reports a warning.

To refresh the copy from a newer upstream commit, copy the same file list, re-apply `upstream.diff`, and update
`upstream.sha256`, the commit in `__init__.py` and this file.
