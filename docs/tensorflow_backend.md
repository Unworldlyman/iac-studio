# TensorFlow backend (original implementation)

The numbers published for IAC were obtained with the TensorFlow implementation (repository `u-net-darts-tensorflow`,
gitlab.com/emil-benedykciuk/u-net-darts-tensorflow). This application is a re-implementation in PyTorch (see
[porting_notes.md](porting_notes.md)). A port can never be numerically identical (framework kernels, initialisation,
data pipelines). The **TensorFlow backend** therefore runs the original code from the same study file, so that both
implementations can be compared on equal terms. The reference code is **bundled** with IAC Studio
(`src/iacstudio/tf_reference/`): the modules the backend needs, taken from commit `63e4834`, with six documented
corrections (see [Bundled reference code](#bundled-reference-code)). Nothing has to be cloned. The backend gives:

* the same **patient-level split** (the split of the study is injected into the TF TFRecord generators),
* the same **variants** (IAC, IAC-LTH, budget-matched truncated IAC, random / matched / budget-matched controls,
  adapter-only, fixed cells); random genotypes are drawn by the same generator code for both backends,
* the same **results format** (`summary.json`, `reference/eval/per_case.csv`, `seed_<s>/<variant>/result.json`), so
  the *Results* page, `iacstudio summarize` and `iacstudio compare` work for both,
* a **compatibility report** that lists every setting the TF code cannot honour and every protocol difference.

## Switching the backend

In the study file:

```yaml
backend:
  engine: tensorflow            # pytorch (default) | tensorflow
  tensorflow:
    # repo: /opt/u-net-darts-tensorflow             # optional: external checkout instead of the bundled copy
    python: ~/miniconda3/envs/iac-tf/bin/python     # interpreter of the TF environment on the execution host
    # data_dir: default dataset.root (folder with the case directories, e.g. ACDC .../training)
    # tfrecords_dir: default <output>/tensorflow/tfrecords
    # results_dir: default <output>/tensorflow/seed_{seed}
    use_app_split: true
    reuse_existing: true
```

![Backend page](images/gui_backend.png)

In the GUI: page **5. Backend** (*Engine*, paths, *Check TF compatibility*, *Check TF environment on host*). The run
is submitted exactly like a PyTorch run (locally or over SSH). The process on the execution host runs in the
iacstudio environment and starts the TF interpreter for every stage.

```bash
iacstudio tf-check study.yaml            # compatibility report (exit code 1 if the study cannot run on TF)
iacstudio tf-check study.yaml --probe    # also start the TF interpreter: TF version, GPUs and (2D) whether the
                                         # search supernet builds with the configured K and edge normalisation and
                                         # only the cell weights are trainable with freeze_u_net
iacstudio run study.yaml --output runs/kits-tf
```

## What runs where

| stage | 2D | 3D |
|---|---|---|
| TFRecords | `*TFRecordsGenerator` of the TF code, split from the study | `*TFRecordsGenerator3D`, split from the study |
| reference nnU-Net | glue around `Network` (as `train_nnunet_model.py`) | `train_nnunet_3d_model.train` |
| search (IAC = `base`, IAC-LTH = `lth`) | glue around `Architect.fast_simple_search[_base]` (as `search_in_nnunet_model.py`) | `search_nnunet_3d_iac_model.search` |
| cell training | glue around `GeneratedNetwork` (as `train_nnunet_iac_model.py`) | `train_nnunet_3d_iac_model.train` |
| patient-level evaluation | `eval_per_patient_nn` + `eval_per_patient_hd95_only` | `eval_nnunet_3d_model_patient_level.evaluate_method` |
| search with Shapley pruning (`iac_shapley`) | glue around `Architect.fast_simple_search_shapley` | `search_nnunet_3d_iac_model.search` with `--search_mode=shapley` |
| search history (`@epoch=N`) | TensorBoard text summaries of the search | same |

Settings of the published experiments that are constants in the TF code are written into its constants module
before the other reference modules are imported: `cell.partial_channels` → `CHANNEL_PROPORTION_COEFFICIENT` (K = 4
in the 2D experiments, 1 in 3D) and `cell.beta_normalization` → `BETA_NORMALIZATION` (`capped_tan`: `SplitSoftmax`
uses `StrengthEdgeWeightLayer` + `CustomSoftmaxLayer`, the edge normalisation of the IEEE Access paper). In 2D Shapley mode the search-validation reader,
which also provides the Monte Carlo batches, uses `search.shapley_batch_size` (16 in the Scientific Reports paper).

The 2D entry points of the TF repository hard-code dataset loops, result paths and genotypes. The bridge
(`src/iacstudio/tf_bridge/driver.py`) therefore contains the corresponding 20–40 lines of glue, with the same models,
losses, optimisers and schedules, and with parameters instead of constants. The 3D entry points are called
unchanged with absl flags. Nothing is written into the reference code: TF processes run in `<output>/tensorflow/work`.

## Bundled reference code

`src/iacstudio/tf_reference/src` contains the 66 modules of commit `63e4834` that the backend imports. Their original
checksums are in `upstream.sha256`, and the complete diff of the copy against them is in `upstream.diff`. The test
`tests/test_tf_reference.py` checks that only the documented files differ. Every change is marked
`# iacstudio:` in the code:

| file | change |
|---|---|
| `utils/network.py` | `freeze_u_net=True` freezes every non-cell layer of the 2D search supernet and of the network with the discrete cell, BatchNormalization included, as the 3D code does |
| `utils/architect.py` | the Shapley Monte Carlo functions are built once per search instead of in every epoch, one Monte Carlo sample runs as one compiled graph, and the validation pass after each search epoch (all search modes) uses a compiled forward pass. With `search.shapley_cache_encoder` (default on) the 2D supernet is split at the cells, and the frozen encoder is evaluated once per Monte Carlo batch for all coalitions. The computations are unchanged (the split model gives the same outputs as the whole model). Upstream, these parts ran eagerly or were re-traced every epoch on one CPU thread while the GPU idled, and under the global seed the re-created random ops repeated the same coalitions in every epoch; now each epoch draws new ones. |
| `utils/mixed_operations.py` | scalar operation weights in `MixedOp` (same values), so that Keras 3 can build the 1-channel partial operations of the last 2D level with K > 1 |
| `utils/nnunet/loss.py` | Dice and cross-entropy cast the predictions to float32, so that `runtime.amp` (Keras policy `mixed_float16`, as in the 2D scripts of the IAC papers) works; no effect without mixed precision |
| `utils/operations/consts.py` | constant `BETA_NORMALIZATION` (set by the backend, like K) |
| `utils/operations/modules.py` | `SplitSoftmax` with `capped_tan` uses the two layers of the 2024 code, which are unchanged |

`iacstudio doctor --tf` builds both 2D networks with `freeze_u_net=True`. It fails unless the trainable parameters
are exactly the cell parameters (2D nnU-Net, K = 4: 0.49 M of 21.11 M for the supernet, 0.48 M of 21.10 M with the
discrete cell). With `backend.tensorflow.repo` set, an external checkout is used as is, and the compatibility report
warns that these corrections are then missing. The probe also checks the 3D networks (`network_3d.py`):
with a 64³ patch the 31.2 M U-Net parameters are frozen in the search supernet, in the network with the discrete
cell and in the adapter-only network.

Cell initialisation: the TF search saves its initial cell weights only in IAC-LTH mode. IAC and IAC+Shapley cells
are therefore trained from a random initialisation, as in the published runs. For a like-for-like comparison with
PyTorch, set `train.cell_init: random`; the compatibility report warns otherwise.

## Compatibility levels

`iacstudio tf-check` (and the *Backend* page) classifies every setting:

| level | meaning |
|---|---|
| **mapped** | passed to the TF code (flag or argument) |
| **warning** | fixed in the TF code and different in the study: the TF value is used (e.g. LTH thresholds, search optimisers, 2D cell width 1/8) |
| **error** | cannot be expressed in the TF code: the run is refused (e.g. per-skip assignments, smp / nnU-Net v2 backbones, synthetic data, non-128 2D patches) |
| **info** | protocol difference relevant when comparing the backends |

Main protocol differences reported as *info*:

* **search data**: both backends search on two halves of the training data, weights on one and the architecture on
  the other (`split.search_data: train_halves`, default); TF halves the training volumes (ED and ES of one ACDC
  patient may fall into different halves), PyTorch the training patients. With `train_val` PyTorch uses the training
  and validation patients instead;
* **2D evaluation**: TF evaluates the stored test slices (all foreground slices plus 20 % of the background slices,
  128×128 region) aggregated per patient; PyTorch evaluates the whole volumes slice by slice. Absolute 2D Dice values
  of the two backends are therefore not directly comparable; compare the *differences to the reference* of each
  backend instead;
* **patient Dice**: TF averages the foreground classes present in the ground truth; PyTorch averages the classes
  present in the ground truth or in the prediction;
* **HD95**: computed by TF with `medpy` (NaN when `medpy` is not installed in the TF environment). In 2D the
  reference evaluation passes no voxel spacing, so TF reports HD95 in voxels of its slices while PyTorch reports
  mm; compare the 2D HD95 of the two backends only within a backend;
* **gradient clipping**: Keras `clipnorm` clips every gradient tensor separately, PyTorch `grad_clip_norm` clips the
  global norm.

## Importing existing TF results

Set `results_dir` (and `tfrecords_dir`) to an existing TF result tree, for example the runs of the IAC-LTH paper:

```yaml
backend:
  engine: tensorflow
  tensorflow:
    results_dir: /path/to/research_3d_seed{seed}     # <results>/<dataset>/nnunet3d/...
    tfrecords_dir: /path/to/tfrecords_3d
    reuse_existing: true
    variant_dirs: {iac: base, iac-lth: lth}             # app variant -> trained-with-cell/<name>
```

With `reuse_existing`, every stage whose TF outputs exist is imported instead of recomputed (searches:
`search-iac-<mode>/genotype.txt`; training: `trained-with-cell/<name>/*.weights.h5`; evaluation:
`evaluation/<name>/<name>_per_patient.csv`). Missing stages are run. Search times of imported runs are estimated from
file timestamps (`search_time_source` in `result.json`); runs of the bridge measure them directly.

## Comparing the backends

```bash
iacstudio run study_pt.yaml --output runs/acdc-pt        # backend.engine: pytorch
iacstudio run study_tf.yaml --output runs/acdc-tf        # same file, backend.engine: tensorflow
iacstudio compare runs/acdc-pt runs/acdc-tf              # or: Results page ▸ Compare with …
```

In 2D the TF models are evaluated on whole test volumes (`backend.tensorflow.evaluation: volumes`): the driver
predicts every slice with a 128x128 sliding window and writes the label volumes with their voxel spacing, and IAC
Studio computes Dice and HD95 (mm) with the same code as for PyTorch. `paper_crops` runs the evaluation scripts of the
IAC papers instead (see `porting_notes.md`); those numbers are not comparable with PyTorch.

`dataset.train_crop` defaults to `random` in both backends (new crop per sample, shuffled), which differs from the
2D scripts of the IAC papers; set it to `fixed` to train exactly as those scripts did (see `porting_notes.md`).

For every variant `compare` prints the Dice / HD95 of both studies and the paired patient-level difference
(TF − PyTorch, bootstrap 95 % CI) on the patients present in both studies, with the number of common patients.
When `use_app_split` is true, this is the whole test split.

## Preparing the TensorFlow environment

The backend is optional; the PyTorch engine does not need TensorFlow or the reference code. The simplest way is
`scripts/setup_host.sh --with-tf` (or *Set up host …* in the GUI): it creates the environment from
`environments/iac-tf.yml` and records its interpreter in the site configuration, so `backend.tensorflow.python` can
be left empty in study files (the reference code is bundled). Manually, on the execution host:

```bash
conda create -n iac-tf -c conda-forge python=3.9 pygraphviz      # pygraphviz is needed by the Shapley search
conda run -n iac-tf pip install "tensorflow[and-cuda]==2.17.*" absl-py nibabel h5py pandas matplotlib networkx \
    pillow scipy medpy                                          # medpy: HD95 of the reference evaluation
iacstudio tf-check study.yaml --probe                           # versions, GPUs, 2D supernet build test
```

The iacstudio package itself is installed in its own environment (see the README); TensorFlow and PyTorch are
never imported into the same process.

## Requirements on the execution host

* the TF environment (TensorFlow 2.11+; tested with 2.17); the reference code comes with the iacstudio package,
* the iacstudio package (it drives the stages and imports the results); TF and PyTorch live in separate environments,
* optional: `medpy` in the TF environment for HD95.

The bridge is covered by `tests/test_tf_bridge.py` with a stand-in for the TF code (no TensorFlow needed in CI). It
was also run end to end with TensorFlow 2.17 (CPU) on small synthetic datasets in the ACDC layout (2D and 3D, all
variant types).
