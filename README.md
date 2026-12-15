# IAC Studio

[![PyPI](https://img.shields.io/pypi/v/iacstudio)](https://pypi.org/project/iacstudio/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25212651.svg)](https://doi.org/10.5281/zenodo.25212651)
[![CI](https://github.com/Unworldlyman/iac-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/Unworldlyman/iac-studio/actions/workflows/ci.yml)

IAC Studio is a desktop application and command-line toolkit for modifying the skip connections of trained U-Net
and nnU-Net segmentation models while the backbone stays frozen. Into each skip connection it can implant a searched
Implantable Adaptive Cell (IAC, with the original search or with Shapley-guided pruning) or an established skip
module (attention gate, residual attention, UNet++-style nested node, MultiResUNet ResPath), together with
random-cell, adapter-only and skip-removal controls, and it compares all variants with a patient-level evaluation,
for 2D and 3D medical images. A search-efficient strategy, IAC-LTH, is included as an experimental option (see
[Experimental methods](#experimental-methods)).

With the application you:

1. choose a backbone: the reference 2D/3D nnU-Net, a trained nnU-Net v2 model or a U-Net with an
   ImageNet-pretrained encoder,
2. click, for every skip connection, what to implant (`IAC`, a skip module, random controls, adapters, a fixed cell, ...) and how
   many feature maps the cell has,
3. see the expected GPU memory, parameters and FLOPs of every stage before starting,
4. run the study (search → training of the found cell → evaluation) on this computer or on a GPU server over
   SSH, watch it live and compare the variants,
5. optionally run the same study with the original TensorFlow implementation of the IAC papers (backend switch)
   and compare both implementations patient by patient.

![IAC Studio: variant editor, cost estimate and the live monitor of a Shapley-guided search](docs/images/iac_studio_demo.gif)

*Variant editor, cost estimate and part of a Shapley-guided search in the live monitor (short demonstration on synthetic data, sped up).*

![Variant editor](docs/images/gui_variants.png)

---

## Contents

1. [Requirements](#1-requirements)
2. [Installation](#2-installation)
3. [Five-minute test](#3-five-minute-test-no-gpu-needed)
4. [Using the desktop application](#4-using-the-desktop-application)
5. [Running a study on your data](#5-running-a-study-on-your-data)
6. [Model weights: what is downloaded automatically](#6-model-weights-what-is-downloaded-automatically)
7. [Running on a remote GPU server](#7-running-on-a-remote-gpu-server)
8. [Command-line usage](#8-command-line-usage)
9. [Outputs](#9-outputs)
10. [Troubleshooting](#10-troubleshooting)
11. [Tests, documentation, citation, license](#11-tests-documentation-citation-license)

---

## 1. Requirements

| | |
|---|---|
| Operating system | Linux (tested). The GUI also needs a desktop session (X11/Wayland). |
| Python | 3.10 or newer |
| PyTorch | 2.1 or newer |
| GPU | an NVIDIA GPU with CUDA for real studies. The CPU is enough for the demo, the tests and the cost estimates. |
| Remote execution | OpenSSH client and `rsync` on the computer running the GUI |

## 2. Installation

### 2.0 Automatic setup (recommended)

`scripts/setup_host.sh` prepares a machine with the tested versions. It needs only Linux, `git`, `curl` and, for a
GPU, the NVIDIA driver (conda is installed into `~/miniforge3` if it is missing; no sudo). It first prints a plan
(environments, versions, download size, what is changed) and asks for confirmation:

```bash
git clone https://github.com/Unworldlyman/iac-studio.git iac-studio && cd iac-studio
scripts/setup_host.sh --gui              # this computer: environment "iacstudio" with the desktop application
scripts/setup_host.sh --with-tf          # additionally the TensorFlow backend (environment "iac-tf" + reference code)
scripts/setup_host.sh --dry-run          # only show the plan
```

It creates the conda environment `iacstudio` (Python 3.12, PyTorch build matching the driver, versions pinned in
`environments/iacstudio-constraints.txt`), optionally the environment `iac-tf` (`environments/iac-tf.yml`: the
TensorFlow 2.17 / Keras 3.4 environment of the published experiments; the reference code itself is bundled), writes
the **site configuration** `~/.config/iacstudio/site.yaml` (interpreters) and
runs `iacstudio doctor` (`--tf`). With the site configuration in place, a study file only needs the location of the
data (`dataset.root`) and of the results (`output_dir`, or the work directory of the execution host).

A GPU server is prepared from the laptop in the same way, without logging in: define the SSH host in the GUI
(*Settings ▸ Execution hosts*), then press *Set up host …* (or run `iacstudio setup-host <host> [--with-tf]`). The
source tree is copied to the server, the script runs there with its plan shown first, and the interpreter it reports
is stored in the host profile.

The datasets cannot be downloaded automatically (their licences require registration); see
[section 5.1](#51-put-the-data-in-one-of-the-supported-layouts).

### 2.1 Installation from PyPI

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch                     # or the CUDA build for your driver, see https://pytorch.org
pip install "iacstudio[all]"          # GUI + nnU-Net v2 import + pretrained-encoder U-Nets
iacstudio doctor                      # shows torch, CUDA and the visible GPUs
iacstudio-gui                         # desktop application
```

The package contains the application, the presets and the bundled TensorFlow reference code. The automatic host
setup (`scripts/setup_host.sh`, *Set up host …*) and the tests need a clone of the repository (sections 2.0 and 2.2).

### 2.2 Manual installation: workstation with a GPU (GUI and computation on one machine)

```bash
git clone https://github.com/Unworldlyman/iac-studio.git iac-studio
cd iac-studio
python -m venv .venv && source .venv/bin/activate
pip install torch                     # or the CUDA build for your driver, see https://pytorch.org
pip install -e ".[all]"               # GUI + nnU-Net v2 import + pretrained-encoder U-Nets
iacstudio doctor                         # shows torch, CUDA and the visible GPUs
```

### 2.3 Manual installation: laptop for the GUI and a GPU server for computation

On the **laptop** (no GPU needed): the same as 2.1 or 2.2, with the CPU build of PyTorch
(`pip install torch --index-url https://download.pytorch.org/whl/cpu`).

On the **GPU server** (no GUI needed):

```bash
git clone https://github.com/Unworldlyman/iac-studio.git iac-studio && cd iac-studio
python -m venv ~/venvs/iacstudio && source ~/venvs/iacstudio/bin/activate
pip install torch                     # CUDA build matching the server driver
pip install -e ".[smp,nnunetv2]"
iacstudio doctor
```

Then connect the laptop to the server as described in [section 7](#7-running-on-a-remote-gpu-server).

### 2.4 Optional extras

| extra | adds |
|---|---|
| `gui` | PySide6 desktop application, live plots |
| `smp` | U-Nets with pretrained encoders (`segmentation_models_pytorch`) |
| `nnunetv2` | import of trained nnU-Net v2 models (`dynamic_network_architectures`) |
| `all` | all of the above |
| `dev` | `pytest`, `ruff` |

For nnU-Net v2 preprocessed data saved as `.b2nd` (nnU-Net ≥ 2.5) also run `pip install blosc2`.

## 3. Five-minute test (no GPU needed)

The `synthetic_quickstart` preset generates a small dataset and runs a complete study with a tiny network:
reference U-Net training, IAC search, a budget-matched random cell, a per-skip mixed variant and the
patient-level evaluation. On a laptop CPU it takes under a minute. The numbers are meaningless; the test only
checks that everything works.

```bash
iacstudio init synthetic_quickstart demo.yaml     # write the study file
iacstudio estimate demo.yaml                      # memory / parameters / FLOPs of every stage
iacstudio run demo.yaml --output runs/demo        # run the whole study
cat runs/demo/summary.csv                      # one row per variant
```

The same in the GUI: `iacstudio-gui`, then *File ▸ New from preset ▸ synthetic_quickstart*, then
*7. Run & monitor ▸ Start study*.

## 4. Using the desktop application

Start it with `iacstudio-gui`, or `iacstudio-gui study.yaml` to open a saved study. The pages on the left are meant to
be filled in order:

| page | what you do |
|---|---|
| **1. Study & data** | dataset type and root folder, 2D or 3D, patch size, patient-level split, seeds, device. Paths refer to the *execution host* shown in the toolbar. |
| **2. Model** | backbone and its weights; *Inspect skip connections* builds the network and lists every skip (channels, resolution). Cell search space: nodes, operations, feature-map ratio. |
| **3. Variants & skips** | a *variant* is one model to compare. Click a skip connection in the U-Net diagram and choose the method, group and number of inner feature maps. *Add paper protocol* creates IAC, random controls (uniform, operation-matched, budget-matched) and an adapter-only ablation (plus IAC-LTH and truncated IAC when experimental methods are enabled). |
| **4. Search & training** | hyper-parameters of the search, the cell training, the reference training, the loss and the evaluation. Hover a field for its description. |
| **5. Backend** | `pytorch` (this application) or `tensorflow` (the original implementation used in the IAC publications, run through a bridge). *Check TF compatibility* lists what the TF code honours, what it fixes and the protocol differences; studies it cannot express are refused. See [docs/tensorflow_backend.md](docs/tensorflow_backend.md). |
| **6. Cost estimate** | *Estimate* gives peak GPU memory, activations, parameters and FLOPs for every stage and variant without a GPU. *Measure on GPU* runs a few real steps on the execution host. *Check execution host* reads the GPU size, and rows that do not fit are marked **NO**. |
| **7. Run & monitor** | *Start study*, *Stop* (graceful, can be resumed), *Kill*, *Attach to run* (after restarting the GUI), *Fetch results*. Live loss/Dice, active operations, α·β importance, pruning mask (IAC-LTH) and the current cell. |
| **8. Results** | Dice and HD95 per variant (mean ± sd over seeds), backend, search epochs and time, paired patient-level differences against the reference with 95 % bootstrap CIs. *Compare with …* adds a second study folder (e.g. the other backend) and shows paired differences on the common patients. |

*File ▸ Save* writes the study as YAML. *Show YAML* previews it, and the same file can be run from the command
line.

Methods available per skip connection:

| method | meaning |
|---|---|
| `none` | original concatenation (no cell) |
| `adapter` | only the 1×1 adapters of a cell (ablation) |
| `iac` | full differentiable search with a fixed budget (IEEE Access 2026) |
| `iac_shapley` | IAC with Shapley-guided pruning: Monte Carlo Shapley values on held-out batches remove operations and edges until two edges with one operation remain per node (Scientific Reports 2026) |
| `iac_lth` | **experimental**. IAC-LTH: pruning of stable edges, stops when every edge has one operation (hidden in the GUI unless enabled) |
| `random` | uniformly random cell |
| `random_matched` | the operations of a source cell shuffled over random inputs |
| `random_budget` | random cell with the same operation parameters and FLOPs (±tolerance) as a source cell |
| `fixed` | a given cell: genotype string, `file:/path`, or `variant:<name>[:<group>][@epoch=N]` |
| `attention_gate` | baseline: additive attention gate of Attention U-Net on the skip features (PyTorch only) |
| `residual_attention` | baseline: residual channel attention on the skip path (PyTorch only) |
| `nested` | baseline: UNet++-style nested node with the next deeper encoder features, added to the skip features (PyTorch only) |
| `respath` | baseline: residual path of MultiResUNet (3x3 conv + 1x1 shortcut blocks, length 1-4 from the deepest skip) added to the skip features (PyTorch only) |
| `drop` | ablation: the skip features are replaced by zeros (no parameters; evaluated only when the backbone is frozen) (PyTorch only) |

Skips of one variant with the same method and *group* share one cell architecture (separate weights), as in the
IAC papers. Different groups are searched independently. The skip-module baselines keep the concatenation
width of the original U-Net (decoder features + modified skip features), so they can be trained with a frozen
backbone; their inner width defaults to half the skip channels (`width_ratio` / `inner_channels` per skip).

## 5. Running a study on your data

### 5.1 Put the data in one of the supported layouts

| `dataset.kind` | expected layout under `dataset.root` |
|---|---|
| `acdc` | `patient001/Info.cfg`, `patient001/patient001_frame01.nii.gz`, `patient001_frame01_gt.nii.gz`, … (the ED and ES frames of a patient stay in one split) |
| `brats2023` | `BraTS-GLI-00000-000/BraTS-GLI-00000-000-{t2f,t1c,t1n,t2w,seg}.nii.gz`, … (modalities chosen with `dataset.modalities`, default `t2f, t1c`) |
| `kits23` | `case_00000/imaging.nii.gz`, `case_00000/segmentation.nii.gz`, … |
| `amos22` | `dataset.json`, `imagesTr/amos_0001.nii.gz`, `labelsTr/amos_0001.nii.gz` (`imagesVa`/`labelsVa` are also used) |
| `nnunet_raw` | an nnU-Net raw dataset: `dataset.json`, `imagesTr/<case>_0000.nii.gz`, `labelsTr/<case>.nii.gz` |
| `nnunet_preprocessed` | `nnUNet_preprocessed/DatasetXXX_Name` with `dataset.json`, `splits_final.json`, `nnUNetPlans_2d/*.npz` or `*.b2nd` |
| `synthetic` | generated, no files needed |

The first run creates a normalised cache (`<output>/cache`, or `dataset.cache_dir`) and the patient-level split.
Later runs reuse it.

Data from other fields can be converted to the `nnunet_raw` layout; [examples/oxford_pets](examples/oxford_pets)
converts a natural-image dataset (photographs of pets) and runs a study on a U-Net with a pretrained encoder.

### 5.2 Start from a preset

| preset | setting |
|---|---|
| `acdc_2d_nnunet`, `brats2023_2d_nnunet`, `kits23_2d_nnunet`, `amos22_2d_nnunet` | 2D nnU-Net, settings of the 2D nnU-Net experiments of the IAC studies |
| `acdc_3d_nnunet`, `brats2023_3d_nnunet`, `kits23_3d_nnunet`, `amos22_3d_nnunet` | 3D nnU-Net, patch and batch sizes of the 3D experiments, three seeds |
| `nnunetv2_import_2d` | IACs in a trained nnU-Net v2 model (2d configuration) |
| `acdc_2d_smp_resnet34` | U-Net with an ImageNet-pretrained ResNet-34 encoder |
| `synthetic_quickstart` | the demo of section 3 |

```bash
iacstudio init kits23_3d_nnunet kits.yaml
# edit dataset.root (and output_dir) in kits.yaml, or do it on page 1 of the GUI
```

### 5.3 Check, estimate, run

```bash
iacstudio inspect kits.yaml           # does the dataset read correctly? which skip connections exist?
iacstudio estimate kits.yaml          # will every stage fit into the GPU?
iacstudio estimate kits.yaml --probe  # the same, measured on the GPU (a few real steps with random data)
iacstudio run kits.yaml --output runs/kits3d
```

If a stage does not fit, reduce `search.batch_size`, `search.patch_size` (3D), the cell width (`cell.width_ratio`
or per skip `inner_channels`), or enable `runtime.amp`.

### 5.4 Stop and resume

Stopping keeps all checkpoints. Stop with *Stop* in the GUI, or create the file `STOP` in the output directory
(`touch runs/kits3d/STOP`). Run the same command again to continue from the last finished epoch. Finished stages
and variants are not recomputed.

## 6. Model weights: what is downloaded automatically

IAC search needs a **trained** segmentation network, which is then frozen. Where it comes from depends on
`backbone.kind`:

| backbone | weights | automatic download |
|---|---|---|
| `smp_unet` (U-Net with VGG / ResNet / EfficientNet … encoder) | public ImageNet weights of the **encoder** (`backbone.encoder_weights: imagenet`) | **yes**, on first use, into `~/.cache/huggingface/hub/` (needs internet access on the execution host) |
| `nnunetv2` | a trained nnU-Net v2 results folder (`backbone.nnunet_model_dir`, with `plans.json`, `dataset.json`, `fold_k/checkpoint_final.pth`) | **no**: train it with nnU-Net, or download and unpack a published model yourself |
| `nnunet_port` | none publicly available | **no** |

* With `smp_unet` and `nnunet_port` the study first trains or fine-tunes a **reference U-Net** on your dataset
  (stage `reference`, settings in *Search & training ▸ Reference U-Net training*). ImageNet weights only
  initialise the encoder; they are not a segmentation model. The reference is trained once per study and shared
  by all variants and seeds.
* To reuse a reference from an earlier study instead of training it again, set
  `backbone.weights: <old study>/reference/train/best.pt`.
* With `nnunetv2` the imported model is the reference. Use `dataset.kind: nnunet_preprocessed` and
  `split.source: nnunet_fold`, so that the inputs match nnU-Net's preprocessing and the test patients are the
  validation patients of that fold (patients used to train the model are never tested).
* Offline server: run the study once on a machine with internet access, then copy
  `~/.cache/huggingface/hub/models--smp-hub--<encoder>.imagenet` to the same path on the server.

## 7. Running on a remote GPU server

1. Install the toolkit on the server (section 2.3). Datasets and model folders must be on the server.
2. Check that `ssh <server>` works **without a password prompt** (SSH key + agent, or an entry in `~/.ssh/config`).
3. In the GUI: *Settings ▸ Execution hosts ▸ Add SSH host*. Enter:
   * **Host**: alias from `~/.ssh/config` or `user@server`
   * **Python on host**: e.g. `~/venvs/iacstudio/bin/python` or `conda run -n iacstudio python`
   * **Work directory**: where runs are stored, e.g. `~/iacstudio-runs`
   * **Environment** (optional): e.g. `CUDA_VISIBLE_DEVICES=0`
4. *Test connection* lists the remote GPUs. Select the server in the toolbar (*Execution host*).

From then on *Inspect*, *Estimate*, *Measure on GPU* and *Start study* run on the server. The study runs detached,
so closing the laptop or losing the connection does not stop it. *Attach to run* reconnects to the live progress,
and *Fetch results* copies the results (without checkpoints) to the laptop for the *Results* page.
More details: [docs/remote_execution.md](docs/remote_execution.md).

## 8. Command-line usage

Every GUI action has a command-line equivalent, so studies can also be scripted or run on clusters:

```bash
iacstudio init <preset> study.yaml                 # write a preset study file
iacstudio inspect study.yaml                       # dataset summary and skip connections (JSON)
iacstudio estimate study.yaml [--probe] [--json]   # cost of every stage and variant
iacstudio prepare study.yaml                       # only build the preprocessing cache and split
iacstudio run study.yaml --output DIR              # run everything (resumable)
iacstudio run study.yaml --variants iac,random-budget --stages search,train,eval
iacstudio summarize DIR                            # rebuild summary.json / summary.csv
iacstudio compare DIR_A DIR_B [--json]             # paired comparison of two studies (e.g. PyTorch vs TensorFlow)
iacstudio tf-check study.yaml [--probe]            # compatibility report for the TensorFlow backend
iacstudio doctor [--json]                          # software and GPU report
```

### PyTorch or TensorFlow backend

`backend.engine: tensorflow` runs the study with the original TensorFlow implementation of the IAC publications
instead of this package: same split, same variants, results imported into the same `summary.json`. Existing TF
results (e.g. the runs of the papers) can be imported instead of recomputed. Details, the list of settings the TF code
cannot honour and the protocol differences between the two implementations:
[docs/tensorflow_backend.md](docs/tensorflow_backend.md).

All settings are described in [docs/config_reference.md](docs/config_reference.md).

### Experimental methods

**IAC-LTH** (Jensen–Shannon-stability pruning with early termination of the search) is described in a preprint
([arXiv:2604.14849](https://arxiv.org/abs/2604.14849)) and has not yet been validated in a peer-reviewed publication.
It is fully implemented (PyTorch and TensorFlow backends), but:

* the GUI hides it unless *Settings ▸ Show experimental methods* is enabled (or `IACSTUDIO_EXPERIMENTAL=1`),
* the presets contain the `iac-lth` and `iac-truncated` variants with `enabled: false`,
* studies that use it run normally from YAML / the CLI and log a warning (`experimental` event).

## 9. Outputs

```
DIR/
  study.yaml            exact configuration of the run
  environment.json      package versions, GPU, git commit
  events.jsonl          progress events (what the GUI displays)
  summary.json/.csv     results of all variants and seeds, paired differences vs. the reference
  reference/            reference U-Net (train/best.pt) and its evaluation
  seed_<s>/<variant>/
    search/genotypes.json            found cell per group, stop epoch, search time
    search/genotypes_per_epoch.jsonl cell after every search epoch
    train/best.pt                    trained model with the implanted cells
    eval/per_case.csv                Dice / HD95 per patient case and class
    result.json
```

## 10. Troubleshooting

| problem | solution |
|---|---|
| `qt.qpa.plugin: Could not load the Qt platform plugin "xcb"` | install the Qt system libraries, e.g. `sudo apt install libxcb-cursor0 libxkbcommon-x11-0 libegl1` |
| CUDA out of memory | check *Cost estimate*; reduce the search batch/patch size or the cell width; enable `runtime.amp` |
| SSH host test fails | run `ssh <host> true` in a terminal. It must succeed without any prompt. Check *Python on host* with `ssh <host> '<python> -m iacstudio doctor'`. |
| `No cases found for dataset kind=…` | compare the folder with the layouts in section 5.1; `iacstudio inspect study.yaml` prints what was found |
| encoder weights cannot be downloaded | the execution host has no internet access: see the offline note in section 6, or set `encoder_weights: null` |
| a study was interrupted | run the same `iacstudio run` command (or *Start study* with the same run name) again; it resumes |

## 11. Tests, documentation, citation, license

```bash
pip install -e ".[all,dev]"
QT_QPA_PLATFORM=offscreen pytest      # CPU only, a few minutes
ruff check src tests
```

The tests cover the cell/search implementation against the reference definitions, nnU-Net v2 import (output
identical to the original network), an end-to-end study with resume, the GUI and SSH execution (with a stand-in
`ssh`).

Documentation: [user guide](docs/user_guide.md) · [configuration reference](docs/config_reference.md) ·
[architecture](docs/architecture.md) · [remote execution](docs/remote_execution.md) ·
[fidelity to the reference implementation](docs/porting_notes.md).

This is a PyTorch re-implementation of the TensorFlow code used in the IAC studies. Results obtained
with it are not expected to be bit-identical to the published numbers; see
[docs/porting_notes.md](docs/porting_notes.md).

If you use the software, please cite it ([CITATION.cff](CITATION.cff); archived on Zenodo,
[doi:10.5281/zenodo.25212651](https://doi.org/10.5281/zenodo.25212651) for all versions) and the IAC paper:
E. Benedykciuk, M. Denkowski, G. Wójcik, "Implantable Adaptive Cells in U-Net Skip Connections: Low-Compute
Retrofit for Medical Segmentation", *IEEE Access*, 2026, doi:10.1109/ACCESS.2026.3663864.
Shapley-guided pruning: E. Benedykciuk, M. Denkowski, G. M. Wójcik, "Improving medical image
segmentation in pre-trained U-Nets using Shapley-guided pruning of adaptive skip-connection modules", *Scientific
Reports* 16, 29585 (2026), doi:10.1038/s41598-026-59012-w.

License: MIT ([LICENSE.txt](LICENSE.txt)).
