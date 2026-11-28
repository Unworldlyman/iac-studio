# Architecture

```
            ┌──────────────── desktop (PySide6) ─────────────────┐
            │ pages: study/data · model · variants · hyper-params │
            │        backend · cost · run & monitor · results     │
            │ forms generated from config.py (pydantic)           │
            └───────────────┬─────────────────────────────────────┘
                            │ StudyConfig (YAML)        ▲ events.jsonl (JSON lines)
                            ▼                           │
            ┌──────────── executors ──────────────────────────────┐
            │ LocalExecutor: detached process on this machine     │
            │ SSHExecutor:   OpenSSH + nohup/setsid + tail -F     │
            └───────────────┬─────────────────────────────────────┘
                            │ python -m iacstudio run|estimate|inspect|doctor
                            ▼
            ┌──────────── engine (execution host) ────────────────┐
            │ data.preprocess → cache, patient-level split         │
            │ study.StudyRunner: reference → per seed / variant:   │
            │   search (engine.search + nas.lth) → genotypes       │
            │   (+ nas.random_cells) → cell training (engine.train)│
            │   → patient-level evaluation (engine.evaluate)       │
            │ cost: meta-device estimate, CUDA probe               │
            │ backend.engine = tensorflow:                         │
            │   tf_bridge.TFStudyRunner → <TF python> driver.py    │
            │   (original TF code per stage) → import of results   │
            └──────────────────────────────────────────────────────┘
```

## Packages

| package | responsibility |
|---|---|
| `iacstudio.config` | the study schema (pydantic): datasets, backbone, cell space, search, training, evaluation, runtime, variants |
| `iacstudio.search_space` | primitives, `SearchCell`, `DiscreteCell`, `AdapterOnlyCell`, `ArchitectureParameters`, `Genotype` |
| `iacstudio.nas` | IAC-LTH pruning (`lth.py`), random-cell controls and cost profiles (`random_cells.py`) |
| `iacstudio.models` | `SkipUNet` interface (skip points + replaceable fusions) and adapters: `nnunet_port`, `nnunetv2_import`, `smp_unet` |
| `iacstudio.data` | readers, normalisation/resampling cache, 2D slice and 3D patch samplers, augmentation |
| `iacstudio.engine` | assembly of cells into backbones, search loop, training loop, evaluation/metrics, orchestration, events |
| `iacstudio.cost` | analytic (meta device) and measured (CUDA) cost of every stage |
| `iacstudio.executors` | local and SSH execution, run registry |
| `iacstudio.tf_bridge` | TensorFlow backend: compatibility report (`plan.py`), stage driver executed by the TF interpreter (`driver.py`), runner and result import (`runner.py`) |
| `iacstudio.compare` | paired comparison of study folders (e.g. PyTorch vs TensorFlow) |
| `iacstudio.gui` | desktop application |
| `iacstudio.cli` | `iacstudio run / prepare / inspect / estimate / doctor / summarize / compare / tf-check / init` |

## Key extension points

* **New backbone**: subclass `SkipUNet`, implement `skip_points()`, `input_divisor`, `forward()` calling
  `self.fusions[i](decoder_tensor, skip_tensor)` at every skip, and register it in `engine/assembly.py`.
* **New operation**: add a factory to `OPS` in `search_space/primitives.py` (and its family in
  `OPERATION_FAMILIES` for cost profiles).
* **New search strategy**: add a `CellMethod`, extend `engine/search.py` (groups are independent, so strategies can
  coexist in one supernet).
* **New dataset layout**: add a reader returning `CaseRecord`s in `data/readers.py`.

## Design decisions

* One declarative file describes a study; the GUI only edits it. Every GUI action is a CLI command, so studies can
  be scripted, run on clusters and reproduced without the GUI.
* Cell assignment is per skip connection, with groups for parameter sharing; the paper protocol (one shared
  genotype for all skips) is the default group behaviour.
* All stages write plain files and checkpoints, are resumable and stop gracefully on a `STOP` file.
* The TensorFlow backend runs the original code in its own interpreter and environment (TF and PyTorch are never
  imported into one process); it shares the split computation, the random-genotype generators, the result format and
  the statistics with the PyTorch backend, so that differences between results come from the implementations.
* Cost estimation instantiates models on PyTorch's `meta` device, so the expected memory of a 3D search can be
  checked on a laptop without allocating memory.
