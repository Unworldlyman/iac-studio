# User guide

## Concepts

* **Reference U-Net**: the trained network that is retrofitted. It is imported (nnU-Net v2, a `.pt`
  checkpoint) or trained once by the study, then frozen.
* **Skip connection**: a decoder stage where encoder and decoder features are fused. Index 0 is the deepest.
* **Variant**: one model to compare: a method assigned to every skip connection. All variants share the
  reference U-Net and the data split.
* **Group**: skips of a variant with the same search method and group share architecture parameters (one
  genotype, separate weights per skip), as in the IAC papers. Different groups are searched independently;
  IAC and IAC-LTH groups can be mixed in one variant.
* **Seed**: each seed repeats search and training of every variant (the reference stays fixed).

## Typical study (paper protocol)

1. `File ▸ New from preset ▸ acdc_2d_nnunet` (or a 3D preset).
2. *Study & data*: set the dataset root on the execution host and the seeds.
3. *Model ▸ Inspect skip connections*.
4. *Variants ▸ Add paper protocol*: `iac`, `random-uniform`, `random-matched`, `random-budget`, `adapter-only`.
   With *Settings ▸ Show experimental methods* also `iac-lth` and `iac-truncated` (IAC genotype at the epoch where
   IAC-LTH stopped); IAC-LTH is a preprint method (arXiv:2604.14849), not yet peer-reviewed.
5. *Cost estimate*: check that every stage fits the GPU; reduce `search.batch_size` or `search.patch_size`
   (3D) or the cell width otherwise. *Measure on GPU* calibrates the analytic numbers.
6. *Run & monitor ▸ Start study*.
7. *Results*: Dice/HD95 per variant (mean ± sd over seeds), search epochs and time, and paired patient-level
   differences against the reference with 95 % bootstrap CIs (patients averaged over seeds first).
8. Optional, to compare with the original implementation: *Backend ▸ Engine: tensorflow*, *Check TF
   compatibility*, save under another name and run again; then *Results ▸ Compare with …* the other study folder
   ([tensorflow_backend.md](tensorflow_backend.md)).

## Feature maps inside a cell

The number of inner feature maps of a cell is `width_ratio × skip channels` (global `cell.width_ratio`, or per
skip `width_ratio` / `inner_channels`). `auto` reproduces the reference settings: 1/8 in 2D and 1.0 in 3D.
The output of a cell always has the width of the original concatenation, so the frozen decoder is unchanged.
Wider cells increase search memory roughly linearly (adapters) to quadratically (convolutions).

## Command line

```bash
iacstudio init <preset> study.yaml           # write a preset
iacstudio inspect study.yaml                 # skip connections of the configured backbone (JSON)
iacstudio estimate study.yaml [--probe]      # cost per stage; --probe measures on CUDA
iacstudio prepare study.yaml                 # preprocessing cache and split only
iacstudio run study.yaml --output DIR [--variants a,b] [--stages search,train,eval]
iacstudio summarize DIR                      # recompute summary.json
iacstudio doctor                             # environment report
```

## Using cells from the papers

Paste a genotype string from a paper or from the reference implementation into a `fixed` assignment,
e.g. `Genotype(normal=[('sep_conv_5x5', 0, 1), ...], normal_concat=range(2, 6))`, or use `file:/path/genotype.txt`.

## Reproducibility

To reproduce the published 2D results of IAC and IAC-Shapley, start from the preset `acdc_2d_nnunet_reproduction.yaml`; [reproduction.md](reproduction.md) lists its settings and the results.

Each run stores the full configuration, environment (package versions, GPU, git commit), every event and the
search trajectory. The patient-level split depends only on `split.seed`; search and training depend on
`runtime.seeds`. `runtime.deterministic: true` enables deterministic PyTorch kernels (slower).
