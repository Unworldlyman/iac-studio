# Reproducing the published 2D results

This page describes how IAC Studio reproduces the 2D nnU-Net results of IAC (IEEE Access 2026, Table 4) and
IAC-Shapley (Scientific Reports 2026, Table 1) on ACDC without data augmentation, and which settings of the published
TensorFlow code had to be identified for that. Run it with

```bash
iacstudio run src/iacstudio/presets/acdc_2d_nnunet_reproduction.yaml          # PyTorch
```

or with `backend.engine: tensorflow` in the same file for the bundled TensorFlow code (`docs/tensorflow_backend.md`).

## Protocol

| element | TensorFlow code (`63e4834`) | reproduction preset |
|---|---|---|
| patients and split | all patient folders of the data directory, TF generator split (SEED 1, 60/20/20) | patients 001-100, `split.source: tf_reference` (same algorithm; the 20 test patients) |
| training crops | fixed 128x128 crop around the foreground centroid, file order | `dataset.train_crop: fixed` |
| search data | two halves of the training volumes | `split.search_data: train_halves` (two halves of the training patients) |
| reference | Adam 1e-4, clipnorm 1.0, batch 256, best `val_loss` | same, 200 epochs |
| cell | `num_filters // 4` = **1/8** of the skip channels, a cell on all five skips | **`cell.width_ratio: 1`**, all five skips |
| search / cell-training batch | 128 / 256 | **32 / 64** |
| backbone in Stage III | frozen (`freeze_u_net=True`) | frozen (`train.freeze_backbone: true`) |

Width 1/8 is not described in the papers. With it, or with the large batches, the frozen cells stay below the
reference (table below). Width 1 with batches 128/256 does not fit a 24 GB GPU.

## Results

Dice difference to the reference, mean over three independent searches (seeds 1-3), 20 test patients, patient-level
paired bootstrap 95 % CI. Measured with the evaluation of the papers (128x128 crops centred on the ground truth,
slices averaged per patient); IAC Studio's own evaluation (whole volumes) gives lower absolute values for models
trained on fixed crops. TF = bundled TensorFlow code, PT = PyTorch.

| setting | TF: IAC | TF: IAC-Shapley | PT: IAC | PT: IAC-Shapley |
|---|---|---|---|---|
| frozen, width 1/8, batches 128/256 (code) | -0.104 | -0.127 | -0.101 | -0.072 |
| frozen, width 1, batches 64/128 | +0.011 | -0.027 | -0.004 | +0.000 |
| **frozen, width 1, batches 32/64 (preset)** | **+0.022** [0.014, 0.030] | +0.017 [0.010, 0.024] | **+0.014** [0.008, 0.021] | +0.006 [-0.000, 0.013] |
| published | +0.023 [0.007, 0.042] | +0.057 [0.040, 0.076] | | |

* IAC is reproduced with a frozen U-Net. IAC-Shapley improves over the reference with the TensorFlow code (+0.017)
  and less with PyTorch (+0.006, the interval reaches 0); both stay below its published gain (+0.057).
* The reference reaches 0.732 Dice (published: 0.693). A reference trained for 100 epochs scores the same, so the
  difference is not training length; with 20 test patients the standard error of the mean is about 0.017.

## Differences from the published evaluation

* The evaluation scripts of the papers accumulate per stored sample, so the published bootstrap intervals and
  Wilcoxon tests treat slices as independent. With 20 test patients a Wilcoxon p-value below 1.9e-6 is not
  attainable at patient level. IAC Studio tests at patient level.
* The evaluation crops are centred on the ground-truth foreground, so they use the label. IAC Studio evaluates the
  whole slices with a sliding window (`docs/porting_notes.md`, *Evaluation (2D)*).
