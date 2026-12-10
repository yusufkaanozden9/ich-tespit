# Intracranial Hemorrhage Detection on Head CT

Detects bleeding inside the skull on head CT scans and classifies it into the 5 clinical subtypes
(epidural, intraparenchymal, intraventricular, subarachnoid, subdural), trained on the
**RSNA 2019 Intracranial Hemorrhage** dataset: ~752k slices, 21,744 scans and 18,938 patients, labeled by radiologists.

Built end-to-end for **free Google Colab** (T4 GPU, ~78 GB disk, sessions that disconnect), with a
144 GB source dataset that does not fit on the machine.

> Research / portfolio project. **Not a medical device.**

## Pipeline

```
images.tar (144 GB, 16-bit PNG, HF)          streamed over HTTP, never stored
        │  sort slices · raw → Hounsfield units · head crop (one box per scan)
        │  3 CT windows: brain (40/80) · subdural (80/200) · bone (600/2800) · 384 px JPEG
        ▼
~29 GB of shards in a private HF dataset     resumable via byte offsets after a disconnect
        │
        ▼
Stage 1 — 2.5D slice CNN                     EfficientNetV2-S, 9-channel input =
        │                                    3 neighbouring slices × 3 windows → 6 sigmoid outputs
        ▼  per-slice embeddings + logits
Stage 2 — bidirectional GRU over the scan    refines each slice's prediction using the whole series
        ▼
per-slice probabilities · scan-level result · Grad-CAM heatmaps · Gradio demo
```

## Design decisions

| Decision | Why |
|---|---|
| **Patient-level split** (70/15/15 by hashed patient ID) | Slices of one patient are highly correlated. Splitting by slice would leak them into validation and inflate scores. |
| **Stage 2 trained on the validation split** | Stage 1's outputs on its own training slices are overconfident. Training the GRU on them would teach it to trust stage 1 too much. The test split is used once, at the end. |
| **Hounsfield units + 3 windows** | CT intensities are physical. Radiologists read with several windows, and blood shows best in the brain/subdural windows, fractures in the bone window. |
| **One crop box per scan** | Neighbouring slices stay pixel-aligned, so they can be stacked as channels. |
| **Balanced epochs** (all positives + 1.5× random negatives) | 86% of slices are negative. Sampling negatives freshly each epoch speeds training without discarding data. |
| **384 px after a head crop** | The head covers ~400-420 px of the 512 px scan, so 384 px is close to native. It keeps thin subdural and small subarachnoid bleeds visible, at ~45% of the compute and storage of 512 px. |
| **GPU augmentation** | Colab has 2 CPU cores, so flips, rotations and scaling run on the GPU as one batched affine transform. |
| **Metric-weighted loss** | Matches the competition's weighted log loss ("any" weighted ×2). |
| **Everything resumable** | Preprocessing resumes from a byte offset (HTTP Range). Training checkpoints model, optimizer, EMA, scaler and position inside the epoch every 15 min. |

## Results

Test split: 15% of patients, never used for training or model selection.

Test set: 111,156 slices, 3,201 scans, 1,267 of them with hemorrhage.

| | weighted log loss ↓ | AUC any | AUC EDH | AUC IPH | AUC IVH | AUC SAH | AUC SDH | scan-level AUC any |
|---|---|---|---|---|---|---|---|---|
| Stage 1 (2.5D CNN) | 0.0738 | 0.983 | 0.970 | 0.990 | 0.996 | 0.974 | 0.974 | 0.983 |
| Stage 1 + 2 (BiGRU) | **0.0595** | 0.986 | 0.973 | 0.991 | 0.996 | 0.979 | 0.979 | 0.983 |

What these numbers hide, and the next steps (see [`docs/plans`](docs/plans)):
- **Epidural is the weak class.** Its slice-level average precision is 0.27, despite an AUC of 0.97, because only 0.4% of slices are epidural. The model often reads epidural as subdural. Both bleeds lie against the skull.
- **Stage 1 overfits after epoch 2.** Validation log loss rises from 0.080 to 0.097 by epoch 8. The best checkpoint is used, but a shorter, more regularized run should do better.
- **Fixed thresholds are too strict for multi-label output.** At 0.5, the model predicts 1.08 subtypes per bleeding slice against 1.37 true. Thresholds tuned per class on held-out data are the next step.
- Stage 2 is well calibrated (ECE 0.006 for "any"). Stage 1 over-predicts because of balanced sampling.

## Run it (Colab)

| Notebook | Runtime | What it does |
|---|---|---|
| `01_preprocess` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yusufkaanozden9/ich-tespit/blob/main/notebooks/01_preprocess.ipynb) | CPU | stream + preprocess + upload shards to your private HF dataset (once, a few hours) |
| `02_train_stage1` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yusufkaanozden9/ich-tespit/blob/main/notebooks/02_train_stage1.ipynb) | T4 GPU | train the slice CNN (resumable) |
| `03_stage2_eval_demo` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yusufkaanozden9/ich-tespit/blob/main/notebooks/03_stage2_eval_demo.ipynb) | T4 GPU | features → BiGRU → test report → Grad-CAM → model upload + Gradio demo (in Colab) |

You need a Hugging Face account and a write token stored in Colab Secrets as `HF_TOKEN`.
A step-by-step guide in Turkish is in [`docs/COLAB_REHBERI.md`](docs/COLAB_REHBERI.md).

## Code

```
ich/
  windowing.py   HU conversion, CT windows, head crop (shared by training and the demo)
  preprocess.py  streaming, resumable preprocessing → tar shards → HF
  meta.py        labels, slice order, patient-level split
  dataset.py     2.5D slice dataset, balanced epoch sampler, series dataset for stage 2
  augment.py     batched GPU augmentation
  model.py       SliceModel (timm backbone), SeqModel (BiGRU), weighted BCE
  train_slice.py stage 1 training (AMP, EMA, cosine LR, mid-epoch resume)
  extract.py     per-slice embeddings + logits
  train_seq.py   stage 2 training + final test report
  inference.py   DICOM loading, prediction, Grad-CAM
app/app.py       Gradio demo (run from notebook 3; ICH_SHARE=1 gives a public link)
tests/           pytest suite (synthetic CT, DICOM, resume and end-to-end checks)
```

`pytest -q` runs the whole suite on CPU in seconds.

## Data & license

Data: RSNA Intracranial Hemorrhage Detection (Kaggle, 2019), via the 16-bit PNG conversion
[`ianpan/rsna-intracranial-hemorrhage-16bit-png`](https://huggingface.co/datasets/ianpan/rsna-intracranial-hemorrhage-16bit-png) (MIT).
Respect the original RSNA data terms. Preprocessed data and model weights are kept in private repositories by default.
Code: MIT.
