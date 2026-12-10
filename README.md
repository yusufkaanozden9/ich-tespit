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

Test split: 15% of patients (111,156 slices, 3,201 scans, 1,267 with hemorrhage). It was never used for training,
for model selection or for tuning thresholds. Reported model: stage 1 **v2**, chosen over v1 on the validation split
(see below). Brackets: 95% patient-level bootstrap intervals.

| | weighted log loss ↓ | AUC any | AUC EDH | AUC IPH | AUC IVH | AUC SAH | AUC SDH | scan-level AUC any |
|---|---|---|---|---|---|---|---|---|
| Stage 1 (2.5D CNN) | 0.0714 | 0.983 | 0.965 | 0.990 | 0.996 | 0.974 | 0.974 | 0.980 |
| Stage 1 + 2 (BiGRU) | **0.0597** | 0.986 | 0.964 | 0.991 | 0.997 | 0.980 | 0.980 | 0.981 |

Decisions use one threshold per class, tuned for best F1 on a held-out part of validation. A second "high
sensitivity" operating point (any ≥ 0.95, subtypes ≥ 0.80) is used by the demo for screening.

| Stage 1 + 2, per slice | AP | F1 | sensitivity | specificity |
|---|---|---|---|---|
| any | 0.934 [0.925-0.941] | 0.853 | 0.892 | 0.969 |
| epidural | 0.246 [0.126-0.373] | 0.241 | 0.354 | 0.993 |
| intraparenchymal | 0.899 [0.883-0.913] | 0.826 | 0.818 | 0.993 |
| intraventricular | 0.936 [0.922-0.947] | 0.866 | 0.858 | 0.996 |
| subarachnoid | 0.778 [0.746-0.809] | 0.689 | 0.754 | 0.980 |
| subdural | 0.821 [0.794-0.846] | 0.743 | 0.804 | 0.977 |

**Epidural is the weak class.** AUC 0.96 looks good, but AP is 0.25: only 0.4% of slices are epidural, and 54% of
epidural slices are also called subdural. Both bleeds lie against the skull. The heatmap check below suggests why.

## External validation: CQ500

[CQ500](http://headctstudy.qure.ai/) is 491 head CTs from hospitals in New Delhi (Chilamkurthy et al., *Lancet* 2018).
It comes from a different country, with different scanners and protocols, and the model never saw any of it.
Each scan was read by 3 radiologists, and the majority vote is the label. One series per scan is used: soft-tissue
kernel, slice thickness closest to 5 mm. The thresholds are the RSNA ones, **not re-tuned on CQ500**.
489 of 491 scans were evaluated: one archive is corrupt on the server, and one scan has no usable axial series.

| scan level (stage 1 + 2) | positive scans | AUC [95% CI] | RSNA test scan AUC | sensitivity / specificity (F1 thresholds) |
|---|---|---|---|---|
| any | 205 | 0.960 [0.941-0.976] | 0.981 | 0.937 / 0.835 |
| epidural | 13 | 0.992 [0.983-0.998] | 0.944 | 0.692 / 0.985 |
| intraparenchymal | 134 | 0.955 [0.927-0.975] | 0.980 | 0.784 / 0.963 |
| intraventricular | 28 | 0.992 [0.985-0.997] | 0.991 | 0.929 / 0.963 |
| subarachnoid | 60 | 0.969 [0.935-0.989] | 0.961 | 0.950 / 0.893 |
| subdural | 53 | 0.967 [0.948-0.984] | 0.961 | 0.868 / 0.940 |

- **The model transfers well.** Bleed-vs-no-bleed AUC drops from 0.981 to 0.960. For reference, the CQ500 paper reported 0.94 for its own model, which was trained on ~300k head CTs from Indian hospitals. Training data and protocol differ, so this is context, not a head-to-head comparison.
- **The thresholds transfer less well.** At the RSNA F1 threshold, "any" keeps 94% sensitivity, but specificity is 0.84: the model finds more false bleeds on these scanners. A site would need to re-check its operating point. That is normal for a medical model and is why the thresholds live in a separate file.
- **Epidural looks excellent here (AUC 0.99), but with only 13 positive scans.** Scan-level detection of an epidural is easier than slice-level labelling, and the AP interval is wide (0.60-0.94).
- **Shortcut check: does a type's score react to skull fractures in scans without that bleed?**

  | score | AUC for fracture, scans without this type (n fractures) | scans with no bleed at all (n = 4) |
  |---|---|---|
  | epidural | **0.82** (23) | **0.91** |
  | subdural | 0.80 (24) | 0.81 |
  | intraparenchymal | 0.78 (12) | 0.79 |
  | subarachnoid | 0.74 (25) | 0.73 |
  | intraventricular | 0.61 (33) | 0.66 |

  Every type's score rises with a fracture, not only the epidural one. So the model reacts to trauma in general. Possible
  reasons: real trauma signs, or small bleeds the readers did not label. Epidural reacts the most, but only slightly
  more than subdural, and only 4 fractures occur in scans with no bleed. This supports the heatmap finding without
  proving it. The heatmaps remain the main evidence for the epidural shortcut, and the v3 experiment (training with
  the outside of the skull blanked) tests it directly.

## What went wrong, and what I changed

| Finding (v1) | Fix | Effect |
|---|---|---|
| A threshold of 0.5 on every class predicted 1.08 subtypes per bleeding slice (true: 1.37). All subtypes were found in only 47% of multi-bleed slices. | Per-class thresholds tuned on held-out validation data, plus the hierarchy rule `p(any) ≥ max p(subtype)`. | 1.31 subtypes predicted; all subtypes found in 60% of multi-bleed slices. Epidural sensitivity 0.13 → 0.35. |
| Stage 1 overfit after epoch 2: validation loss 0.080 → 0.097 by epoch 8, and epidural AUC fell from 0.956 to 0.893. | v2: 4-epoch cosine schedule, stochastic depth 0.2, epidural slices shown 3× per epoch, more negatives per epoch. | Stage-1 validation loss 0.0802 → 0.0779, test 0.0738 → 0.0714. The final two-stage result did not change (0.0595 vs 0.0597): stage 2 had already corrected most of it. Oversampling did **not** help epidural. |
| Stage 1 over-predicts (balanced sampling shifts its prior). | Calibration step on held-out data (Platt scaling, kept only if it helps). Prior-shift correction checked. | Stage 2 is already well calibrated, so calibration is switched off for it (`calibration: none`). |
| The demo fed DICOM images with the window channels in the opposite order from training. | `Predictor.model_inputs()` and a regression test. | The demo now sees exactly what the model was trained on. |
| Loading stage-1 features re-read the whole file for every scan (quadratic), which stalled the evaluation on Google Drive. | Each array is read once. | Seconds instead of a stall. |

## Are the heatmaps faithful?

Grad-CAM pictures are easy to over-read, so I measured them instead. For 397 test slices (up to 80 per subtype),
each true subtype's Grad-CAM (last layer) was split into three regions found from Hounsfield units: inside the skull,
bone, and outside the skull. Each region's share of the heat is divided by its share of the image area.
This ratio is the **lift**: 1 is what a flat, uninformative map would get.

| | n | heat inside skull | lift inside | lift outside |
|---|---|---|---|---|
| intraparenchymal | 103 | 85% | **3.1** | 0.11 |
| intraventricular | 81 | 93% | **3.2** | 0.06 |
| subarachnoid | 96 | 77% | **2.9** | 0.20 |
| subdural | 91 | 64% | **2.3** | 0.33 (bone 1.5) |
| epidural | 52 | 15% | **0.56** | **1.11** |

- For four subtypes the maps clearly favour the inside of the skull. Subdural maps also favour the bone edge, which is where a subdural lies.
- **Epidural maps favour the area outside the skull.** Coarse resolution does not explain this, because subdural bleeds sit in the same place and their maps stay inside. A likely explanation: epidural bleeds follow trauma, and scalp swelling outside the skull is a strong correlated sign. The model seems to use it as a shortcut. This matches the weak epidural AP and the epidural → subdural confusion.
- **Sanity checks.**
  - Re-initialising the last two backbone stages changes the maps completely (Spearman 0.07), so they depend on what was learned (Adebayo et al., 2018).
  - For slices with two subtypes, the per-type maps differ (Spearman 0.35).
- Mid-layer maps (stride 16) were near-flat for every subtype (lift 1.2-1.6), so they are not useful for this check.

This is a heuristic test. The region masks come from thresholds, and heat is not proof of reasoning. It still turned a
pretty picture into a number, and it found a problem that the AUC hides.

## Run it (Colab)

| Notebook | Runtime | What it does |
|---|---|---|
| `01_preprocess` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yusufkaanozden9/ich-tespit/blob/main/notebooks/01_preprocess.ipynb) | CPU | stream + preprocess + upload shards to your private HF dataset (once, a few hours) |
| `02_train_stage1` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yusufkaanozden9/ich-tespit/blob/main/notebooks/02_train_stage1.ipynb) | T4 GPU | train the slice CNN (resumable) |
| `03_stage2_eval_demo` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yusufkaanozden9/ich-tespit/blob/main/notebooks/03_stage2_eval_demo.ipynb) | T4 GPU | features → BiGRU → test report → Grad-CAM → model upload + Gradio demo (in Colab) |
| `04_cq500_external` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yusufkaanozden9/ich-tespit/blob/main/notebooks/04_cq500_external.ipynb) | T4 GPU | external validation on CQ500 (491 scans from India, streamed one scan at a time) |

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
  model.py       SliceModel (timm backbone), SeqModel (BiGRU), weighted BCE / asymmetric loss
  train_slice.py stage 1 training (AMP, EMA, cosine LR, mid-epoch resume)
  extract.py     per-slice embeddings + logits
  train_seq.py   stage 2 training (or --eval-only), thresholds, calibration, final test report
  decision.py    per-class thresholds, operating points, hierarchy rule
  calibration.py reliability, ECE, prior shift, cross-fitted Platt scaling
  report.py      full test report with patient-level bootstrap intervals
  cq500.py       external validation on CQ500: series choice, resumable run, scan-level report
  xai.py         Grad-CAM faithfulness checks (region lift, randomization test) + example grid
  inference.py   DICOM loading, prediction, Grad-CAM / HiResCAM
app/app.py       Gradio demo (run from notebook 3; ICH_SHARE=1 gives a public link)
tests/           pytest suite (synthetic CT, DICOM, resume and end-to-end checks)
```

`pytest -q` runs the whole suite on CPU in seconds.

## Data & license

Data: RSNA Intracranial Hemorrhage Detection (Kaggle, 2019), via the 16-bit PNG conversion
[`ianpan/rsna-intracranial-hemorrhage-16bit-png`](https://huggingface.co/datasets/ianpan/rsna-intracranial-hemorrhage-16bit-png) (MIT).
Respect the original RSNA data terms. Preprocessed data and model weights are kept in private repositories by default.
Code: MIT.
