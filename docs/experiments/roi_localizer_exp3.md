# ROI-CAD localizer experiment 3 — stronger FCOS, hard negatives & GT-matching evaluation

Date: 1 Jan 2027 · Colab Tesla T4 (free runtime, preempted twice) · torch 2.14.1+cu130 / torchvision 0.29.1

## Motivation

The previous FCOS localizer (exp1: 1,000 lesion frames, 2 epochs, 320 px; exp2: 2,672 lesion
frames, 4 epochs, 320 px) produced AI ROI boxes that only partially matched CADICA GT boxes:

| exp1 (old deployed model) | Val | Test |
|---|---:|---:|
| Proposal centre recall @ top-3 | 0.436 | 0.511 |
| Mean best IoU (proposal vs GT) | 0.225 | 0.252 |
| Gate frame ROC-AUC (max crop prob) | 0.556 | 0.722 |
| Teaching catalog 24 | — | 19/24 |

## Protocol (no leakage)

- CADICA patient-level split unchanged: train 4,411 frames / val 681 / test 1,034 (29 / 5 / 8 patients).
- Localizer trained **only on training patients**:
  - 2,672 lesion frames with GT boxes (supervised detection targets)
  - **1,739 non-lesion frames used as hard negatives** with empty targets (verified torchvision FCOS
    trains on empty target frames: classification/centerness/regression losses all finite)
- Model: FCOS ResNet50-FPN, COCO-pretrained backbone, **input 512×512** (was 320), batch 4, AdamW
  lr 1e-4 (cosine to 1e-5 over a 2-epoch schedule), AMP, gradient clipping 10.
- Augmentation: horizontal flip p=0.5 (boxes mirrored), brightness/contrast jitter p=0.7, gamma
  p=0.35, Gaussian noise p=0.2.
- Validation-only model selection: `centre_recall_top3 + mean_best_iou_top3` on val lesion frames;
  val non-lesion frames tracked for false-proposal counts. Test and the 24-frame teaching catalog are
  never used for training, selection, fusion or threshold tuning.
- The free T4 runtime was preempted twice. The salvaged checkpoint is **epoch 1 of the final run**
  (2-epoch cosine schedule, lr ended at 5.5e-5); an earlier run had reached epoch 2 (val recall@3
  0.659 / IoU 0.324) before preemption but its checkpoint was lost. All reported numbers are from
  the salvaged epoch-1 checkpoint, re-evaluated on a fresh runtime with eval-only data.
- Crop classifier: unchanged prior Swin-Tiny (`roi_gate_crop_best.pt`, oracle-crop test AUC 0.975).

## Results — localization (the original problem)

| Metric | Val | Test | Old deployed (exp1) val / test |
|---|---:|---:|---:|
| Proposal centre recall @ top-1 | 0.379 | 0.356 | 0.191 / 0.243 |
| Proposal centre recall @ top-3 | **0.637** | **0.652** | 0.436 / 0.511 |
| Proposal centre recall @ top-5 | 0.785 | 0.806 | — / — |
| Frame recall @ top-3 (≥1 GT centre inside top-3) | 0.755 | **0.806** | — / — |
| Mean best IoU @ top-3 | **0.306** | **0.333** | 0.225 / 0.252 |
| Mean best IoU @ top-5 | 0.384 | 0.406 | — / — |
| GT box IoU≥0.3 recall @ top-3 | 0.498 | **0.549** | — / — |
| GT box IoU≥0.5 recall @ top-3 | 0.308 | 0.340 | — / — |

Note: FCOS emits its configured 5 detections/frame (score threshold 0.02); non-lesion
false-proposal counts are therefore not discriminative on their own — specificity depends on the
detector score level and crop classifier.

## Results — gate with existing crop classifier + score fusion

Crop-probability features and detector scores were dumped for all val/test frames and a fixed family
of simple fusion rules was evaluated; the rule with **highest validation ROC-AUC** was selected
(detector score filter ≥ 0.50, then max crop probability among eligible proposals), and the threshold
was tuned on validation only (max balanced accuracy).

| Rule (selected on val) | Val AUC | Val video AUC | Test AUC | Test video AUC | Test acc | Test bal acc | Catalog@thr |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw max crop prob (old-style) | 0.443 | 0.428 | 0.716 | 0.784 | 0.385 | 0.556 | 14/24 |
| **detector filter ≥0.50 (selected)** | **0.625** | **0.674** | 0.678 | 0.729 | 0.580 | 0.649 | **18/24** |
| max detector score | 0.620 | 0.665 | 0.724 | 0.704 | 0.599 | 0.657 | 18/24 |
| max_crop_prob × max_det_score | 0.597 | 0.651 | 0.738 | 0.737 | 0.585 | 0.650 | 18/24 |
| weighted p×d^0.5 | 0.579 | 0.591 | 0.741 | 0.785 | 0.605 | 0.661 | 17/24 |

Selected rule details (threshold 0.9153): val accuracy 0.401 / bal acc 0.617; test precision 0.862,
recall 0.481, specificity 0.817. Comparison to old deployed model: test balanced accuracy 0.649 vs
0.647, video AUC 0.729 vs 0.740, catalog 18/24 vs 19/24, **localization substantially improved**.

## Teaching catalog (24 frames) GT vs AI ROI matching

- Lesion frames: **11/12** have at least one GT centre inside a top-3 AI ROI; **10/12** reach mean
  best IoU ≥ 0.3 (per-frame mean best IoU range 0.26–0.73 for 10/12; s02 low 0.13, s11 no overlap).
- Gate errors at selected rule: missed lesions s03/s06/s07/s08 (detector filter), false positives
  s18/s19 (old crop classifier scores non-lesion proposal crops 0.951/0.958).
- Old gate 19/24 vs new 18/24: the new detector finds more lesion-like structures on non-lesion frames
  too; the crop classifier was trained on random background crops, not detector proposals. Next step:
  hard-negative crop-classifier retrain using the new detector's training proposals.

## External ARCADE evaluation (no ARCADE labels used for training/tuning)

- Test split (300 images, 386 GT boxes): top-5 centre recall **0.148** (old 0.119); mean best IoU
  **0.0816** (old 0.0668); IoU≥0.3 recall 0.067.
- Val split (200 images, 406 GT boxes): top-5 centre recall 0.131; mean best IoU 0.0609.
- Improved over the old localizer but cross-dataset transfer remains weak.

## Artifacts

- `outputs/screening/checkpoints/localizer_fcos_exp3_best.pt` (129.6 MB state dict; load with
  `fcos_resnet50_fpn(weights=None, weights_backbone=None, min_size=512, max_size=512)`)
- `website/model/roi_localizer_fcos.pt` (deployed copy)
- `website/data/roi_gate_config.json` (input_size 512, detector_score_filter 0.50, threshold 0.9153,
  updated model-card metrics)
- `outputs/screening/reports/experiments_t4/roi_localizer_exp3_results.json` (full proposal/gate/catalog/ARCADE eval)
- `outputs/screening/reports/experiments_t4/roi_localizer_exp3_gate_fusion.json` (selected fusion metrics)
- `outputs/screening/reports/experiments_t4/arcade_localizer_exp3_results.json` (external eval)
- `scripts/evaluate_localizer_arcade.py` (updated to read checkpoint input size & use GPU when available)
- `website/backend/roi_gate.py` (detector-gated score, `passes_detector_filter` / `used_for_gate` flags)
