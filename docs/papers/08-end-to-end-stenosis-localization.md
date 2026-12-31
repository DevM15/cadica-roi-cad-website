# Paper 08 — End-to-End Stenosis Classification & Localization (2023)

**Title**: Deep learning-based end-to-end automated stenosis classification and localization on catheter coronary angiography
**Authors**: Cong et al. (Johns Hopkins University)
**Venue / ID**: Frontiers in Cardiovascular Medicine 10:944135, 2023 — DOI 10.3389/fcvm.2023.944135

## Objective

End-to-end workflow separating normal/mild stenosis from higher-severity stenosis, and localizing the stenosis.

## Method

1. **Candidate frame selection**: CNN + LSTM from CAG videograms.
2. **Stenosis classification**: Inception-v3, 2 or 3 categories (<25%, >25%, total occlusion), with/without redundancy training.
3. **Stenosis localization**: class activation map (CAM) and anchor-based feature pyramid network (FPN).

## Data

- 13,744 frames from 230 studies (classification); 690 images with >25% stenosis (localization).

## Results

- Per-patient: accuracy **0.85**, sensitivity **0.96**, AUC **0.86**.
- Redundancy training improved classification; anchor-based FPN better for localization.

## Relevance

- Reference end-to-end pipeline combining frame selection, classification, and localization.
