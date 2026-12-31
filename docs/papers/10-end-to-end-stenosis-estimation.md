# Paper 10 — Automated Stenosis Estimation (2025)

**Title**: Automated stenosis estimation of coronary angiographies using end-to-end learning
**Authors**: Eschen et al. (University of Copenhagen; Rigshospitalet)
**Venue / ID**: Int J Cardiovascular Imaging 41:441–452, 2025 — DOI 10.1007/s10554-025-03324-x

## Objective

Estimate coronary stenosis directly from cine loops (videos), predicting significant stenosis (diameter stenosis >70%).

## Method

- Model 1: classify cine loops into **LCA / RCA / other** (manual annotation).
- Auto-curate pre-revascularization cine loops.
- Separate LCA and RCA models estimate stenosis.

## Data

- 19,414 patients / 332,582 cine loops (development 13,480; internal test 5,056; external 608).

## Results

- Internal ROC-AUC **0.903**.
- External (vs visual, 3D-QCA, FFR≤0.80): **0.833 / 0.798 / 0.780**.
- Includes all 16 segments, no revascularized-patient exclusion, externally tested, simpler (fewer steps).

## Relevance

- Large-cohort end-to-end stenosis estimation with external validation against QCA/FFR.
