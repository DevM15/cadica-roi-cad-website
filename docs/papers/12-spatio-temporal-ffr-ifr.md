# Paper 12 — Spatio-Temporal Attention for FFR/iFR (2024)

**Title**: Coronary Artery Stenosis Assessment in X-Ray Angiography Through Spatio-Temporal Attention for Non-Invasive FFR and iFR Estimation
**Authors**: Mineo, Proietto Salanitri et al. (University of Catania)
**Venue / ID**: BIOSTEC 2024, pp. 305–312 — DOI 10.5220/0012449200003657

## Objective

Non-invasively estimate **FFR** and **iFR** for moderate coronary stenosis from angiographic videos, without manual keyframe selection.

## Method

- 3D CNNs for local spatio-temporal features + self-attention for broad correlations.
- Two views per exam, no keyframe selection required.
- Multi-branch outputs supervise FFR and iFR (missing targets handled).
- Explainability strategy highlights attended video regions.

## Data

- 778 angiography exams from 389 patients.

## Results

- Predicts presence of clinically-significant stenosis and directly outputs FFR/iFR; outperforms competitors.

## Relevance

- Functional (FFR/iFR) assessment — extends beyond anatomical stenosis detection; thresholds FFR≤0.80, iFR≤0.89.
