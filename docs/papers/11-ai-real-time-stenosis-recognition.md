# Paper 11 — AI Real-Time Stenosis Recognition & Quantification (2025)

**Title**: Artificial Intelligence Powered Real-Time Coronary Stenosis Recognition and Quantification in Angiography
**Authors**: Tang et al. (Chi Mei Medical Center, Taiwan)
**Venue / ID**: Journal of Imaging Informatics in Medicine, 2025 — DOI 10.1007/s10278-025-01578-4

## Objective

Real-time deep-learning system for automated detection and quantification of stenotic lesions.

## Method — five-stage system

1. Vessel type classification.
2. Keyframe selection.
3. Lesion detection.
4. Vessel segmentation.
5. Quantitative coronary angiography (QCA) + post-processing → report (vessel type, stenosis severity, lesion width/length/location).

## Data

- 2,651 diagnostic images from 502 patients (2 hospitals, 2015–2022).

## Results

- Vessel classification: internal **96.33%** / external **94.19%**.
- Keyframe selection: internal **98.29%** / external **93.27%**.
- Lesion detection: recall/precision **0.93/0.89** internal, **0.92/0.76** external.
- Segmentation & QCA accuracy >0.92 in both cohorts.
- Full system identifies lesions within 2 min; >80% clinical satisfaction.

## Relevance

- Complete clinical pipeline (detection → QCA report) with strong external performance.
