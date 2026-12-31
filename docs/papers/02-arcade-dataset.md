# Paper 02 — ARCADE Dataset (2024)

**Title**: Dataset for automatic Region-based Coronary Artery Disease Diagnostics Using X-Ray angiography Images
**Authors**: Popov et al. (MBZUAI; Research Institute of Cardiology, Kazakhstan)
**Venue / ID**: Scientific Data 11:20, 2024 — DOI 10.1038/s41597-023-02871-z

## Objective

Provide the **ARCADE** benchmark dataset for automated CAD diagnosis from X-ray coronary angiography (XCA), under the MICCAI 2023 challenge.

## Tasks

1. **Coronary vessel classification** — 1500 images with 25 SYNTAX-based regions.
2. **Stenosis detection** — 1500 images with annotated atherosclerotic plaques.

## Key points

- Largest expert-labeled open XCA collection at publication.
- Enables objective comparison of stenosis-detection and vessel-classification methods.

## Relevance

- Core benchmark for Papers 03 (StenUNet) and 04 (SFAG-DeepLabv3+); local copy in `Dataset/Angiograph/arcade`.
