# Paper 16 — Coronary Artery Calcification Identification (2025)

**Title**: A multi-model deep learning approach for the identification of coronary artery calcifications within 2D coronary angiography images
**Authors**: De Rose, Raggio et al. (University of Calabria; KIT)
**Venue / ID**: Int J Computer Assisted Radiology and Surgery 20:1273–1281, 2025 — DOI 10.1007/s11548-025-03382-5

## Objective

Assist clinicians in identifying **coronary artery calcification (CAC)** in 2D coronary angiography (2DCA).

## Method — three stages

1. **Classification** backbone (ResNet-18) to extract relevant features.
2. **U-Net decoder** (mirroring the ResNet-18 encoder) to identify CAC regions of interest (ROI).
3. Post-processing to refine the final ROI.

## Data

- 44 image acquisitions from 14 patients; leave-out cross-validation.

## Results

- Classification F1: **0.87** (0.77–0.94).
- CAC identification IoM: **0.64** (0.46–0.86).

## Relevance

- First clinical decision-support attempt for CAC identification in 2DCA; relevant to pre-intervention planning.
