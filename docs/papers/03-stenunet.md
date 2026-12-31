# Paper 03 — StenUNet (2023)

**Title**: StenUNet: Automatic Stenosis Detection from X-ray Coronary Angiography
**Authors**: Lin, Liu, Katsaggelos, Kline (Northwestern University)
**Venue / ID**: arXiv:2310.14961, 2023

## Objective

Pixel-wise stenosis localization from single-frame X-ray coronary angiography, for the ARCADE challenge.

## Method

- 2D **U-Net**-based model for pixel-wise stenosis segmentation (no multi-frame temporal info available).
- Small, computationally efficient pipeline suitable for edge deployment.

## Results

- **F1 = 0.5348** on the ARCADE test set (3rd place; 0.0005 below 2nd).

## Contributions

- Pixel-wise (rather than bounding-box / CAM) stenosis localization for precise extent estimation.
- Highlights limitation of prior multi-stage / bounding-box methods (error propagation, imprecise localization).

## Relevance

- Reference stenosis-detection baseline on ARCADE.
