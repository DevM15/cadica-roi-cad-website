# Paper 04 — SFAG-DeepLabv3+ (2025)

**Title**: SFAG-DeepLabv3+: An automatic segmentation approach for coronary angiography images
**Authors**: Chen et al. (Harbin University of Science and Technology)
**Venue / ID**: Neurocomputing 650:130781, 2025

## Objective

Automated segmentation of coronary angiography images to overcome poor feature extraction/fusion of complex vascular topology.

## Method

- **Swin Transformer** to screen angiography images.
- **FSE** (Filtering Smoothing Equalization) image enhancement.
- Improved **DeepLabv3+** encoder-decoder:
  - **ADP** (Adaptive hybrid Dilated convolution + double Pooling) in encoder.
  - **GCSF** (Gaussian Context Spatial Fusion) between encoder and decoder.
  - Bicubic interpolation upsampling in decoder for vessel continuity.

## Results

- Dice **0.9156** on ARCADE; Dice **0.9249** on self-constructed CSH dataset.

## Relevance

- State-of-the-art coronary vessel segmentation on the ARCADE benchmark.
