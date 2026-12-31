# Paper 13 — CASBloDaM (2025)

**Title**: A novel deep learning pipeline for coronary artery analysis in X-ray angiography
**Authors**: Padariya et al. (SPAN Inspection Systems; Nirma University)
**Venue / ID**: Engineering Applications of Artificial Intelligence 161:112217, 2025

## Objective

End-to-end **C**oronary **A**rtery **S**egmentation, **Blo**ckage **D**etection, and **M**easurement (CASBloDaM) from X-ray angiography.

## Method

- **UNet3+** for artery segmentation (trained on a new private dataset of 214 images with manual pixel annotation).
- Image-processing steps for catheter detection, sub-artery removal, blockage detection, and measurement.

## Results

- Segmentation: **Dice 0.989**, accuracy 0.985, specificity 0.913, sensitivity 0.847.
- Catheter detection / sub-artery removal / blockage detection accuracy: 0.853 / 0.882 / 0.725.
- Blockage % estimation: MSE 28.66, R² 0.81; location: MSE 69.91, R² 0.99.

## Relevance

- Integrated segmentation + blockage quantification pipeline with high segmentation accuracy.
