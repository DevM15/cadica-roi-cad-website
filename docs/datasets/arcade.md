# ARCADE Dataset

**Source paper**: Paper 02 — "Dataset for automatic Region-based Coronary Artery Disease Diagnostics Using X-Ray angiography Images" (Popov et al., 2024). Hosted under the MICCAI 2023 ARCADE challenge.

- **Modality**: X-ray coronary angiography (XCA) images.
- **Size**: 2 tasks × 1500 expert-labeled images (largest open expert-labeled XCA collection at publication).
- **Tasks**:
  1. **Coronary vessel classification** (`syntax/`) — segment the coronary tree into **25 regions** based on SYNTAX score methodology.
  2. **Stenosis detection** (`stenosis/`) — segment regions containing atherosclerotic plaques.

## Directory layout

```
arcade/
  stenosis/          # stenosis (plaque) segmentation task
    train/  val/  test/    each with images/ and annotations/
  syntax/            # vessel region (SYNTAX) segmentation task
    train/  val/  test/
```

## Use cases

- Benchmark automated CAD diagnosis and risk assessment.
- Compare stenosis-detection and vessel-classification algorithms (used by Papers 03 and 04).
