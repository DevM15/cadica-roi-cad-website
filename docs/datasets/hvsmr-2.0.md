# HVSMR-2.0 Dataset

- **Path**: `Dataset/Segementation/HVSMR-2.0`.
- **Modality**: Cardiac MRI (whole-heart / cardiovascular).
- **Task**: Segmentation of the heart and great vessels in congenital heart disease.
- **Size**: 60 volumes (patients 0–59).

## Contents

- `orig/` — original volumes, each with three files:
  - `patN_orig.nii.gz` — image.
  - `patN_orig_seg.nii.gz` — segmentation label.
  - `patN_orig_seg_endpoints.nii.gz` — vessel endpoints.
- `hvsmr_clinical.csv` — clinical metadata (`Pat, Age, Category, ...` with categorical columns such as VSD, ASD, DORV, TGA, Fontan, etc.).
- `__MACOSX/` — macOS resource-fork artifacts (safe to ignore).

## Use cases

- Whole-heart and great-vessel segmentation for congenital heart disease.
