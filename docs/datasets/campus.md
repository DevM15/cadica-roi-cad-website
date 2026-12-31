# CAMUS (Campus) Dataset

- **Path**: `Dataset/Segementation/Campus`.
- **Modality**: 2D echocardiography.
- **Task**: Segmentation of left ventricle (LV) / left atrium (LA) for ejection-fraction estimation.
- **Size**: 500 patients (per the CAMUS dataset described in Leclerc et al., IEEE TMI 2019).

## Contents

- `database_nifti/` — NIfTI imaging data.
- `database_split/` — official train/validation/test splits:
  - `information.txt` — notes the split matches Leclerc et al. (IEEE TMI 38(9):2198–2210, 2019) with minor corrections.
  - `subgroup_training.txt` / `subgroup_validation.txt` / `subgroup_testing.txt` — patient ID lists.
  - `LICENSE_TERMS.md` — license terms.
- `jupyter/` — helper notebook `script_camus_ef.ipynb` + license terms.

## Use cases

- Echocardiographic LV/LA segmentation and ejection-fraction regression benchmarks.
