# CADICA Dataset

**Source paper**: Paper 01 — "CADICA: a new dataset for coronary artery disease detection by using invasive coronary angiography" (Jiménez-Partinen et al., 2024).

- **Modality**: Invasive coronary angiography (ICA) — patient videos.
- **Size**: 42 patients.
- **Task**: CAD lesion detection/classification.
- **License / origin**: Open access; University of Málaga + Hospital Universitario Virgen de la Victoria, Spain.

## Contents

- `metadata.xlsx` — clinical metadata for each patient.
- `nonselectedVideos/` and `selectedVideos/` — videos grouped by patient (`pX`) and video (`vY`).
- Per patient `pX`:
  - `lesionVideos.txt` — video IDs containing at least one labeled lesion.
  - `nonlesionVideos.txt` — video IDs with no visible lesions.
- Per video `vY`:
  - `input/` — one PNG per frame.
  - `pX_vY_selectedFrames.txt` — keyframe IDs selected by the medical team.
  - `groundtruth/` — lesion annotations (present only when lesions exist):
    - `pX_vY_000ZZ.txt` — bounding boxes `[x, y, w, h]` + category per keyframe.
    - `pX_vY_groundTruthTable.mat` — ground-truth table for the video.

## Use cases

- Train clinical skills in angiographic CAD severity assessment.
- Build/validate computer-aided diagnosis (CAD detection) systems.
- Benchmark lesion classification methods.
