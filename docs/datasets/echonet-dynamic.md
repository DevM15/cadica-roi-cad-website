# EchoNet-Dynamic Dataset

- **Path**: `Dataset/Segementation/Echonet Dynamic`.
- **Modality**: Echocardiography (apical 4-chamber videos).
- **Task**: Ejection fraction (EF) regression and left-ventricle segmentation.
- **Size**: ~10,000 echocardiogram videos (112×112, 50 fps).

## Contents

- `Videos/` — video files.
- `FileList.csv` — per-video metadata: `FileName, EF, ESV, EDV, FrameHeight, FrameWidth, FPS, NumberOfFrames, Split`.
- `VolumeTracings.csv` — expert LV tracings (for segmentation supervision).

## Use cases

- EF regression, end-systolic/end-diastolic volume estimation, and LV segmentation benchmarks.
