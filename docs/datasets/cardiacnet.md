# CardiacNet (PAH, ASD) Dataset

- **Path**: `Dataset/Segementation/CardiacNet (PAH , ASD)`.
- **Modality**: Cardiac MRI (3D).
- **Task**: Classification of congenital/acquired cardiac conditions.

## Contents

```
CardiacNet (PAH , ASD)/
  CardiacNet-ASD/
    ASD/          # images + labels (NNN_image.nii.gz / NNN_label.nii.gz)
    Non-ASD/
  CardiacNet-PAH/
    PAH/
    Non-PAH/
```

- **ASD** = atrial septal defect; **PAH** = pulmonary arterial hypertension.
- Each case is stored as paired `image` + `label` NIfTI volumes.

## Use cases

- Binary classification of ASD and PAH from cardiac MRI.
