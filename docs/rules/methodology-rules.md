# ML / DL Methodology Rules

Conventions and empirical rules that recur across the 17 papers.

## Task taxonomy

| Task | Output | Example papers |
| --- | --- | --- |
| Classification | lesion / non-lesion, vessel type | 05, 08, 10, 11 |
| Object detection | bounding boxes for stenosis/lesion | 06, 07 |
| Segmentation | pixel-wise vessel / stenosis / calcification mask | 03, 04, 13, 16 |
| Regression | stenosis %, FFR/iFR, ejection fraction | 09, 12, 17 |
| Video analysis | cine-loop classification, temporal modeling | 08, 09, 10, 12 |

## Architectures by task

- **Classification backbones**: DenseNet-201, MobileNet-V2, NasNet-Mobile, ResNet-18/50/101, Inception-v3, Swin Transformer.
- **Object detection**: SSD (MobileNet), Faster-RCNN (ResNet-50 / NASNet / Inception-ResNet-V2), RFCN (ResNet-101).
- **Segmentation**: U-Net, UNet3+, DeepLabv3+ (with Swin Transformer backbone, attention, dilated convolution).
- **Video / spatio-temporal**: CNN + LSTM, 3D CNN + self-attention, Swin3D.

## Evaluation metrics

- **Segmentation**: Dice similarity coefficient, IoU / IoM (intersection over minimum).
- **Detection**: mean Average Precision (mAP), precision, recall, F1-score.
- **Classification**: accuracy, sensitivity, specificity, F-measure, AUC / ROC-AUC.
- **Regression**: Mean Absolute Error (MAE), Mean Squared Error (MSE), R².

## Real-time constraints

- Real-time CAD detection requires **7.5–15 fps** (0.07–0.13 s/frame).
- Speed/accuracy trade-off: lightweight models (SSD MobileNet) reach ~23–38 fps with lower mAP; heavy models (Faster-RCNN) reach higher mAP (~0.92–0.95) at ~3 fps.
- Elective (stable) patients allow heavy, accurate models; urgent (ad-hoc PCI) patients require fast inference.

## Data & training rules

- **Public, annotated data is the bottleneck** — most prior work used private datasets, hindering reproducibility (the main motivation behind CADICA and ARCADE).
- Data augmentation materially improves classification F-measure and AUC.
- **Class imbalance / lesion degree** heavily affects performance; report performance per lesion-degree range.
- **Redundancy training** (repeating hard frames) improves stenosis classification.
- **External testing** against QCA/FFR (not just visual assessment) is important for clinical credibility.
