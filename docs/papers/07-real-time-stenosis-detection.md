# Paper 07 — Real-time Coronary Artery Stenosis Detection (2021)

**Title**: Real-time coronary artery stenosis detection based on modern neural networks
**Authors**: Danilov et al. (Tomsk Polytechnic University; Kemerovo; University of Leeds)
**Venue / ID**: Scientific Reports 11:7582, 2021 — DOI 10.1038/s41598-021-87174-2

## Objective

Confirm feasibility of **real-time** coronary artery stenosis detection using deep learning.

## Data

- Clinical angiography of 100 patients.

## Models (8 detectors)

| Model | mAP | F1 | Speed |
| --- | --- | --- | --- |
| Faster-RCNN Inception ResNet V2 | **0.95** | **0.96** | 3 fps (slowest) |
| RFCN ResNet-101 V2 | 0.94 | 0.96 | 10 fps |
| SSD MobileNet V2 | 0.83 | 0.80 | **38 fps** (fastest) |

## Key finding

- RFCN ResNet-101 V2 gives the best **accuracy-to-speed** balance (0.94 mAP at 10 fps).
- Confirms real-time support is feasible; recommends selecting model per clinical urgency.

## Relevance

- Core real-time speed/accuracy trade-off reference (see `rules/methodology-rules.md`).
