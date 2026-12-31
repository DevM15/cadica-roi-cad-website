# Paper 06 — Analysis of Deep Neural Networks for CAD Stenosis Detection (2021)

**Title**: Analysis of Deep Neural Networks for Detection of Coronary Artery Stenosis
**Authors**: Danilov et al. (Tomsk Polytechnic University; Kemerovo)
**Venue / ID**: Programming and Computer Software 47(3):153–160, 2021 — DOI 10.1134/S0361768821030038

## Objective

Analyze, train, and compare object-detection networks for localizing single focal and multivessel multifocal stenoses on raw coronarography.

## Data

- 100 patients (Research Institute for Complex Issues of Cardiovascular Diseases, Kemerovo).

## Models compared

- **SSD MobileNet V1**
- **Faster-RCNN ResNet-50 V1**
- **Faster-RCNN NASNet**

## Results

- **Faster-RCNN ResNet-50 V1**: highest accuracy, **mAP 0.92**.
- **Faster-RCNN NASNet**: lowest prediction time (~880 ms/image).
- **SSD MobileNet V1**: fastest (~23 fps).
- Training/prediction time proportional to model complexity.

## Relevance

- Baseline detection-model trade-off study; complements Paper 07.
