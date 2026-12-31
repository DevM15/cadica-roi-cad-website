# Paper 05 — CAD Classification with Different Lesion Degree Ranges (2024)

**Title**: Coronary Artery Disease Classification With Different Lesion Degree Ranges Based on Deep Learning
**Authors**: Jiménez-Partinen et al. (University of Málaga)
**Venue / ID**: IEEE Access, 2024 — DOI 10.1109/ACCESS.2024.3401465

## Objective

Analyze how binary ICA classification performance is affected by the lesion-degree ranges included in the positive class.

## Method

- Annotated ICA dataset with ground truth, lesion location, and **7 severity degrees (0–100%)**.
- Images split into "lesion" / "non-lesion" patches.
- Five CNNs: **DenseNet-201, MobileNet-V2, NasNet-Mobile, ResNet-18, ResNet-50**.
- Four experiment types, with/without data augmentation; metrics: F-measure, AUC.

## Results

- Best **F-measure 92.7%**, **AUC 98.1%**.
- Performance drops ~**15%** when patches with <99% lesions are present — lesion degree strongly affects classification.

## Relevance

- Demonstrates the sensitivity of CAD classifiers to lesion severity; informs evaluation design.
