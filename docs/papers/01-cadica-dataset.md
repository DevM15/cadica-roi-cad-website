# Paper 01 — CADICA (2024)

**Title**: CADICA: a new dataset for coronary artery disease detection by using invasive coronary angiography
**Authors**: Jiménez-Partinen et al. (University of Málaga, Spain)
**Venue / ID**: arXiv:2402.00570 [eess.IV], 2024

## Objective

Introduce **CADICA**, an open annotated invasive coronary angiography (ICA) dataset to enable CAD lesion classification, addressing the lack of public, high-quality ICA datasets.

## Contributions

- New ICA dataset: patient videos + disease-related metadata + lesion bounding boxes.
- Baseline deep-learning classification methods to validate the dataset.
- Resources for algorithm testing, regularly revised/expanded.

## Dataset

- 42 patients; ICA videos with keyframes, lesion/non-lesion ground truth (see `datasets/cadica.md`).

## Method

Baseline CNN classifiers for lesion presence; evaluates known architectures for ICA lesion classification.

## Relevance

- Foundational dataset for ICA-based CAD detection in this project.
