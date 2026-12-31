# Paper 17 — Future Myocardial Infarction Prediction (2023)

**Title**: Deep learning-based prediction of future myocardial infarction using invasive coronary angiography: a feasibility study
**Authors**: Mahendiran et al. (Lausanne University Hospital; EPFL)
**Venue / ID**: Open Heart 10:e002237, 2023 — DOI 10.1136/openhrt-2022-002237

## Objective

Predict the lesion responsible for a future myocardial infarction (future culprit lesion, FCL) in patients with non-significant CAD at baseline.

## Method

- Retrospective patients with ICA for MI and a prior angiogram within 5 years.
- Compared: human visual assessment, diameter stenosis, area stenosis, QFR, and deep learning (DL).

## Data

- 746 cropped ICA images (FCL vs non-culprit lesions, NCL).

## Results

| Model | AUC | Accuracy |
| --- | --- | --- |
| **Deep learning** | **0.81** | **0.78** |
| QFR | 0.67 | 0.70 |
| Area stenosis | 0.58 | 0.68 |
| Diameter stenosis | 0.62 | — |
| Human visual | — | 0.58 |

- DL showed significant net reclassification improvement over area stenosis and QFR.

## Relevance

- Demonstrates DL's prognostic value beyond anatomical/functional parameters for MI prediction.
