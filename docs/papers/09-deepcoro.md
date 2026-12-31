# Paper 09 — DeepCoro (2024)

**Title**: Evaluation of stenoses using AI video models applied to coronary angiography
**Authors**: Labrecque Langlais et al. (Polytechnique Montréal; Montreal Heart Institute)
**Venue / ID**: npj Digital Medicine 7:138, 2024 — DOI 10.1038/s41746-024-01134-4

## Objective

Standardize stenosis assessment using a video-based AI pipeline, **DeepCoro**.

## Method

- Advanced vessel tracking + **Swin3D** video model.
- Trained/validated on **182,418 coronary angiography videos** (5 years).

## Results

- Coronary segment identification precision **71.89%**.
- Stenosis % prediction: MAE **20.15%**; classification AUROC **0.8294**.
- Lower variability than clinical reports (19.09% vs 21.00%).
- Fine-tuned on QCA: MAE improves to **7.75%**.

## Relevance

- Large-scale video-based stenosis estimation; adaptable across modalities (angiography → QCA).
