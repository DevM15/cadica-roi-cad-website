# Coronary Artery Disease & Cardiac Imaging — Research Documentation

This folder contains a structured analysis of the project's research literature (17 papers) and local datasets. The overarching domain is **deep learning for coronary artery disease (CAD) analysis from invasive/X-ray coronary angiography**, complemented by cardiac image segmentation datasets.

## Structure

| Folder / File | Purpose |
| --- | --- |
| [`papers/`](papers/) | One summary per research paper (title, objective, method, dataset, results). |
| [`rules/`](rules/) | Domain knowledge extracted from the literature: clinical thresholds and ML/DL methodology conventions. |
| [`datasets/`](datasets/) | Documentation of the local datasets (modality, task, size, structure). |
| [`glossary.md`](glossary.md) | Key terminology and abbreviations. |

## Paper Inventory

| ID | Year | Short name | Topic |
| --- | --- | --- | --- |
| 01 | 2024 | CADICA | Invasive coronary angiography (ICA) dataset for CAD detection |
| 02 | 2024 | ARCADE | X-ray angiography dataset (vessel classification + stenosis detection) |
| 03 | 2023 | StenUNet | UNet-based pixel-wise stenosis detection |
| 04 | 2025 | SFAG-DeepLabv3+ | Coronary angiography vessel segmentation |
| 05 | 2024 | CAD lesion-degree classification | Binary ICA classification vs lesion severity |
| 06 | 2021 | DNN stenosis detection analysis | Object detection (SSD / Faster-RCNN) comparison |
| 07 | 2021 | Real-time stenosis detection | Speed/accuracy trade-off of detectors |
| 08 | 2023 | End-to-end stenosis localization | CNN+LSTM + Inception-v3 + CAM/FPN |
| 09 | 2024 | DeepCoro | Video-based (Swin3D) stenosis evaluation |
| 10 | 2025 | End-to-end stenosis estimation | Cine-loop classification + stenosis regression |
| 11 | 2025 | Real-time stenosis recognition & QCA | Five-stage clinical pipeline |
| 12 | 2024 | Spatio-temporal FFR/iFR | 3D CNN + attention for FFR/iFR estimation |
| 13 | 2025 | CASBloDaM | UNet3+ segmentation + blockage measurement |
| 14 | 2017 | State of the art: coronary angiography | Clinical review (QCA, FFR, 3D QCA) |
| 15 | 2025 | IHD diagnostic modalities | Review (stress echo, CT, scintigraphy) |
| 16 | 2025 | CAC identification | ResNet-18 + U-Net for calcification detection |
| 17 | 2023 | Future MI prediction | DL prediction of culprit lesions from ICA |

## Dataset Inventory

| Dataset | Modality | Task | Size |
| --- | --- | --- | --- |
| CADICA | Invasive coronary angiography (video) | CAD lesion classification | 42 patients |
| ARCADE | X-ray angiography (image) | Vessel classification + stenosis detection | 2 × 1500 images |
| CAMUS (Campus) | 2D echocardiography | LV/LA segmentation | 500 patients |
| CardiacNet (PAH, ASD) | MRI | Congenital heart classification | — |
| EchoNet-Dynamic | Echocardiography (video) | EF regression / segmentation | ~10,000 videos |
| HVSMR-2.0 | Cardiac MRI | Heart/vessel segmentation | 60 volumes |
