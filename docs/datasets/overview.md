# Datasets Overview

Local datasets present in the repository, grouped by modality and task.

| Dataset | Path | Modality | Task | Size |
| --- | --- | --- | --- | --- |
| CADICA | `Dataset/Angiograph/CADICA` | Invasive coronary angiography (video) | CAD lesion classification | 42 patients |
| ARCADE | `Dataset/Angiograph/arcade` | X-ray angiography (image) | Vessel classification + stenosis detection | 2 × 1500 images |
| CAMUS (Campus) | `Dataset/Segementation/Campus` | 2D echocardiography | LV/LA segmentation | 500 patients |
| CardiacNet | `Dataset/Segementation/CardiacNet (PAH , ASD)` | Cardiac MRI | PAH / ASD classification | — |
| EchoNet-Dynamic | `Dataset/Segementation/Echonet Dynamic` | Echocardiography (video) | EF regression / segmentation | ~10,000 videos |
| HVSMR-2.0 | `Dataset/Segementation/HVSMR-2.0` | Cardiac MRI | Heart/vessel segmentation | 60 volumes |

## Related papers

- **CADICA** ↔ Paper 01 (dataset paper).
- **ARCADE** ↔ Paper 02 (dataset paper); used as benchmark in Papers 03 and 04.
- **CAMUS (Campus)** ↔ referenced in the segmentation literature (Leclerc et al., IEEE TMI 2019).
- **EchoNet-Dynamic**, **HVSMR-2.0**, **CardiacNet** are segmentation/classification datasets used for cardiac image analysis.

See individual files for details:
- [CADICA](cadica.md)
- [ARCADE](arcade.md)
- [CAMUS / Campus](campus.md)
- [CardiacNet](cardiacnet.md)
- [EchoNet-Dynamic](echonet-dynamic.md)
- [HVSMR-2.0](hvsmr-2.0.md)
