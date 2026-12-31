# CADICA ROI-CAD — Clinical AI Research Workstation

A clinician-review research demo for lesion-focused coronary angiography screening:
FastAPI backend + self-contained HTML/CSS/JS frontend, plus the ROI-CAD research paper draft
(`website/frontend/research.html`).

> **Research demonstration only — not a medical diagnosis tool.** Model outputs are not clinically
> validated. Dataset ground-truth boxes/severity shown for teaching cases are CADICA annotations,
> not model output. Uploaded frames have no ground truth and remain unverified.

## Quick start

Requirements: Python 3.11+ (tested on Windows with Python 3.13/3.14), internet access to download
the model weights (~333 MB), ~2 GB free disk for packages + weights.

```bash
git clone https://github.com/DevM15/cadica-roi-cad-website.git
cd cadica-roi-cad-website

# 1) virtual environment
python -m venv .venv
# Windows:        .venv\Scripts\activate
# macOS/Linux:    source .venv/bin/activate

# 2) install backend dependencies (includes CPU PyTorch + torchvision)
pip install -r website/backend/requirements.txt

# 3) download the model weights from the public Hugging Face model repo
python scripts/download_website_models.py

# 4) run the website (backend serves the frontend too)
python -m uvicorn website.backend.app:app --host 127.0.0.1 --port 8000
```

Open:
- Workstation: <http://127.0.0.1:8000/>
- Research paper draft: <http://127.0.0.1:8000/research.html>
- Health check: <http://127.0.0.1:8000/api/health> → `model.pipeline == "roi_gate"`

First startup takes ~15–20 s (loads ROI gate + fallback model); inference is ~1.5 s per frame on CPU.
On Windows press `Ctrl+C` in the terminal to stop the server.

### What you need to know about the model weights

The three `.pt` files (333 MB) are **not committed to GitHub** (GitHub blocks files >100 MB). They
live in the public Hugging Face model repo:

**https://huggingface.co/DevMistry/cadica-roi-cad-models**

The download script fetches them into `website/model/`:

| File | Size | Purpose |
|---|---:|---|
| `roi_localizer_fcos.pt` | 123.6 MB | FCOS ResNet50-FPN lesion localizer (top-3 ROI proposals) |
| `roi_crop_swin.pt` | 104.7 MB | Swin-Tiny ROI classifier (128×128 crops → lesion probability) |
| `screening_swin_best.pt` | 104.7 MB | Whole-frame Swin screening model (automatic fallback if ROI gate assets missing) |

Manual alternative:

```powershell
# Windows
copy outputs\... # not needed; download script is simplest
python scripts/download_website_models.py --force
```

## What is implemented

**Primary pipeline — ROI-CAD gate** (`website/backend/roi_gate.py`):
1. FSE preprocessing (`configs/pipeline.yaml` settings: Gaussian + CDF equalization).
2. **FCOS localizer** proposes top-3 lesion ROIs per frame.
3. **ROI Swin classifier** scores a 128×128 crop around each proposal → lesion probability per ROI.
4. Frame score = max ROI probability; labelled at the validation-tuned threshold **0.9607**;
   the result panel shows every ROI candidate (box, detector score, lesion probability) and displays
   AI boxes (teal) alongside dataset GT boxes (red) for teaching cases.
5. Verification/abstention: input sanity (intensity/contrast), confidence/entropy thresholds and a
   ±0.01 threshold-margin gray zone; abstained results are shown as “Uncertain — cannot assess” /
   “Out of distribution” with human-readable reason pills.

The legacy whole-frame model is kept as an automatic fallback and powers the whole-frame OOD
feature-bank reference (`website/data/ood_reference.npz`).

**Clinician-oriented UI** (`website/frontend/`):
- teaching-library filters, upload/dropzone, image viewer with AI ROIs / GT / labels layer toggles,
  zoom controls, ROI candidate click-to-highlight, impression card, verification details, GT
  agreement badge, structured report (Copy / Print), in-memory session history, model card with
  validation metrics and known limits, keyboard shortcuts (`A` analyze, `C` clear, `+`/`−` zoom).

## Validation summary (CADICA patient-level split; no training leakage)

- **ROI gate:** test ROC-AUC **0.722**, video AUC **0.740**, test accuracy 0.706 / balanced accuracy
  0.647 at threshold 0.9607; proposal center recall @top-3 0.511 test; **19/24** teaching cases correct.
- **Fallback whole-frame Swin:** val ROC-AUC 0.533 / test 0.497; catalog ~11/24.
- **External ARCADE stenosis (no fine-tuning):** top-5 proposal recall 0.119; mean best IoU 0.067 —
  cross-dataset transfer fails, so ARCADE is reported as negative external evidence only.
- **Known failures:** detector misses some lesions and produces high-confidence false proposals on
  some non-lesion frames; ARCADE/CSH external validation of downstream stages is not implemented.
  Not validated for clinical diagnosis. See `docs/experiments/` and `website/frontend/research.html`.

## Repository layout

| Path | Contents |
|---|---|
| `website/backend/` | FastAPI app, ROI gate service, OOD verification, schemas, requirements, Dockerfile |
| `website/frontend/` | `index.html`, `styles.css`, `app.js`, `config.js`, `research.html` (paper v3) + paper figures |
| `website/data/` | 24 teaching samples (`samples/*.png`), `catalog.json`, `roi_gate_config.json`, `ood_reference.npz` |
| `website/model/` | **Weights placeholder** — downloaded by `scripts/download_website_models.py` |
| `src/` | Shared project code needed by backend: FSE, screening dataset, Swin model, inference |
| `configs/` | `pipeline.yaml` (FSE config), model/dataset/training configs |
| `scripts/` | Model downloader, catalog builder, OOD reference builder, export, evaluation scripts |
| `tests/` | 111 pytest tests (website API/OOD/ROI gate/catalog/export + project tests) |
| `docs/` | Experiment reports (`docs/experiments/`), paper/dataset notes, literature summaries |
| `notebooks/` | Step 2 preprocessing & Step 3 Swin training Colab notebooks |

Datasets (CADICA/ARCADE/CSH), processed images, checkpoints and `outputs/` are intentionally **not**
included (size/licensing); only the 24 curated CADICA demo frames under `website/data/samples/` are
included for the UI, with ground truth for teaching/demo verification.

## Tests

```bash
python -m pytest tests/test_website_api.py tests/test_website_ood.py tests/test_website_roi_gate.py ^
  tests/test_website_catalog.py tests/test_website_export.py -q
python -m pytest -q   # full suite (111 tests; synthetic fixtures, no dataset required)
```

## Docker

```bash
docker build -f website/backend/Dockerfile -t cadica-roi-cad .
docker run --rm -p 7860:7860 cadica-roi-cad
```

`website/backend/Dockerfile` uses the repo root as build context and expects the three model files
in `website/model/` (run the download script first). The same container works on Render or Hugging
Face Docker Spaces (note: HF free Docker Spaces currently require a PRO subscription).

## Data licence, attribution & disclaimer

CADICA dataset: Jiménez-Partinen A. et al., 2024 — Mendeley Data, DOI
`10.17632/p9bpx9ctcv.1`; ARCADE: Popov et al., Scientific Data 11:20 (2024). Confirm the dataset
licence before publishing sample images. This site is a research/education demo only and is **not
a medical diagnosis tool**. Research paper draft: `website/frontend/research.html` (ROI-CAD, v3).
