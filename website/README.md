# CADICA Research Demo Website

A small research-demo website for the CADICA coronary angiography screening model:

- **Frontend:** plain HTML / CSS / JavaScript (upload box, sample picker, Analyze button, result area).
- **Backend:** FastAPI + Uvicorn, loads the PyTorch screening model once and serves `/api/predict`.
- **One request path:** image in → grayscale + FSE preprocessing → resize 224×224/normalize → Swin-Tiny
  screening model → lesion / no-lesion + confidence → UI result.

> **Research demo — not a medical diagnosis tool.** Predictions come from a research model trained on
> CADICA and have not been clinically validated. Ground-truth boxes/severity shown for dataset samples
> are dataset annotations, not model output.

## Files

| Path | Purpose |
|---|---|
| `website/backend/app.py` | FastAPI app, API routes, validation, static frontend mount |
| `website/backend/service.py` | `CatalogService` (demo samples) + `ModelService` (`ScreeningInference` wrapper) |
| `website/backend/roi_gate.py` | ROI-CAD gate: FSE + FCOS localizer + ROI Swin classifier + abstention checks |
| `website/backend/ood.py` | OOD/abstention verification: feature-bank cosine distance, input sanity, confidence/entropy |
| `website/backend/schemas.py` | Pydantic response schemas |
| `website/backend/requirements.txt` | Runtime dependencies (CPU PyTorch wheel index) |
| `website/backend/Dockerfile` | CPU container (build context = repo root) |
| `website/frontend/` | `index.html`, `styles.css`, `app.js`, `config.js` |
| `website/data/` | Generated `catalog.json`, `roi_gate_config.json`, `samples_summary.csv`, `samples/*.png` |
| `website/model/` | Gitignored weights: `screening_swin_best.pt` (fallback), `roi_localizer_fcos.pt`, `roi_crop_swin.pt` |
| `scripts/build_website_catalog.py` | Rebuild the curated demo sample catalog from the processed index |
| `scripts/build_ood_reference.py` | Build the OOD feature bank + thresholds (`website/data/ood_reference.npz`) |
| `scripts/export_screening_checkpoint.py` | Export a training checkpoint to one inference-only `.pt` file |

## 1. One-time setup (offline)

The offline part — dataset indexing, patient-level split, training and evaluation — lives in the
main pipeline (`data/processed/CADICA/...`, `scripts/train_screening.py`, `scripts/evaluate_screening.py`).
Reports are in `outputs/screening/reports/`.

Build the curated demo catalog (24 raw 512×512 frames: 12 lesion + 12 nonlesion, covering severity
categories, from val/test patients):

```powershell
python scripts/build_website_catalog.py
```

Export a single-file inference model from a training checkpoint (drops optimizer/history; forces
`pretrained: false` so no Hugging Face download happens at load time; verifies with
`ScreeningInference`):

```powershell
python scripts/export_screening_checkpoint.py `
  --checkpoint outputs/screening_exp/exp1/checkpoints/step31_full/best.pt `
  --output website/model/screening_swin_best.pt
```

Build the OOD reference bank (required for out-of-distribution abstention signals; takes a few
minutes on CPU):

```powershell
python scripts/build_ood_reference.py --n-train 700 --n-val 300
```

Place the ROI gate assets (used first by the backend; falls back to the whole-frame model if absent).
Download them from the public Hugging Face model repo (one command, ~340 MB):

```powershell
python scripts/download_website_models.py
```

Or copy local training outputs:

```powershell
copy outputs\screening\checkpoints\localizer_fcos_exp3_best.pt website\model\roi_localizer_fcos.pt
copy outputs\screening\checkpoints\roi_gate_crop_best.pt website\model\roi_crop_swin.pt
```

The gate configuration (`website/data/roi_gate_config.json`) stores the validation-selected fusion
rule (detector score filter 0.50), validation-tuned gate threshold (0.9153), input size (512),
top-K, crop size and the model-card metrics. New localizer (FCOS, 512 input, 4,411 training frames
including 1,739 non-lesion hard negatives, augmentation): proposal center recall@top-3 was 0.637 val / 0.652
test, mean best IoU@top-3 0.306 / 0.333, frame recall@top-3 test 0.806, IoU>=0.3 top-3 test 0.549.
With detector-gated scoring: val ROC-AUC 0.625, test ROC-AUC 0.678, test video AUC 0.729, test
balanced accuracy 0.649; teaching cases 18/24; ARCADE external top-5 proposal recall 0.148 / mean
best IoU 0.082 (improved but still weak). See `outputs/screening/reports/experiments_t4/roi_localizer_exp3.md`.

If you do not have a full-size checkpoint locally, train one via `scripts/train_screening.py`
(see Step 3.3/3.4 notes) or download `best.pt` from the Colab runtime. Model quality caveat: the
whole-frame screening checkpoint currently scores near chance on held-out test (ROC-AUC ~0.39–0.50,
see `outputs/screening/reports/experiments_t4/diagnosis_and_experiments.md`); swap in a better
checkpoint under the same filename later — the API/UI contract stays the same.

## 2. Run locally

```powershell
pip install -r website/backend/requirements.txt
uvicorn website.backend.app:app --reload --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. The FastAPI app serves the frontend from `/` and the API under `/api/*`.
Environment overrides:

| Env var | Default | Meaning |
|---|---|---|
| `SCREENING_MODEL_PATH` | `website/model/screening_swin_best.pt` | exported checkpoint |
| `SCREENING_DEVICE` | `cpu` | torch device (`cpu`, `cuda`, `auto`) |
| `SCREENING_APPLY_FSE` | `1` | apply FSE preprocessing to uploaded raw frames |
| `CADICA_CATALOG_PATH` | `website/data/catalog.json` | demo sample catalog |
| `CADICA_OOD_PATH` | `website/data/ood_reference.npz` | OOD feature bank + thresholds |
| `ROI_GATE_CONFIG_PATH` | `website/data/roi_gate_config.json` | ROI gate threshold + model-card metrics |
| `ROI_LOCALIZER_PATH` | `website/model/roi_localizer_fcos.pt` | FCOS lesion localizer |
| `ROI_CROP_MODEL_PATH` | `website/model/roi_crop_swin.pt` | ROI Swin crop classifier |
| `CORS_ORIGINS` | empty | comma-separated frontend origins (needed for split deployment) |
| `MAX_UPLOAD_BYTES` | `10485760` | upload size limit |
| `PORT` | `7860` (Docker) | server port |

## 3. API

- `GET /api/health` → model/catalog status.
- `GET /api/samples` → demo sample list.
- `GET /api/samples/{id}` → full sample incl. ground-truth boxes + severity.
- `GET /api/samples/{id}/image` → PNG frame.
- `POST /api/predict` (multipart field `file`) → `{prediction: {label, confidence, lesion_probability, probabilities, threshold}, verification, roi_gate, model, input, disclaimer}`.
- `GET /api/health` → includes `model.pipeline` (`roi_gate` or `whole_frame`) and `roi_gate.available`.

### ROI gate pipeline (primary model)

When `website/model/roi_localizer_fcos.pt` + `roi_crop_swin.pt` and `website/data/roi_gate_config.json`
are present, the backend loads `ROIGateService` at startup and uses it first:

1. FSE preprocessing of the uploaded raw frame (`configs/pipeline.yaml` FSE settings).
2. FCOS ResNet50-FPN lesion localizer (512 input, trained on CADICA training patients only, all training
   frames incl. non-lesion hard negatives) → top-3 proposed ROI boxes.
3. 128×128 crop around each proposal → Swin-Tiny ROI classifier → lesion probability per ROI.
4. Frame score = max ROI probability among proposals with detector score ≥ 0.50 (validation-selected
   fusion); the frame is labeled at the validation-tuned gate threshold (0.9153); the response includes
   `roi_gate.proposals` (box, detector score, lesion probability, `passes_detector_filter`, `used_for_gate`)
   so the UI can draw and explain candidate ROIs alongside dataset ground truth. The UI highlights only the
   gate-input ROI in teal; non-selected/filtered candidates are muted and labelled, and teaching cases show
   the GT↔AI-ROI IoU match for each annotated lesion.

Verification in ROI-gate mode uses input sanity, confidence/entropy thresholds and a threshold-margin
gray zone (`±0.01`); the legacy whole-frame OOD feature-bank distance is not applied to crop embeddings.
If the gate assets are missing, the backend transparently falls back to the whole-frame Swin model
(`screening_swin_best.pt`).

### Verification / out-of-distribution (OOD)

- Dataset samples in the catalog carry CADICA ground-truth labels/boxes shown in the UI; their
  predictions can be compared against GT.
- Arbitrary uploads have **no ground truth**. `/api/predict` therefore also returns `verification`:
  `status` (`in_distribution` / `uncertain` / `out_of_distribution`), `abstain`, `reasons`, `ood_score`,
  `ood_threshold`, `entropy` and `quality`. The UI withholds the lesion/no-lesion badge on abstention and
  marks uploads as unverified.
- The OOD score is cosine distance from the Swin-Tiny feature to a CADICA training feature bank
  (`website/data/ood_reference.npz`); thresholds: 99th validation percentile for distance, max probability
  0.60, entropy 0.66 (demo defaults).
- For verified out-of-dataset performance you still need a labelled external cohort (ARCADE/CSH or
  expert-annotated uploads); the demo flags uncertain/OOD uploads for future human review.

## 4. Deployment

Backend (HF Spaces or Render):

- Build with `website/backend/Dockerfile` (build context = repo root). The container needs
  `website/model/screening_swin_best.pt` and `website/data/` present — for HF Spaces upload the model
  to the Space (e.g. Git LFS) and make sure it is not ignored; for Render the repo must contain it.
  The Dockerfile expects `Dockerfile` at the Space root if using the Docker SDK — copy it there.
- FastAPI also serves `website/frontend/` at `/`, so the backend URL alone gives a working site.
- Set `PORT` to the platform port (HF Spaces uses 7860; Render provides `PORT`).

Split frontend (Netlify / Vercel):

- Deploy `website/frontend/` as a static site.
- In `website/frontend/config.js`, set `window.CADICA_API_BASE = "https://<your-backend>"`.
- Set `CORS_ORIGINS=https://<your-frontend>` on the backend.

## 5. Dataset license / citation

CADICA dataset: Jiménez-Partinen et al., 2024 — Mendeley Data, DOI
`10.17632/p9bpx9ctcv.1`. Confirm the dataset license on Mendeley before publishing or sharing
sample images. This site is for research and education only.
