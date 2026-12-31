# Model weights (downloaded, not committed)

The three model files live in the public Hugging Face model repo:
**https://huggingface.co/DevMistry/cadica-roi-cad-models**

Download them into this folder with:

```bash
python scripts/download_website_models.py
```

Or manually:

```bash
python scripts/download_website_models.py --force
```

Files expected here:
- `roi_localizer_fcos.pt` (123.6 MB) — FCOS ResNet50-FPN lesion localizer
- `roi_crop_swin.pt` (104.7 MB) — Swin-Tiny ROI crop classifier
- `screening_swin_best.pt` (104.7 MB) — whole-frame Swin fallback model

Research demonstration only — not a medical diagnosis tool.
