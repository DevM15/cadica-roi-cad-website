# Build context is the repository root:
#   docker build -f website/backend/Dockerfile -t cadica-demo .
#   docker run --rm -p 7860:7860 cadica-demo
#
# For Hugging Face Spaces: copy this Dockerfile to the Space repository root
# (or point Render's "Dockerfile path" at website/backend/Dockerfile with the
# repo root as build context).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    SCREENING_MODEL_PATH=/app/website/model/screening_swin_best.pt \
    CADICA_CATALOG_PATH=/app/website/data/catalog.json \
    SCREENING_DEVICE=cpu \
    SCREENING_APPLY_FSE=1 \
    PORT=7860

WORKDIR /app

COPY website/backend/requirements.txt /app/website/backend/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/website/backend/requirements.txt

COPY src /app/src
COPY configs /app/configs
COPY website /app/website

EXPOSE 7860

CMD ["sh", "-c", "uvicorn website.backend.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
