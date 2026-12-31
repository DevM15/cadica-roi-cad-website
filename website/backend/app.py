"""FastAPI backend for the CADICA research-demo website."""

from __future__ import annotations

import io
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from website.backend.schemas import (
    HealthResponse,
    PredictResponse,
    SampleListResponse,
)
from website.backend.service import (
    DISCLAIMER,
    PROJECT_ROOT,
    CatalogService,
    ModelService,
)

logger = logging.getLogger("cadica.website")

FRONTEND_DIR = PROJECT_ROOT / "website" / "frontend"
DEFAULT_MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_DIMENSION = 8192
MAX_IMAGE_PIXELS = 40_000_000


class ImageValidationError(ValueError):
    """Raised when an uploaded file is not a usable grayscale angiography frame."""


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Validate image bytes and decode them to a 2-D uint8 grayscale array."""
    if not data:
        raise ImageValidationError("The uploaded file is empty.")
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
            if width <= 0 or height <= 0:
                raise ImageValidationError("The image has invalid dimensions.")
            if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                raise ImageValidationError(
                    f"Image dimensions {width}x{height} exceed the maximum "
                    f"{MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION}."
                )
            if width * height > MAX_IMAGE_PIXELS:
                raise ImageValidationError("The image has too many pixels for this demo.")
            array = np.asarray(image.convert("L"), dtype=np.uint8)
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise ImageValidationError(f"Could not read the image: {exc}") from exc
    if array.ndim != 2 or array.size == 0:
        raise ImageValidationError("The uploaded file did not decode to a valid image.")
    return array


def create_app(
    catalog_service: CatalogService | None = None,
    model_service: Any | None = None,
    roi_gate_service: Any | None = None,
    frontend_dir: Path | str | None = None,
    cors_origins: list[str] | None = None,
    max_upload_bytes: int | None = None,
) -> FastAPI:
    """Create the FastAPI app. Services can be injected for tests."""
    if max_upload_bytes is None:
        try:
            max_upload_bytes = int(os.environ.get("MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES))
        except ValueError:
            max_upload_bytes = DEFAULT_MAX_UPLOAD_BYTES
    max_upload_bytes = int(max_upload_bytes)

    if cors_origins is None:
        raw = os.environ.get("CORS_ORIGINS", "")
        cors_origins = [origin.strip() for origin in raw.split(",") if origin.strip()]

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if catalog_service is not None:
            app.state.catalog = catalog_service
        else:
            app.state.catalog = CatalogService.from_env()
        if model_service is not None:
            app.state.model = model_service
        else:
            app.state.model = ModelService.from_env()
        if roi_gate_service is not None:
            app.state.roi_gate = roi_gate_service
        elif model_service is not None:
            app.state.roi_gate = None
        else:
            try:
                from website.backend.roi_gate import ROIGateService

                gate = ROIGateService.from_env()
                app.state.roi_gate = gate if getattr(gate, "available", False) else None
                if app.state.roi_gate is None:
                    logger.warning("ROI gate unavailable: %s", getattr(gate, "error", None))
            except Exception as exc:  # pragma: no cover - defensive load path
                logger.warning("ROI gate failed to initialise: %s", exc)
                app.state.roi_gate = None
        gate_ready = getattr(app.state, "roi_gate", None) is not None and getattr(
            app.state.roi_gate, "available", False
        )
        if not getattr(app.state.model, "available", False) and not gate_ready:
            logger.warning("Screening model unavailable: %s", getattr(app.state.model, "error", None))
        yield

    app = FastAPI(
        title="CADICA Research Demo API",
        description="Research-demo screening API for CADICA coronary angiography frames.",
        version="0.1.0",
        lifespan=lifespan,
    )

    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
        )

    def get_catalog(request: Request) -> CatalogService:
        return request.app.state.catalog

    def get_model(request: Request) -> Any:
        return request.app.state.model

    def get_active_model(request: Request) -> tuple[Any, str]:
        gate = getattr(request.app.state, "roi_gate", None)
        if gate is not None and getattr(gate, "available", False):
            return gate, "roi_gate"
        return request.app.state.model, "whole_frame"

    @app.get("/api/health", response_model=HealthResponse)
    def health(request: Request) -> dict[str, Any]:
        catalog = get_catalog(request)
        model, pipeline = get_active_model(request)
        available = bool(getattr(model, "available", False))
        metadata = dict(model.metadata())
        metadata["pipeline"] = pipeline
        gate = getattr(request.app.state, "roi_gate", None)
        return {
            "status": "ok" if available else "model_unavailable",
            "model_loaded": available,
            "error": getattr(model, "error", None),
            "model": metadata,
            "roi_gate": {
                "available": bool(getattr(gate, "available", False)) if gate is not None else False,
                "error": getattr(gate, "error", None) if gate is not None else None,
            },
            "catalog": {
                "dataset": catalog.dataset,
                "sample_count": len(catalog.samples),
                "notice": catalog.notice,
            },
        }

    @app.get("/api/samples", response_model=SampleListResponse)
    def list_samples(request: Request) -> dict[str, Any]:
        catalog = get_catalog(request)
        return {
            "dataset": catalog.dataset,
            "notice": catalog.notice,
            "license_note": catalog.license_note,
            "samples": catalog.list_samples(),
        }

    @app.get("/api/samples/{sample_id}")
    def get_sample(sample_id: str, request: Request) -> dict[str, Any]:
        catalog = get_catalog(request)
        try:
            return catalog.get_sample(sample_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Unknown sample id: {sample_id}")

    @app.get("/api/samples/{sample_id}/image")
    def sample_image(sample_id: str, request: Request) -> FileResponse:
        catalog = get_catalog(request)
        try:
            path = catalog.image_path(sample_id)
        except (KeyError, FileNotFoundError):
            raise HTTPException(status_code=404, detail=f"Sample image not found: {sample_id}")
        return FileResponse(path, media_type="image/png", filename=path.name)

    @app.post("/api/predict", response_model=PredictResponse)
    async def predict(request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
        model, pipeline = get_active_model(request)
        if not getattr(model, "available", False):
            raise HTTPException(
                status_code=503,
                detail=getattr(model, "error", None) or "Screening model is not available.",
            )
        content_type = (file.content_type or "").split(";")[0].strip().lower()
        if content_type and not content_type.startswith("image/") and content_type != "application/octet-stream":
            raise HTTPException(
                status_code=415,
                detail="Upload an image file (PNG, JPEG, BMP or TIFF).",
            )
        data = await file.read(max_upload_bytes + 1)
        if len(data) > max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds the {max_upload_bytes} byte limit.",
            )
        if not data:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        try:
            array = decode_image_bytes(data)
        except ImageValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

        try:
            result = model.predict_array(array)
        except Exception as exc:  # pragma: no cover - defensive runtime error path
            logger.exception("Model inference failed")
            raise HTTPException(status_code=500, detail=f"Model inference failed: {exc}")

        probabilities = {
            str(name): float(value)
            for name, value in (result.get("probabilities", {}) or {}).items()
        }
        lesion_probability = probabilities.get("lesion")
        prediction = {
            "label": str(result["predicted_class"]),
            "confidence": float(result["confidence"]),
            "lesion_probability": float(lesion_probability) if lesion_probability is not None else None,
            "probabilities": probabilities,
            "threshold": float(getattr(model, "threshold", 0.5)),
        }
        height, width = int(array.shape[0]), int(array.shape[1])
        metadata = dict(model.metadata())
        metadata["pipeline"] = pipeline
        return {
            "prediction": prediction,
            "verification": result.get("verification") or {},
            "roi_gate": result.get("roi_gate") or {},
            "model": metadata,
            "input": {
                "filename": file.filename,
                "content_type": file.content_type,
                "width": width,
                "height": height,
            },
            "disclaimer": DISCLAIMER,
        }

    resolved_frontend = FRONTEND_DIR if frontend_dir is None else Path(frontend_dir)
    if resolved_frontend.is_dir():
        app.mount("/", StaticFiles(directory=str(resolved_frontend), html=True), name="frontend")

    return app


app = create_app()
