"""Tests for the CADICA demo website FastAPI backend (fake model + synthetic catalog)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from website.backend.app import create_app, decode_image_bytes
from website.backend.service import CatalogService


def _png_bytes(size: tuple[int, int] = (64, 48)) -> bytes:
    width, height = size
    array = np.zeros((height, width), dtype=np.uint8)
    array[4:12, 4:12] = 255
    buffer = io.BytesIO()
    Image.fromarray(array, mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


class FakeModelService:
    def __init__(self, available: bool = True) -> None:
        self.available = available
        self.error = None if available else "Screening model file not found: test"
        self.threshold = 0.5
        self.device = "cpu"
        self.apply_fse = True
        self.class_names = ["nonlesion", "lesion"]
        self.model_name = "swin_tiny_patch4_window7_224"
        self.checkpoint_name = "fake.pt"
        self.calls: list[tuple[int, int]] = []

    def metadata(self) -> dict:
        return {
            "model_name": self.model_name,
            "checkpoint": self.checkpoint_name,
            "class_names": list(self.class_names),
            "threshold": self.threshold,
            "device": self.device,
            "apply_fse": self.apply_fse,
        }

    def predict_array(self, image: np.ndarray) -> dict:
        self.calls.append((int(image.shape[0]), int(image.shape[1])))
        prob_lesion = 0.72
        return {
            "predicted_class": "lesion",
            "confidence": prob_lesion,
            "probabilities": {"nonlesion": 1.0 - prob_lesion, "lesion": prob_lesion},
            "apply_fse": self.apply_fse,
            "verification": {
                "status": "in_distribution",
                "abstain": False,
                "reasons": [],
                "ood_score": 0.05,
                "ood_threshold": 0.2,
                "entropy": 0.5,
            },
        }


class FakeROIGateService:
    def __init__(self) -> None:
        self.available = True
        self.error = None
        self.threshold = 0.9607
        self.device = "cpu"
        self.apply_fse = True
        self.topk = 3
        self.crop_size = 128
        self.input_size = 320
        self.metrics = {"cadica_test_roc_auc": 0.7216, "catalog24_correct_at_threshold": 19, "catalog24_total": 24}
        self.model_card_note = "test gate"

    def metadata(self) -> dict:
        return {
            "pipeline": "roi_gate",
            "model_name": "fcos + swin",
            "checkpoint": "roi_localizer_fcos.pt + roi_crop_swin.pt",
            "class_names": ["nonlesion", "lesion"],
            "threshold": self.threshold,
            "device": self.device,
            "apply_fse": self.apply_fse,
            "metrics": self.metrics,
            "model_card_note": self.model_card_note,
        }

    def predict_array(self, image: np.ndarray) -> dict:
        score = 0.975
        return {
            "predicted_index": 1,
            "predicted_class": "lesion",
            "confidence": score,
            "probabilities": {"nonlesion": 1.0 - score, "lesion": score},
            "threshold": self.threshold,
            "apply_fse": True,
            "roi_gate": {
                "enabled": True,
                "score": score,
                "threshold": self.threshold,
                "topk": 3,
                "crop_size": 128,
                "selected_index": 0,
                "proposals": [
                    {"rank": 1, "box": [10.0, 12.0, 50.0, 52.0], "xywh": [10.0, 12.0, 40.0, 40.0],
                     "detector_score": 0.51, "lesion_probability": 0.975}
                ],
            },
            "verification": {
                "status": "in_distribution",
                "abstain": False,
                "reasons": [],
                "confidence": score,
                "entropy": 0.12,
                "ood_score": None,
                "ood_threshold": None,
                "gate_threshold": self.threshold,
                "threshold_margin": 0.05,
                "ood_reference_available": False,
            },
        }


def _catalog(tmp_path: Path) -> CatalogService:
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    (samples_dir / "s01.png").write_bytes(_png_bytes())
    catalog = {
        "dataset": "CADICA",
        "notice": "Research demo — not a medical diagnosis tool.",
        "license_note": "Confirm the CADICA license before publishing.",
        "samples": [
            {
                "id": "s01",
                "source_sample_id": "p1/v1/p1_v1_00001",
                "patient_id": "p1",
                "video_id": "p1/v1",
                "split": "test",
                "image_file": "samples/s01.png",
                "image_url": "/api/samples/s01/image",
                "image_width": 64,
                "image_height": 48,
                "ground_truth": {
                    "label": "lesion",
                    "annotations": [
                        {"bbox": [4.0, 4.0, 8.0, 8.0], "category": "p50_70", "severity": "50–70%"}
                    ],
                },
            }
        ],
    }
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog), encoding="utf-8")
    return CatalogService(path)


def _client(tmp_path: Path, model=None, **kwargs) -> TestClient:
    app = create_app(
        catalog_service=_catalog(tmp_path),
        model_service=model if model is not None else FakeModelService(),
        frontend_dir=tmp_path / "no_frontend",
        **kwargs,
    )
    return TestClient(app)


def test_decode_image_bytes_returns_grayscale_array():
    array = decode_image_bytes(_png_bytes((20, 10)))
    assert array.shape == (10, 20)
    assert array.dtype == np.uint8


def test_health_and_samples(tmp_path):
    model = FakeModelService()
    client = _client(tmp_path, model)
    with client:
        health = client.get("/api/health")
        assert health.status_code == 200
        payload = health.json()
        assert payload["status"] == "ok"
        assert payload["model_loaded"] is True
        assert payload["model"]["checkpoint"] == "fake.pt"
        assert payload["catalog"]["sample_count"] == 1

        samples = client.get("/api/samples")
        assert samples.status_code == 200
        body = samples.json()
        assert body["dataset"] == "CADICA"
        assert body["samples"][0]["id"] == "s01"
        assert body["samples"][0]["ground_truth_label"] == "lesion"
        assert body["samples"][0]["annotation_count"] == 1

        detail = client.get("/api/samples/s01")
        assert detail.status_code == 200
        assert detail.json()["ground_truth"]["annotations"][0]["severity"] == "50–70%"

        image = client.get("/api/samples/s01/image")
        assert image.status_code == 200
        assert image.headers["content-type"].startswith("image/png")
        assert image.content.startswith(b"\x89PNG")

        assert client.get("/api/samples/missing").status_code == 404
        assert client.get("/api/samples/missing/image").status_code == 404


def test_predict_accepts_valid_image_and_returns_prediction(tmp_path):
    model = FakeModelService()
    client = _client(tmp_path, model)
    with client:
        response = client.post(
            "/api/predict",
            files={"file": ("frame.png", _png_bytes(), "image/png")},
        )
    assert response.status_code == 200
    payload = response.json()
    prediction = payload["prediction"]
    assert prediction["label"] == "lesion"
    assert prediction["confidence"] == pytest.approx(0.72)
    assert prediction["lesion_probability"] == pytest.approx(0.72)
    assert prediction["probabilities"] == {"nonlesion": pytest.approx(0.28), "lesion": pytest.approx(0.72)}
    assert prediction["threshold"] == 0.5
    assert payload["verification"]["status"] == "in_distribution"
    assert payload["verification"]["abstain"] is False
    assert payload["verification"]["ood_score"] == pytest.approx(0.05)
    assert payload["input"]["width"] == 64 and payload["input"]["height"] == 48
    assert "not a medical diagnosis" in payload["disclaimer"]
    assert model.calls == [(48, 64)]


def test_predict_rejects_bad_uploads(tmp_path):
    client = _client(tmp_path)
    with client:
        wrong_type = client.post(
            "/api/predict",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert wrong_type.status_code == 415

        not_image = client.post(
            "/api/predict",
            files={"file": ("bad.png", b"not a png", "image/png")},
        )
        assert not_image.status_code == 422

        empty = client.post(
            "/api/predict",
            files={"file": ("empty.png", b"", "image/png")},
        )
        assert empty.status_code == 400


def test_predict_rejects_oversized_upload(tmp_path):
    client = _client(tmp_path, max_upload_bytes=8)
    with client:
        response = client.post(
            "/api/predict",
            files={"file": ("frame.png", _png_bytes(), "image/png")},
        )
    assert response.status_code == 413


def test_model_unavailable_returns_503(tmp_path):
    client = _client(tmp_path, FakeModelService(available=False))
    with client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is False
        assert health.json()["status"] == "model_unavailable"

        response = client.post(
            "/api/predict",
            files={"file": ("frame.png", _png_bytes(), "image/png")},
        )
    assert response.status_code == 503
    assert "not found" in response.json()["detail"].lower() or response.json()["detail"]


def test_roi_gate_pipeline_is_preferred_when_available(tmp_path):
    gate = FakeROIGateService()
    client = _client(tmp_path, FakeModelService(), roi_gate_service=gate)
    with client:
        health = client.get("/api/health").json()
        assert health["model"]["pipeline"] == "roi_gate"
        assert health["roi_gate"]["available"] is True

        response = client.post(
            "/api/predict",
            files={"file": ("frame.png", _png_bytes(), "image/png")},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["model"]["pipeline"] == "roi_gate"
    assert payload["prediction"]["label"] == "lesion"
    assert payload["prediction"]["threshold"] == pytest.approx(0.9607)
    assert payload["roi_gate"]["enabled"] is True
    assert payload["roi_gate"]["proposals"][0]["box"] == [10.0, 12.0, 50.0, 52.0]


def test_cors_headers_when_origins_configured(tmp_path):
    client = _client(tmp_path, cors_origins=["https://frontend.example"])
    with client:
        response = client.get("/api/health", headers={"Origin": "https://frontend.example"})
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "https://frontend.example"
