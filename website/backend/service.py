"""Catalog and model services for the CADICA research-demo website."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

from website.backend.ood import OODReference

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CATALOG_PATH = PROJECT_ROOT / "website" / "data" / "catalog.json"
DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "website" / "model" / "screening_swin_best.pt"

DISCLAIMER = (
    "Research demo — not a medical diagnosis tool. Predictions come from a research model "
    "and have not been clinically validated."
)


class CatalogUnavailableError(RuntimeError):
    """Raised when the website sample catalog cannot be loaded."""


class CatalogService:
    """Read-only access to the curated demo sample catalog (JSON + PNG files)."""

    def __init__(self, catalog_path: Path | str, data_dir: Path | str | None = None) -> None:
        self.catalog_path = Path(catalog_path)
        if not self.catalog_path.is_file():
            raise CatalogUnavailableError(
                f"Website sample catalog not found: {self.catalog_path}. "
                "Run scripts/build_website_catalog.py to generate it."
            )
        payload = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        self.dataset = str(payload.get("dataset", "CADICA"))
        self.notice = str(payload.get("notice", DISCLAIMER))
        self.license_note = str(payload.get("license_note", ""))
        self.data_dir = Path(data_dir) if data_dir is not None else self.catalog_path.parent
        samples = payload.get("samples", []) or []
        if not isinstance(samples, list) or not samples:
            raise CatalogUnavailableError(f"Catalog has no samples: {self.catalog_path}")
        self.samples: dict[str, dict[str, Any]] = {}
        for sample in samples:
            sample_id = str(sample.get("id", "")).strip()
            if not sample_id:
                raise CatalogUnavailableError(f"Catalog sample is missing an id: {catalog_path}")
            self.samples[sample_id] = sample

    @classmethod
    def from_env(cls) -> "CatalogService":
        path = os.environ.get("CADICA_CATALOG_PATH") or str(DEFAULT_CATALOG_PATH)
        return cls(path)

    def list_samples(self) -> list[dict[str, Any]]:
        result = []
        for sample in self.samples.values():
            ground_truth = sample.get("ground_truth", {}) or {}
            result.append(
                {
                    "id": sample["id"],
                    "patient_id": sample.get("patient_id"),
                    "video_id": sample.get("video_id"),
                    "split": sample.get("split"),
                    "image_url": sample.get("image_url"),
                    "image_width": sample.get("image_width"),
                    "image_height": sample.get("image_height"),
                    "ground_truth_label": ground_truth.get("label"),
                    "annotation_count": len(ground_truth.get("annotations", []) or []),
                }
            )
        return result

    def get_sample(self, sample_id: str) -> dict[str, Any]:
        if sample_id not in self.samples:
            raise KeyError(sample_id)
        return self.samples[sample_id]

    def image_path(self, sample_id: str) -> Path:
        sample = self.get_sample(sample_id)
        # Only catalog-declared image files under data_dir are allowed.
        relative = str(sample.get("image_file", ""))
        candidate = (self.data_dir / relative).resolve()
        root = self.data_dir.resolve()
        if root not in candidate.parents and candidate != root:
            raise KeyError(sample_id)
        if not candidate.is_file():
            raise FileNotFoundError(f"Sample image missing: {candidate}")
        return candidate


class ModelService:
    """Loads ScreeningInference once and serves predictions."""

    def __init__(
        self,
        checkpoint_path: Path | str | None = None,
        device: str = "cpu",
        apply_fse: bool = True,
    ) -> None:
        self.available = False
        self.error: str | None = None
        self.device = device
        self.apply_fse = bool(apply_fse)
        self.class_names: list[str] = []
        self.threshold = 0.5
        self.model_name: str | None = None
        self.checkpoint_name: str | None = None
        self.inference = None
        self.ood = OODReference.from_env()
        self._lock = threading.Lock()
        resolved = Path(checkpoint_path) if checkpoint_path is not None else DEFAULT_CHECKPOINT_PATH
        self.checkpoint_path = resolved
        if not resolved.is_file():
            self.error = (
                f"Screening model file not found: {resolved}. "
                "Create it with scripts/export_screening_checkpoint.py "
                "--checkpoint <best.pt> --output website/model/screening_swin_best.pt."
            )
            return
        try:
            from src.inference.screening_inference import ScreeningInference

            inference = ScreeningInference(resolved, device=device, default_apply_fse=apply_fse)
            self.inference = inference
            self.class_names = list(inference.class_names)
            training_config = inference.checkpoint.get("training_config", {}) or {}
            self.threshold = float(training_config.get("decision_threshold", 0.5))
            model_config = inference.checkpoint.get("model_config", {}) or {}
            self.model_name = model_config.get("model_name")
            self.checkpoint_name = Path(inference.checkpoint_path).name
            self.available = True
        except Exception as exc:  # keep the site up and report the modeling error clearly
            self.error = f"Failed to load screening model {resolved}: {exc}"

    @classmethod
    def from_env(cls) -> "ModelService":
        path = os.environ.get("SCREENING_MODEL_PATH") or str(DEFAULT_CHECKPOINT_PATH)
        device = os.environ.get("SCREENING_DEVICE", "cpu")
        apply_fse = os.environ.get("SCREENING_APPLY_FSE", "1").strip().lower() not in {
            "0",
            "false",
            "no",
        }
        return cls(path, device=device, apply_fse=apply_fse)

    def metadata(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "checkpoint": self.checkpoint_name,
            "class_names": list(self.class_names),
            "threshold": self.threshold,
            "device": self.device,
            "apply_fse": self.apply_fse,
            "ood_reference": bool(getattr(self.ood, "available", False)),
        }

    def predict_array(self, image: np.ndarray) -> dict[str, Any]:
        if not self.available or self.inference is None:
            raise RuntimeError(self.error or "Screening model is not available.")
        with self._lock:
            import torch

            inference = self.inference
            tensor = inference._prepare_tensor(image, self.apply_fse)
            with torch.inference_mode():
                batch = tensor.unsqueeze(0).to(inference.device, non_blocking=True)
                features = inference.model.backbone(batch)
                if features.ndim > 2:
                    features = torch.flatten(features, 1)
                logits = inference.model.head(features)
                probabilities_array = (
                    torch.softmax(logits.float(), dim=-1)[0].detach().cpu().numpy()
                )
            predicted_index = int(probabilities_array.argmax())
            probabilities = {
                name: float(probabilities_array[index])
                for index, name in enumerate(self.class_names)
            }
            result: dict[str, Any] = {
                "predicted_index": predicted_index,
                "predicted_class": self.class_names[predicted_index],
                "confidence": float(probabilities_array[predicted_index]),
                "probabilities": probabilities,
                "logits": [float(v) for v in logits[0].detach().float().cpu().tolist()],
                "apply_fse": self.apply_fse,
            }
            feature_vector = features[0].detach().float().cpu().numpy()
            result["verification"] = self.ood.verify(probabilities, feature_vector, np.asarray(image))
            return result
