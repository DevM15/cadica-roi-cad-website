"""ROI-gate inference pipeline for the CADICA research-demo website.

Pipeline (research demonstration, trained on CADICA training patients only):
  1. FSE preprocessing (same config as training)
  2. FCOS ResNet50-FPN lesion localizer -> top-K proposed lesion boxes
  3. 128x128 crops around the proposed boxes -> Swin-Tiny crop classifier
  4. Frame lesion score = max crop lesion probability; gate at a validation-tuned threshold.

This service is intentionally independent from the legacy whole-frame ModelService so the
backend can fall back if the gate assets are missing.
"""

from __future__ import annotations

import json
import math
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

from website.backend.ood import OODReference

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "website" / "data" / "roi_gate_config.json"
MODEL_DIR = PROJECT_ROOT / "website" / "model"


class ROIGateService:
    """Loads FCOS localizer + crop classifier once and serves ROI-gated predictions."""

    def __init__(self, config_path: Path | str | None = None, device: str = "cpu") -> None:
        self.available = False
        self.error: str | None = None
        self.device = device
        self.threshold = 0.5
        self.margin = 0.05
        self.topk = 3
        self.detector_score_filter = 0.0
        self.crop_size = 128
        self.input_size = 320
        self.metrics: dict[str, Any] = {}
        self.model_card_note = ""
        self.localizer = None
        self.crop_model = None
        self.localizer_name = None
        self.crop_name = None
        self.config: dict[str, Any] = {}
        self._fse = None
        self.apply_fse = False
        self.fse_error: str | None = None
        self.ood = OODReference.from_env()
        self.confidence_threshold = float(getattr(self.ood, "confidence_threshold", 0.60))
        self.entropy_threshold = float(getattr(self.ood, "entropy_threshold", 0.66))
        self._lock = threading.Lock()

        resolved = Path(config_path) if config_path is not None else Path(
            os.environ.get("ROI_GATE_CONFIG_PATH") or DEFAULT_CONFIG_PATH
        )
        self.config_path = resolved
        if not resolved.is_file():
            self.error = f"ROI gate config not found: {resolved}"
            return
        try:
            self.config = json.loads(resolved.read_text(encoding="utf-8"))
            self.threshold = float(self.config.get("gate_threshold", 0.5))
            self.margin = float(self.config.get("threshold_margin", 0.05))
            self.topk = int(self.config.get("topk", 3))
            self.detector_score_filter = float(self.config.get("detector_score_filter", 0.0) or 0.0)
            self.crop_size = int(self.config.get("crop_size", 128))
            self.input_size = int(self.config.get("input_size", 320))
            self.metrics = dict(self.config.get("metrics", {}) or {})
            self.model_card_note = str(self.config.get("model_card_note", ""))

            localizer_path = Path(
                os.environ.get("ROI_LOCALIZER_PATH")
                or (MODEL_DIR / str(self.config.get("localizer", "roi_localizer_fcos.pt")))
            )
            crop_path = Path(
                os.environ.get("ROI_CROP_MODEL_PATH")
                or (MODEL_DIR / str(self.config.get("crop_classifier", "roi_crop_swin.pt")))
            )
            for path in (localizer_path, crop_path):
                if not path.is_file():
                    raise FileNotFoundError(
                        f"ROI gate model file not found: {path}. See website/README.md for model placement."
                    )
            import torch
            import timm
            from torchvision.models.detection import fcos_resnet50_fpn

            localizer = fcos_resnet50_fpn(
                weights=None,
                weights_backbone=None,
                min_size=self.input_size,
                max_size=self.input_size,
                score_thresh=0.02,
                nms_thresh=0.3,
                detections_per_img=5,
                trainable_backbone_layers=5,
            )
            localizer_payload = torch.load(localizer_path, map_location="cpu", weights_only=False)
            localizer.load_state_dict(localizer_payload["model_state_dict"])
            localizer.to(self.device).eval()
            self.localizer = localizer
            self.localizer_name = localizer_path.name

            crop_payload = torch.load(crop_path, map_location="cpu", weights_only=False)
            crop_model = timm.create_model(
                str(crop_payload.get("model_name", "swin_tiny_patch4_window7_224")),
                pretrained=False,
                in_chans=1,
                num_classes=2,
                img_size=(224, 224),
                drop_path_rate=0.1,
            )
            crop_model.load_state_dict(crop_payload["model_state_dict"])
            crop_model.to(self.device).eval()
            self.crop_model = crop_model
            self.crop_name = crop_path.name

            self._load_fse()
            self.available = True
        except Exception as exc:
            self.error = f"Failed to load ROI gate: {exc}"

    def _load_fse(self) -> None:
        try:
            import yaml
            from src.preprocessing.fse import FSEConfig, FSEPreprocessor

            pipeline_config_path = PROJECT_ROOT / "configs" / "pipeline.yaml"
            if not pipeline_config_path.is_file():
                raise FileNotFoundError(f"pipeline config not found: {pipeline_config_path}")
            cfg = yaml.safe_load(pipeline_config_path.read_text(encoding="utf-8")) or {}
            block = (cfg.get("preprocessing") or {}).get("fse")
            if block:
                self._fse = FSEPreprocessor(FSEConfig.from_mapping(block))
                self.apply_fse = True
        except Exception as exc:
            self.fse_error = f"FSE preprocessing unavailable: {exc}"
            self._fse = None
            self.apply_fse = False

    @classmethod
    def from_env(cls) -> "ROIGateService":
        config_path = os.environ.get("ROI_GATE_CONFIG_PATH") or str(DEFAULT_CONFIG_PATH)
        device = os.environ.get("SCREENING_DEVICE", "cpu")
        return cls(config_path, device=device)

    def metadata(self) -> dict[str, Any]:
        return {
            "pipeline": "roi_gate",
            "model_name": "fcos_resnet50_fpn + swin_tiny_patch4_window7_224",
            "checkpoint": f"{self.localizer_name} + {self.crop_name}",
            "localizer": self.localizer_name,
            "crop_classifier": self.crop_name,
            "class_names": ["nonlesion", "lesion"],
            "threshold": self.threshold,
            "gate_threshold": self.threshold,
            "detector_score_filter": self.detector_score_filter,
            "topk": self.topk,
            "crop_size": self.crop_size,
            "input_size": self.input_size,
            "device": self.device,
            "apply_fse": self.apply_fse,
            "fse_error": self.fse_error,
            "metrics": self.metrics,
            "model_card_note": self.model_card_note,
        }

    @staticmethod
    def _crop_at(image: np.ndarray, cx: float, cy: float, size: int) -> np.ndarray:
        height, width = image.shape[:2]
        x0 = int(round(cx - size / 2.0))
        y0 = int(round(cy - size / 2.0))
        canvas = np.zeros((size, size), dtype=np.uint8)
        xs, ys = max(0, x0), max(0, y0)
        xe, ye = min(width, x0 + size), min(height, y0 + size)
        if xe > xs and ye > ys:
            canvas[ys - y0:ye - y0, xs - x0:xe - x0] = image[ys:ye, xs:xe]
        return canvas

    def _verify(self, score: float, label: str, raw_image: np.ndarray, n_proposals: int) -> dict[str, Any]:
        reasons: list[str] = []
        ood_reasons: set[str] = set()
        quality: dict[str, Any] = {}
        if raw_image is not None:
            array = np.asarray(raw_image)
            mean = float(array.mean())
            std = float(array.std())
            low, high = float(array.min()), float(array.max())
            quality = {"mean": round(mean, 2), "std": round(std, 2), "min": low, "max": high}
            if mean < 5.0 or mean > 250.0 or (high - low) < 20.0:
                reasons.append("input_intensity_out_of_range")
                ood_reasons.add("input_intensity_out_of_range")
            if std < 8.0:
                reasons.append("input_low_contrast")
                ood_reasons.add("input_low_contrast")
        predicted_confidence = score if label == "lesion" else (1.0 - score)
        entropy = float(-(score * math.log(max(score, 1e-12)) + (1.0 - score) * math.log(max(1.0 - score, 1e-12))))
        if predicted_confidence < self.confidence_threshold:
            reasons.append("low_confidence")
        if entropy > self.entropy_threshold:
            reasons.append("high_entropy")
        if abs(score - self.threshold) < self.margin:
            reasons.append("score_near_threshold")
        if n_proposals == 0:
            reasons.append("no_roi_proposal")
        if not reasons:
            status = "in_distribution"
            abstain = False
        elif ood_reasons:
            status = "out_of_distribution"
            abstain = True
        else:
            status = "uncertain"
            abstain = True
        return {
            "status": status,
            "abstain": abstain,
            "reasons": reasons,
            "confidence": round(float(predicted_confidence), 4),
            "entropy": round(entropy, 4),
            "ood_score": None,
            "ood_threshold": None,
            "confidence_threshold": self.confidence_threshold,
            "entropy_threshold": self.entropy_threshold,
            "gate_threshold": self.threshold,
            "threshold_margin": self.margin,
            "ood_reference_available": False,
            "ood_reference_size": 0,
            "quality": quality,
            "note": (
                "ROI gate mode: live feature-bank OOD distance is unavailable for the crop classifier; "
                "input sanity, confidence/entropy and threshold-margin checks are applied. Out-of-dataset "
                "accuracy cannot be verified without labels; abstained outputs are not lesion/no-lesion calls."
            ),
        }

    def predict_array(self, image: np.ndarray) -> dict[str, Any]:
        if not self.available or self.localizer is None or self.crop_model is None:
            raise RuntimeError(self.error or "ROI gate is not available.")
        import torch

        raw = np.asarray(image)
        if raw.ndim == 3:
            raw = raw[:, :, :3].mean(axis=2) if raw.shape[2] >= 3 else raw.mean(axis=2)
        if raw.ndim != 2 or raw.size == 0:
            raise RuntimeError("Expected a 2-D grayscale image for ROI gate inference.")
        raw_u8 = raw.astype(np.uint8) if raw.dtype != np.uint8 else raw

        with self._lock:
            work = self._fse.process(raw_u8) if self._fse is not None else raw_u8
            work = np.asarray(work)
            if work.dtype != np.uint8:
                work = np.clip(work, 0, 255).astype(np.uint8)
            height, width = work.shape[:2]

            x = torch.from_numpy(np.stack([work, work, work], axis=0)).float().div_(255.0).to(self.device)
            with torch.inference_mode():
                out = self.localizer([x])[0]
            boxes = out["boxes"].detach().float().cpu().numpy()
            det_scores = out["scores"].detach().float().cpu().numpy()
            if len(boxes) > 0:
                order = np.argsort(det_scores)[::-1][: self.topk]
                boxes = boxes[order]
                det_scores = det_scores[order]
            else:
                boxes = np.zeros((0, 4), dtype=np.float32)
                det_scores = np.zeros((0,), dtype=np.float32)

            crop_probs: list[float] = []
            if len(boxes) > 0:
                crops = []
                for box in boxes:
                    cx = float((box[0] + box[2]) / 2.0)
                    cy = float((box[1] + box[3]) / 2.0)
                    crops.append(self._crop_at(work, cx, cy, self.crop_size))
                crop_tensor = torch.from_numpy(np.stack(crops)).float().div_(255.0).unsqueeze(1).to(self.device)
                crop_tensor = torch.nn.functional.interpolate(
                    crop_tensor, size=(224, 224), mode="bilinear", align_corners=False
                )
                crop_tensor = (crop_tensor - 0.5) / 0.5
                with torch.inference_mode():
                    logits = self.crop_model(crop_tensor)
                    probs = torch.softmax(logits.float(), dim=-1)[:, 1].detach().cpu().numpy()
                crop_probs = [float(v) for v in probs]

            score = 0.0
            selected_index = None
            if crop_probs:
                eligible = [
                    i for i, det in enumerate(det_scores)
                    if self.detector_score_filter <= 0.0 or float(det) >= self.detector_score_filter
                ]
                if eligible:
                    selected_index = max(eligible, key=lambda i: crop_probs[i])
                    score = float(crop_probs[selected_index])
            label = "lesion" if score >= self.threshold else "nonlesion"
            predicted_index = 1 if label == "lesion" else 0
            confidence = score if label == "lesion" else (1.0 - score)

            proposals = []
            for rank, (box, det) in enumerate(zip(boxes, det_scores)):
                x1, y1, x2, y2 = [float(v) for v in box]
                x1c = float(np.clip(x1, 0, width))
                y1c = float(np.clip(y1, 0, height))
                x2c = float(np.clip(x2, 0, width))
                y2c = float(np.clip(y2, 0, height))
                p = float(crop_probs[rank]) if rank < len(crop_probs) else 0.0
                proposals.append(
                    {
                        "rank": rank + 1,
                        "box": [round(x1c, 1), round(y1c, 1), round(x2c, 1), round(y2c, 1)],
                        "xywh": [round(x1c, 1), round(y1c, 1), round(max(0.0, x2c - x1c), 1), round(max(0.0, y2c - y1c), 1)],
                        "detector_score": round(float(det), 4),
                        "lesion_probability": round(p, 4),
                        "passes_detector_filter": bool(
                            self.detector_score_filter <= 0.0 or float(det) >= self.detector_score_filter
                        ),
                        "used_for_gate": bool(selected_index == rank),
                    }
                )

            verification = self._verify(score, label, raw_u8, len(proposals))
            roi_gate = {
                "enabled": True,
                "score": round(score, 4),
                "threshold": round(self.threshold, 4),
                "topk": self.topk,
                "crop_size": self.crop_size,
                "detector_score_filter": self.detector_score_filter,
                "selected_index": selected_index,
                "proposals": proposals,
                "fse_applied": self.apply_fse,
                "note": (
                    "Proposed ROIs from CADICA-trained FCOS localizer (top-3 by detector score); lesion "
                    "probabilities from ROI Swin crop classifier; frame score = max crop probability among "
                    "proposals with detector score >= %.2f (validation-selected fusion); gate threshold "
                    "tuned on validation only." % self.detector_score_filter
                ),
            }
            return {
                "predicted_index": predicted_index,
                "predicted_class": label,
                "confidence": float(confidence),
                "probabilities": {"nonlesion": float(1.0 - score), "lesion": float(score)},
                "threshold": float(self.threshold),
                "apply_fse": self.apply_fse,
                "roi_gate": roi_gate,
                "verification": verification,
            }
