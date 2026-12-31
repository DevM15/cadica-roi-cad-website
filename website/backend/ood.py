"""Out-of-distribution (OOD) and selective-prediction checks for the demo API.

Network outputs are only returned as verified predictions for dataset samples that
have ground truth. For arbitrary uploads we expose an abstention status based on:
- input intensity / contrast sanity checks,
- cosine distance to a bank of training-set Swin features,
- max-probability and entropy thresholds.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OOD_PATH = PROJECT_ROOT / "website" / "data" / "ood_reference.npz"
DEFAULT_CONFIDENCE_THRESHOLD = 0.60
DEFAULT_ENTROPY_THRESHOLD = 0.66


class OODReference:
    """Feature-bank based OOD detector plus confidence/entropy abstention checks."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.available = False
        self.error: str | None = None
        self.feature_bank: np.ndarray | None = None
        self.distance_threshold = 0.5
        self.confidence_threshold = DEFAULT_CONFIDENCE_THRESHOLD
        self.entropy_threshold = DEFAULT_ENTROPY_THRESHOLD
        self.n_reference = 0
        resolved = Path(path) if path is not None else DEFAULT_OOD_PATH
        self.path = resolved
        if not resolved.is_file():
            self.error = (
                f"OOD reference file not found: {resolved}. "
                "Build it with scripts/build_ood_reference.py."
            )
            return
        try:
            data = np.load(resolved, allow_pickle=False)
            bank = np.asarray(data["feature_bank"], dtype=np.float32)
            if bank.ndim != 2 or bank.shape[0] == 0:
                raise ValueError("feature_bank must be a non-empty 2-D array")
            norms = np.linalg.norm(bank, axis=1, keepdims=True)
            bank = bank / np.maximum(norms, 1e-8)
            self.feature_bank = bank.astype(np.float32)
            self.n_reference = int(bank.shape[0])
            self.distance_threshold = float(data["distance_threshold"])
            self.confidence_threshold = float(
                data["confidence_threshold"] if "confidence_threshold" in data else DEFAULT_CONFIDENCE_THRESHOLD
            )
            self.entropy_threshold = float(
                data["entropy_threshold"] if "entropy_threshold" in data else DEFAULT_ENTROPY_THRESHOLD
            )
            self.available = True
        except Exception as exc:
            self.error = f"Failed to load OOD reference {resolved}: {exc}"

    @classmethod
    def from_env(cls) -> "OODReference":
        path = os.environ.get("CADICA_OOD_PATH") or str(DEFAULT_OOD_PATH)
        return cls(path)

    def embedding_distance(self, feature: np.ndarray | list[float] | None) -> float | None:
        if feature is None or self.feature_bank is None:
            return None
        vector = np.asarray(feature, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= 1e-8:
            return None
        similarity = self.feature_bank @ (vector / norm)
        return float(1.0 - float(np.max(similarity)))

    def verify(
        self,
        probabilities: dict[str, float],
        feature: np.ndarray | list[float] | None = None,
        image: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Return OOD/abstention verification payload for one prediction."""
        probs = {str(k): float(v) for k, v in (probabilities or {}).items()}
        confidence = max(probs.values()) if probs else 0.0
        entropy = float(
            -sum(p * math.log(p) for p in probs.values() if p > 0.0)
        )
        reasons: list[str] = []
        ood_reasons: set[str] = set()
        quality: dict[str, Any] = {}
        if image is not None:
            array = np.asarray(image)
            mean = float(array.mean())
            std = float(array.std())
            low, high = float(array.min()), float(array.max())
            quality = {
                "mean": round(mean, 2),
                "std": round(std, 2),
                "min": low,
                "max": high,
            }
            if mean < 5.0 or mean > 250.0 or (high - low) < 20.0:
                reasons.append("input_intensity_out_of_range")
                ood_reasons.add("input_intensity_out_of_range")
            if std < 8.0:
                reasons.append("input_low_contrast")
                ood_reasons.add("input_low_contrast")

        ood_score = self.embedding_distance(feature)
        ood_threshold = self.distance_threshold if self.available else None
        if ood_score is not None and self.available and ood_score > self.distance_threshold:
            reasons.append("embedding_distance_above_threshold")
            ood_reasons.add("embedding_distance_above_threshold")

        if confidence < self.confidence_threshold:
            reasons.append("low_confidence")
        if entropy > self.entropy_threshold:
            reasons.append("high_entropy")

        abstain = bool(reasons)
        if not abstain:
            status = "in_distribution"
        elif ood_reasons:
            status = "out_of_distribution"
        else:
            status = "uncertain"
        return {
            "status": status,
            "abstain": abstain,
            "reasons": reasons,
            "confidence": round(confidence, 4),
            "entropy": round(entropy, 4),
            "ood_score": None if ood_score is None else round(ood_score, 4),
            "ood_threshold": None if ood_threshold is None else round(ood_threshold, 4),
            "confidence_threshold": self.confidence_threshold,
            "entropy_threshold": self.entropy_threshold,
            "ood_reference_available": bool(self.available),
            "ood_reference_size": self.n_reference,
            "quality": quality,
            "note": (
                "Out-of-dataset images have no ground truth; verification requires external "
                "annotation. Abstained predictions must not be read as lesion/no-lesion calls."
            ),
        }
