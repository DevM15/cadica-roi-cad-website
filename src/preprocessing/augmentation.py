"""Training-only random augmentation utilities for images and annotations.

Defaults follow the engineering specification: translation ±25 px, rotation ±25°,
scale 0.8x–1.7x. Validation/test splits always receive identity transforms.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Iterable

import cv2
import numpy as np

from src.data.dataset_loader import Annotation
from src.preprocessing.annotations import transform_annotations


@dataclass
class AugmentationConfig:
    translation_px: float = 25.0
    rotation_deg: float = 25.0
    scale_min: float = 0.8
    scale_max: float = 1.7
    probability: float = 1.0
    fill_value: int = 0

    def __post_init__(self) -> None:
        if self.translation_px < 0:
            raise ValueError("translation_px must be non-negative")
        if self.rotation_deg < 0:
            raise ValueError("rotation_deg must be non-negative")
        if self.scale_min <= 0 or self.scale_max <= 0:
            raise ValueError("scale bounds must be positive")
        if self.scale_min > self.scale_max:
            raise ValueError("scale_min must be <= scale_max")
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("probability must be in [0, 1]")

    @classmethod
    def from_mapping(cls, mapping: dict[str, Any] | None = None, **overrides: Any) -> "AugmentationConfig":
        data = dict(mapping or {})
        data.update(overrides)
        return cls(
            translation_px=float(data.get("translation_px", 25.0)),
            rotation_deg=float(data.get("rotation_deg", 25.0)),
            scale_min=float(data.get("scale_min", 0.8)),
            scale_max=float(data.get("scale_max", 1.7)),
            probability=float(data.get("probability", 1.0)),
            fill_value=int(data.get("fill_value", 0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "translation_px": self.translation_px,
            "rotation_deg": self.rotation_deg,
            "scale_min": self.scale_min,
            "scale_max": self.scale_max,
            "probability": self.probability,
            "fill_value": self.fill_value,
        }


def transform_image_and_annotations(
    image: np.ndarray,
    annotations: Iterable[Annotation] | None,
    matrix: np.ndarray,
    fill_value: int = 0,
) -> tuple[np.ndarray, list[Annotation]]:
    """Apply one affine matrix to both image pixels and annotations."""
    array = np.asarray(image)
    height, width = array.shape[:2]
    transformed_image = cv2.warpAffine(
        array,
        matrix.astype(np.float32),
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=fill_value,
    )
    transformed_annotations = transform_annotations(
        annotations or [], matrix, (width, height)
    )
    return transformed_image, transformed_annotations


class TrainingAugmenter:
    """Seeded random augmentation for training only."""

    TRAINING_SPLITS = {"train", "training"}

    def __init__(
        self,
        config: AugmentationConfig | dict[str, Any] | None = None,
        seed: int | None = 42,
        **overrides: Any,
    ) -> None:
        if isinstance(config, AugmentationConfig):
            data = config.to_dict()
            data.update(overrides)
            self.config = AugmentationConfig.from_mapping(data)
        else:
            self.config = AugmentationConfig.from_mapping(config, **overrides)
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def sample_parameters(self) -> dict[str, float]:
        return {
            "angle": float(self.rng.uniform(-self.config.rotation_deg, self.config.rotation_deg)),
            "scale": float(self.rng.uniform(self.config.scale_min, self.config.scale_max)),
            "tx": float(self.rng.uniform(-self.config.translation_px, self.config.translation_px)),
            "ty": float(self.rng.uniform(-self.config.translation_px, self.config.translation_px)),
        }

    @staticmethod
    def build_matrix(
        image_shape: tuple[int, ...], parameters: dict[str, float]
    ) -> np.ndarray:
        height, width = int(image_shape[0]), int(image_shape[1])
        center = ((width - 1) / 2.0, (height - 1) / 2.0)
        matrix = cv2.getRotationMatrix2D(
            center, float(parameters["angle"]), float(parameters["scale"])
        )
        matrix[0, 2] += float(parameters["tx"])
        matrix[1, 2] += float(parameters["ty"])
        return matrix.astype(np.float32)

    def augment(
        self,
        image: np.ndarray,
        annotations: Iterable[Annotation] | None = None,
        split: str = "train",
    ) -> tuple[np.ndarray, list[Annotation], dict[str, Any]]:
        """Augment a training sample; identity for validation/test.

        Returns (image, transformed_annotations, info). The same matrix is applied
        to the image and all annotations.
        """
        split_name = str(split).lower()
        if split_name not in self.TRAINING_SPLITS:
            return (
                np.asarray(image).copy(),
                copy.deepcopy(list(annotations or [])),
                {
                    "applied": False,
                    "reason": "augmentation is training-only",
                    "split": split_name,
                },
            )

        if self.rng.random() > self.config.probability:
            return (
                np.asarray(image).copy(),
                copy.deepcopy(list(annotations or [])),
                {"applied": False, "reason": "probability", "split": split_name},
            )

        parameters = self.sample_parameters()
        matrix = self.build_matrix(np.asarray(image).shape, parameters)
        transformed_image, transformed_annotations = transform_image_and_annotations(
            np.asarray(image),
            annotations,
            matrix,
            fill_value=self.config.fill_value,
        )
        return (
            transformed_image,
            transformed_annotations,
            {
                "applied": True,
                "split": split_name,
                "parameters": parameters,
                "matrix": matrix.tolist(),
            },
        )
