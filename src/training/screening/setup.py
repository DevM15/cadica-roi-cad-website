"""Shared helpers for building Step 3 screening datasets, models and metadata."""

from __future__ import annotations

from typing import Any

from src.data.screening_dataset import (
    ScreeningDataConfig,
    ScreeningDataset,
    ScreeningDatasetBundle,
    ScreeningImageTransform,
    ScreeningTransformConfig,
    build_screening_bundle,
)
from src.models.screening import ScreeningModelConfig
from src.preprocessing.augmentation import AugmentationConfig, TrainingAugmenter  # noqa: F401  (re-exported for scripts)


def screening_model_config_from_configs(model_config: dict[str, Any]) -> ScreeningModelConfig:
    stage = (model_config.get("stages", {}) or {}).get("screening", {}) or {}
    return ScreeningModelConfig.from_mapping(stage)


def protected_screening_directories(config: Any) -> dict[str, Any]:
    """Return protected output dirs (Step 3.1 full-training artifacts are separate)."""
    return {
        "checkpoint_dir": config.checkpoint_dir / "step31_full",
        "report_dir": config.report_dir / "step31_full",
        "prediction_dir": config.prediction_dir / "step31_full",
        "log_dir": config.log_dir / "step31_full",
    }


def build_screening_bundle_from_configs(
    dataset_config: dict[str, Any],
    model_config: dict[str, Any],
    training_config: dict[str, Any],
    pipeline_config: dict[str, Any] | None = None,
    source_name: str = "CADICA",
) -> ScreeningDatasetBundle:
    data_config = ScreeningDataConfig.from_configs(
        dataset_config,
        model_config,
        training_config,
        pipeline_config=pipeline_config,
        source_name=source_name,
    )
    return build_screening_bundle(data_config)


def build_preprocessing_metadata(
    bundle: ScreeningDatasetBundle,
    pipeline_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pipeline_config = pipeline_config or {}
    return {
        "input_mode": "fse_processed",
        "source_name": bundle.config.source_name,
        "transform": bundle.config.transform.to_dict(),
        "fse": (pipeline_config.get("preprocessing", {}) or {}).get("fse"),
        "label_field": bundle.config.label_field,
        "label_mapping": bundle.config.label_mapping,
        "class_names": bundle.config.class_names,
        "note": (
            "Training consumes Step 2 FSE-processed grayscale images and applies resize "
            "plus normalization. For raw keyframes at inference, pass apply_fse=true."
        ),
    }


def validate_loader_counts(
    expected: dict[str, int], loaders: dict[str, Any], allow_smoke: bool = False
) -> dict[str, Any]:
    """Startup integrity check comparing bundle/dataset counts to DataLoader lengths."""
    report: dict[str, Any] = {}
    mismatches: list[str] = []
    for split, expected_count in expected.items():
        loader = loaders.get(split)
        actual = len(loader.dataset) if loader is not None else None
        report[split] = {"expected": int(expected_count), "actual": actual}
        if actual != int(expected_count):
            mismatches.append(f"{split}: expected {expected_count}, DataLoader has {actual}")
    if mismatches and not allow_smoke:
        raise ValueError(
            "DataLoader count mismatch at startup: " + "; ".join(mismatches)
        )
    return {"counts": report, "mismatches": mismatches, "allow_smoke": bool(allow_smoke)}


def build_datasets_from_bundle(
    bundle: ScreeningDatasetBundle,
    seed: int = 42,
    augmentation_config: dict[str, Any] | None = None,
    transform_config: ScreeningTransformConfig | None = None,
) -> dict[str, ScreeningDataset]:
    transform = transform_config or bundle.config.transform
    return {
        split: ScreeningDataset(
            bundle.subset(split),
            transform_config=transform,
            augmentation_config=augmentation_config if split == "train" else None,
            seed=seed,
        )
        for split in ("train", "val", "test")
    }


def transform_config_from_checkpoint(checkpoint: dict[str, Any]) -> ScreeningTransformConfig:
    preprocessing = checkpoint.get("preprocessing", {}) or {}
    transform = preprocessing.get("transform", preprocessing) or {}
    model_config = checkpoint.get("model_config", {}) or {}
    image_size = tuple(transform.get("image_size", model_config.get("image_size", [224, 224])))
    in_chans = int(transform.get("in_chans", model_config.get("in_chans", 1)))
    return ScreeningTransformConfig(
        image_size=image_size,
        in_chans=in_chans,
        normalize=bool(transform.get("normalize", True)),
        mean=tuple(transform.get("mean", [0.5])),
        std=tuple(transform.get("std", [0.5])),
    )
