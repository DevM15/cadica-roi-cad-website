"""Dataset integration for Step 3 keyframe screening.

Label source policy:
- CADICA selected keyframes provide genuine binary lesion / non-lesion video labels.
- Paper 4 (SFAG-DeepLabv3+) defines screening as coronary vs non-coronary angiography;
  that target is not available in the local CADICA/ARCADE data and CSH is absent.
- ARCADE stenosis/syntax annotations are segmentation labels and are NOT converted
  into screening classes.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.preprocessing.augmentation import AugmentationConfig, TrainingAugmenter
from src.preprocessing.fse import to_grayscale
from src.preprocessing.pipeline import ImageLoadError, load_image, probe_image
from src.utils.config import resolve_path


class ScreeningDatasetError(RuntimeError):
    """Raised when screening data cannot be built or is structurally invalid."""


class UnsupportedScreeningLabelSource(ScreeningDatasetError):
    """Raised when a dataset has no genuine, documented screening labels."""


@dataclass
class ScreeningTransformConfig:
    image_size: tuple[int, int] = (224, 224)  # (height, width)
    in_chans: int = 1
    normalize: bool = True
    mean: tuple[float, ...] = (0.5,)
    std: tuple[float, ...] = (0.5,)

    def __post_init__(self) -> None:
        self.image_size = (int(self.image_size[0]), int(self.image_size[1]))
        if self.image_size[0] <= 0 or self.image_size[1] <= 0:
            raise ValueError("image_size must be positive [height, width]")
        self.in_chans = int(self.in_chans)
        if self.in_chans <= 0:
            raise ValueError("in_chans must be positive")
        self.mean = tuple(float(value) for value in self.mean)
        self.std = tuple(float(value) for value in self.std)
        if len(self.mean) == 1:
            self.mean = self.mean * self.in_chans
        if len(self.std) == 1:
            self.std = self.std * self.in_chans
        if len(self.mean) != self.in_chans or len(self.std) != self.in_chans:
            raise ValueError(
                f"mean/std must have length 1 or in_chans={self.in_chans}; "
                f"got {len(self.mean)} / {len(self.std)}"
            )
        if any(value <= 0 for value in self.std):
            raise ValueError("normalization std values must be positive")

    @classmethod
    def from_configs(
        cls,
        model_config: dict[str, Any],
        training_config: dict[str, Any],
    ) -> "ScreeningTransformConfig":
        screening_model = model_config.get("stages", {}).get("screening", {}) or {}
        transform_block = (training_config.get("screening", {}) or {}).get("transform", {}) or {}
        normalize = transform_block.get("normalize", True)
        if isinstance(normalize, bool):
            normalize_flag = normalize
        else:
            normalize_flag = str(normalize).lower() not in {"none", "false", "0"}
        mean = transform_block.get("mean", [0.5])
        std = transform_block.get("std", [0.5])
        if not isinstance(mean, (list, tuple)):
            mean = [mean]
        if not isinstance(std, (list, tuple)):
            std = [std]
        return cls(
            image_size=tuple(screening_model.get("image_size", (224, 224))),
            in_chans=int(screening_model.get("in_chans", 1)),
            normalize=normalize_flag,
            mean=tuple(mean),
            std=tuple(std),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_size": list(self.image_size),
            "in_chans": self.in_chans,
            "normalize": self.normalize,
            "mean": list(self.mean),
            "std": list(self.std),
        }


class ScreeningImageTransform:
    """Deterministic grayscale resize + normalization used for train/val/test and inference."""

    def __init__(self, config: ScreeningTransformConfig) -> None:
        self.config = config
        self.mean = np.asarray(config.mean, dtype=np.float32).reshape(-1, 1, 1)
        self.std = np.asarray(config.std, dtype=np.float32).reshape(-1, 1, 1)

    def transform_array(self, image: np.ndarray) -> torch.Tensor:
        array = np.asarray(image)
        if array.ndim == 3:
            array = to_grayscale(array, channel_order="bgr")
        if array.ndim != 2:
            raise ScreeningDatasetError(f"Expected a 2-D or 3-D image array, got shape {array.shape}")
        if array.size == 0:
            raise ScreeningDatasetError("Empty image array")
        if array.dtype == np.uint8:
            array = array.astype(np.float32) / 255.0
        elif np.issubdtype(array.dtype, np.floating):
            array = array.astype(np.float32)
            if not np.isfinite(array).all() or array.min() < 0.0 or array.max() > 1.0:
                raise ScreeningDatasetError("Floating images must be finite and in [0, 1]")
        else:
            raise ScreeningDatasetError(f"Unsupported image dtype: {array.dtype}")

        target_height, target_width = self.config.image_size
        if array.shape != (target_height, target_width):
            array = cv2.resize(
                array,
                (target_width, target_height),
                interpolation=cv2.INTER_LINEAR,
            )
        tensor = array[np.newaxis, :, :]
        if self.config.in_chans > 1:
            tensor = np.repeat(tensor, self.config.in_chans, axis=0)
        if self.config.normalize:
            tensor = (tensor - self.mean) / self.std
        return torch.from_numpy(np.ascontiguousarray(tensor)).float()

    def load_processed_image(self, path: Path | str) -> torch.Tensor:
        try:
            image = load_image(path, grayscale=True)
        except ImageLoadError as exc:
            raise ScreeningDatasetError(f"Failed to load image {path}: {exc}") from exc
        return self.transform_array(image)


@dataclass
class ScreeningDataConfig:
    source_name: str
    processed_index: Path
    processed_root: Path
    split_manifest: Path | None
    label_field: str
    label_mapping: dict[str, int]
    class_names: list[str]
    validation_fraction: float
    seed: int
    transform: ScreeningTransformConfig
    augmentation: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.processed_index = resolve_path(self.processed_index)
        self.processed_root = resolve_path(self.processed_root)
        if self.split_manifest is not None:
            self.split_manifest = resolve_path(self.split_manifest)
        self.class_names = [str(name) for name in self.class_names]
        self.label_mapping = {str(key): int(value) for key, value in self.label_mapping.items()}
        if set(self.label_mapping) != set(self.class_names):
            raise ValueError(
                f"label_mapping keys {sorted(self.label_mapping)} must match classes {sorted(self.class_names)}"
            )
        for name in self.class_names:
            expected_index = self.class_names.index(name)
            if self.label_mapping[name] != expected_index:
                raise ValueError(
                    f"label_mapping[{name!r}]={self.label_mapping[name]} must equal class index {expected_index}"
                )
        self.validation_fraction = float(self.validation_fraction)
        if not 0.0 <= self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be in [0, 1)")

    @classmethod
    def from_configs(
        cls,
        dataset_config: dict[str, Any],
        model_config: dict[str, Any],
        training_config: dict[str, Any],
        pipeline_config: dict[str, Any] | None = None,
        source_name: str = "CADICA",
    ) -> "ScreeningDataConfig":
        pipeline_config = pipeline_config or {}
        screening = dataset_config.get("screening", {}) or {}
        sources = screening.get("sources", {}) or {}
        source = sources.get(source_name)
        if source is None:
            raise UnsupportedScreeningLabelSource(
                f"No screening source '{source_name}' configured in configs/dataset.yaml"
            )
        if not source.get("enabled", False):
            reason = source.get("reason", "source disabled")
            raise UnsupportedScreeningLabelSource(
                f"Screening source '{source_name}' is disabled: {reason}"
            )
        if "label_field" not in source or "label_mapping" not in source:
            reason = source.get(
                "reason",
                "no documented genuine screening label mapping available",
            )
            raise UnsupportedScreeningLabelSource(
                f"Screening source '{source_name}' has no label mapping: {reason}"
            )

        model_screening = model_config.get("stages", {}).get("screening", {}) or {}
        class_names = [str(name) for name in model_screening.get("classes", [])]
        if not class_names:
            raise ScreeningDatasetError("No screening classes defined in configs/model.yaml")

        if "processed_root" in source:
            processed_root = resolve_path(source["processed_root"])
        else:
            processed_root = resolve_path(
                pipeline_config.get("preprocessing", {})
                .get("output", {})
                .get("output_root")
                or pipeline_config.get("data", {}).get("processed_dir")
                or dataset_config.get("processed", {}).get("root", "data/processed")
            )
        processed_index = resolve_path(
            source.get(
                "processed_index",
                processed_root / source_name / "metadata" / "preprocessing_index.json",
            )
        )
        split_manifest = source.get("split_manifest")
        split_manifest_path = resolve_path(split_manifest) if split_manifest else None
        training_screening = training_config.get("screening", {}) or {}
        validation_fraction = float(
            screening.get(
                "validation_fraction",
                training_screening.get("validation_fraction", 0.15),
            )
        )
        seed = int(training_screening.get("seed", training_config.get("seed", 42)))
        augmentation = pipeline_config.get("preprocessing", {}).get("augmentation")
        return cls(
            source_name=source_name,
            processed_index=processed_index,
            processed_root=processed_root,
            split_manifest=split_manifest_path,
            label_field=str(source["label_field"]),
            label_mapping=dict(source["label_mapping"]),
            class_names=class_names,
            validation_fraction=validation_fraction,
            seed=seed,
            transform=ScreeningTransformConfig.from_configs(model_config, training_config),
            augmentation=augmentation,
        )


@dataclass
class ScreeningSample:
    sample_id: str
    image_path: str
    label_index: int
    label_name: str
    patient_id: str
    video_id: str | None
    split: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "image_path": self.image_path,
            "label_index": self.label_index,
            "label_name": self.label_name,
            "patient_id": self.patient_id,
            "video_id": self.video_id,
            "split": self.split,
            "metadata": self.metadata,
        }


def _load_split_manifest(path: Path | None) -> dict[str, str]:
    if path is None or not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    lookup: dict[str, str] = {}
    for split_name in ("train", "test"):
        for entry in payload.get("splits", {}).get(split_name, []):
            sample_id = entry.get("sample_id")
            if sample_id:
                lookup[str(sample_id)] = split_name
    return lookup


@dataclass
class ScreeningDatasetBundle:
    config: ScreeningDataConfig
    samples: list[ScreeningSample]
    skipped: list[dict[str, Any]]
    class_distribution: dict[str, dict[str, int]]
    patient_counts: dict[str, int]
    split_summary: dict[str, Any]
    issues: list[str]

    def subset(self, split: str) -> list[ScreeningSample]:
        return [sample for sample in self.samples if sample.split == split]

    def to_report(self) -> dict[str, Any]:
        return {
            "source_name": self.config.source_name,
            "processed_index": str(self.config.processed_index),
            "processed_root": str(self.config.processed_root),
            "split_manifest": str(self.config.split_manifest) if self.config.split_manifest else None,
            "label_field": self.config.label_field,
            "label_mapping": self.config.label_mapping,
            "class_names": self.config.class_names,
            "validation_fraction": self.config.validation_fraction,
            "seed": self.config.seed,
            "transform": self.config.transform.to_dict(),
            "valid_samples": len(self.samples),
            "skipped_count": len(self.skipped),
            "skipped_by_reason": dict(Counter(item["reason"] for item in self.skipped)),
            "skipped": self.skipped,
            "class_distribution": self.class_distribution,
            "patient_counts": self.patient_counts,
            "split_summary": self.split_summary,
            "issues": self.issues,
        }


class ScreeningDataset(Dataset):
    """PyTorch dataset yielding image tensors, integer labels and sample indices."""

    def __init__(
        self,
        samples: list[ScreeningSample],
        transform_config: ScreeningTransformConfig,
        augmentation_config: dict[str, Any] | None = None,
        seed: int = 42,
    ) -> None:
        self.samples = list(samples)
        self.transform_config = transform_config
        self.transform = ScreeningImageTransform(transform_config)
        self.augmenter: TrainingAugmenter | None = None
        if augmentation_config and bool(augmentation_config.get("enabled", False)):
            aug_data = dict(augmentation_config)
            self.augmenter = TrainingAugmenter(
                AugmentationConfig.from_mapping(aug_data),
                seed=seed,
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.samples[index]
        try:
            image = load_image(sample.image_path, grayscale=True)
        except ImageLoadError as exc:
            raise ScreeningDatasetError(
                f"Failed to load screening sample {sample.sample_id}: {exc}"
            ) from exc
        if self.augmenter is not None and sample.split == "train":
            image, _, _ = self.augmenter.augment(image, annotations=None, split="train")
        tensor = self.transform.transform_array(image)
        return {
            "image": tensor,
            "label": torch.tensor(sample.label_index, dtype=torch.long),
            "index": torch.tensor(index, dtype=torch.long),
        }


def build_screening_bundle(config: ScreeningDataConfig) -> ScreeningDatasetBundle:
    """Load processed Step 2 records, map genuine labels and derive patient-level splits."""
    if not config.processed_index.is_file():
        raise ScreeningDatasetError(
            f"Processed screening index not found: {config.processed_index}. "
            "Run Step 2 preprocessing first."
        )
    try:
        payload = json.loads(config.processed_index.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ScreeningDatasetError(f"Invalid processed index {config.processed_index}: {exc}") from exc
    records = payload.get("records", [])
    split_lookup = _load_split_manifest(config.split_manifest)
    issues: list[str] = []
    if config.split_manifest is None or not config.split_manifest.is_file():
        issues.append(
            "Step 1 split manifest not found; using split values stored in the processed index."
        )
    elif not split_lookup:
        issues.append("Step 1 split manifest contained no sample entries.")

    skipped: list[dict[str, Any]] = []
    valid: list[ScreeningSample] = []

    for record in records:
        sample_id = str(record.get("sample_id", ""))
        labels = record.get("labels", {}) or {}
        label_value = labels.get(config.label_field)
        if label_value is None or str(label_value) not in config.label_mapping:
            skipped.append(
                {
                    "sample_id": sample_id,
                    "reason": "unknown_or_missing_label",
                    "detail": f"{config.label_field}={label_value!r}",
                }
            )
            continue
        label_name = str(label_value)
        label_index = config.label_mapping[label_name]

        patient_id = record.get("patient_id")
        if patient_id is None or str(patient_id).strip() == "":
            skipped.append(
                {"sample_id": sample_id, "reason": "missing_patient_id", "detail": None}
            )
            continue
        patient_id = str(patient_id)

        relpath = record.get("processed_relpath")
        if not relpath:
            skipped.append(
                {"sample_id": sample_id, "reason": "missing_processed_path", "detail": None}
            )
            continue
        image_path = config.processed_root / Path(relpath)
        if not image_path.is_file():
            skipped.append(
                {
                    "sample_id": sample_id,
                    "reason": "missing_image",
                    "detail": str(image_path),
                }
            )
            continue
        try:
            probe_image(image_path)
        except ImageLoadError as exc:
            skipped.append(
                {
                    "sample_id": sample_id,
                    "reason": "corrupted_image",
                    "detail": str(exc),
                }
            )
            continue

        manifest_split = split_lookup.get(sample_id)
        record_split = record.get("split")
        if manifest_split:
            if record_split in {"train", "test"} and record_split != manifest_split:
                raise ScreeningDatasetError(
                    f"Split mismatch for {sample_id}: Step 1 manifest={manifest_split}, "
                    f"processed index={record_split}"
                )
            split = manifest_split
        elif record_split in {"train", "test"}:
            split = record_split
        else:
            skipped.append(
                {
                    "sample_id": sample_id,
                    "reason": "missing_split",
                    "detail": f"manifest={manifest_split!r}, record={record_split!r}",
                }
            )
            continue

        video_id = record.get("video_id")
        metadata = {
            "original_split": record_split,
            "source_split": record.get("source_split"),
            "video_label": labels.get("video_label"),
            "has_lesion_annotations": labels.get("has_lesion_annotations"),
            "frame_id": record.get("frame_id"),
        }
        valid.append(
            ScreeningSample(
                sample_id=sample_id,
                image_path=str(image_path),
                label_index=label_index,
                label_name=label_name,
                patient_id=patient_id,
                video_id=str(video_id) if video_id is not None else None,
                split=split,
                metadata=metadata,
            )
        )

    # Verify Step 1 patient separation before deriving validation patients.
    train_pool_patients = sorted({s.patient_id for s in valid if s.split == "train"})
    test_patients = sorted({s.patient_id for s in valid if s.split == "test"})
    overlap = sorted(set(train_pool_patients) & set(test_patients))
    if overlap:
        raise ScreeningDatasetError(
            f"Patient leakage between Step 1 train and test splits: {overlap}"
        )

    val_patients: list[str] = []
    train_patients = list(train_pool_patients)
    if config.validation_fraction > 0 and len(train_pool_patients) >= 2:
        n_val = max(
            1,
            min(
                len(train_pool_patients) - 1,
                int(round(len(train_pool_patients) * config.validation_fraction)),
            ),
        )
        shuffled = list(train_pool_patients)
        random.Random(config.seed).shuffle(shuffled)
        val_patients = sorted(shuffled[:n_val])
        train_patients = sorted(shuffled[n_val:])
    elif config.validation_fraction > 0 and len(train_pool_patients) == 1:
        issues.append(
            "Validation split is empty: only one training patient is available; "
            "lower validation_fraction or add processed samples."
        )
        train_patients = list(train_pool_patients)

    val_patient_set = set(val_patients)
    for sample in valid:
        if sample.split == "train" and sample.patient_id in val_patient_set:
            sample.split = "val"

    train_patients_final = sorted({s.patient_id for s in valid if s.split == "train"})
    val_patients_final = sorted({s.patient_id for s in valid if s.split == "val"})
    test_patients_final = sorted({s.patient_id for s in valid if s.split == "test"})
    if set(train_patients_final) & set(val_patients_final):
        raise ScreeningDatasetError("Patient leakage between train and validation splits")
    if set(test_patients_final) & (set(train_patients_final) | set(val_patients_final)):
        raise ScreeningDatasetError("Patient leakage between test and train/validation splits")

    class_distribution = {
        split: {name: 0 for name in config.class_names}
        for split in ("train", "val", "test")
    }
    for sample in valid:
        class_distribution[sample.split][sample.label_name] += 1

    patient_counts = {
        split: len({s.patient_id for s in valid if s.split == split})
        for split in ("train", "val", "test")
    }
    split_summary = {
        "source_name": config.source_name,
        "seed": config.seed,
        "validation_fraction": config.validation_fraction,
        "step1_split_manifest": str(config.split_manifest) if config.split_manifest else None,
        "train_patients": train_patients_final,
        "val_patients": val_patients_final,
        "test_patients": test_patients_final,
        "patient_counts": patient_counts,
        "sample_counts": {
            split: sum(1 for sample in valid if sample.split == split)
            for split in ("train", "val", "test")
        },
        "class_distribution": class_distribution,
        "integrity": {
            "train_val_patient_overlap": sorted(
                set(train_patients_final) & set(val_patients_final)
            ),
            "test_train_val_patient_overlap": sorted(
                set(test_patients_final) & (set(train_patients_final) | set(val_patients_final))
            ),
            "leakage_detected": bool(
                set(train_patients_final) & set(val_patients_final)
                or set(test_patients_final)
                & (set(train_patients_final) | set(val_patients_final))
            ),
        },
    }

    return ScreeningDatasetBundle(
        config=config,
        samples=valid,
        skipped=skipped,
        class_distribution=class_distribution,
        patient_counts=patient_counts,
        split_summary=split_summary,
        issues=issues,
    )


def inspect_screening_label_sources(dataset_config: dict[str, Any]) -> dict[str, Any]:
    """Report which configured sources genuinely support the screening task."""
    sources = (dataset_config.get("screening", {}) or {}).get("sources", {}) or {}
    report: dict[str, Any] = {}
    for name, source in sources.items():
        mapping = source.get("label_mapping")
        report[name] = {
            "enabled": bool(source.get("enabled", False)),
            "screening_label_available": bool(source.get("enabled", False) and mapping),
            "label_field": source.get("label_field"),
            "label_mapping": mapping,
            "reason": source.get("reason"),
        }
    return report
