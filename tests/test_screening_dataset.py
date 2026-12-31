"""Tests for Step 3 screening dataset integration, labels and patient-level splits."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from src.data.screening_dataset import (
    ScreeningDataConfig,
    ScreeningDataset,
    ScreeningDatasetError,
    ScreeningImageTransform,
    ScreeningTransformConfig,
    UnsupportedScreeningLabelSource,
    build_screening_bundle,
    inspect_screening_label_sources,
)


def make_config(fixture: dict, **overrides) -> ScreeningDataConfig:
    config = ScreeningDataConfig.from_configs(
        fixture["dataset_config"],
        fixture["model_config"],
        fixture["training_config"],
        pipeline_config=fixture["pipeline_config"],
        source_name="CADICA",
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def test_label_mapping_and_patient_level_splits(screening_processed_dataset: dict):
    config = make_config(screening_processed_dataset)
    assert config.class_names == ["nonlesion", "lesion"]
    assert config.label_mapping == {"nonlesion": 0, "lesion": 1}
    bundle = build_screening_bundle(config)

    assert len(bundle.samples) == 8
    assert bundle.skipped == []
    assert bundle.split_summary["integrity"]["leakage_detected"] is False
    assert bundle.split_summary["integrity"]["train_val_patient_overlap"] == []
    assert bundle.split_summary["integrity"]["test_train_val_patient_overlap"] == []

    train_patients = set(bundle.split_summary["train_patients"])
    val_patients = set(bundle.split_summary["val_patients"])
    test_patients = set(bundle.split_summary["test_patients"])
    assert train_patients and val_patients and test_patients
    assert train_patients.isdisjoint(val_patients)
    assert test_patients.isdisjoint(train_patients | val_patients)
    assert val_patients == {"p1"} or val_patients <= {"p1", "p2", "p3"}

    for sample in bundle.samples:
        assert sample.label_name in config.class_names
        assert sample.label_index == config.label_mapping[sample.label_name]
        assert sample.patient_id
        assert sample.video_id
        assert sample.split in {"train", "val", "test"}

    distribution = bundle.class_distribution
    for split in ("train", "val", "test"):
        assert sum(distribution[split].values()) == len(bundle.subset(split))
        assert set(distribution[split]) == set(config.class_names)
    assert sum(sum(values.values()) for values in distribution.values()) == 8


def test_validation_split_is_reproducible(screening_processed_dataset: dict):
    bundle_a = build_screening_bundle(make_config(screening_processed_dataset))
    bundle_b = build_screening_bundle(make_config(screening_processed_dataset))
    assert bundle_a.split_summary["val_patients"] == bundle_b.split_summary["val_patients"]
    assert [s.split for s in bundle_a.samples] == [s.split for s in bundle_b.samples]


def test_missing_corrupt_and_unlabelled_records_are_reported(
    screening_processed_dataset: dict, tmp_path: Path
):
    fixture = screening_processed_dataset
    index_path = fixture["processed_index"]
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    payload["records"].extend(
        [
            {
                "sample_id": "bad/missing_image",
                "patient_id": "p9",
                "video_id": "p9/v1",
                "split": "train",
                "processed_relpath": "CADICA/images/p9/missing.png",
                "labels": {"video_label": "lesion"},
            },
            {
                "sample_id": "bad/no_patient",
                "patient_id": None,
                "video_id": "v1",
                "split": "train",
                "processed_relpath": fixture["records"][0]["processed_relpath"],
                "labels": {"video_label": "lesion"},
            },
            {
                "sample_id": "bad/unknown_label",
                "patient_id": "p9",
                "video_id": "p9/v2",
                "split": "train",
                "processed_relpath": fixture["records"][0]["processed_relpath"],
                "labels": {"video_label": "unexpected"},
            },
            {
                "sample_id": "bad/corrupt_image",
                "patient_id": "p9",
                "video_id": "p9/v3",
                "split": "train",
                "processed_relpath": "CADICA/images/p9/corrupt.png",
                "labels": {"video_label": "lesion"},
            },
        ]
    )
    corrupt_path = fixture["processed_root"] / "CADICA" / "images" / "p9" / "corrupt.png"
    corrupt_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path.write_bytes(b"not an image")
    index_path.write_text(json.dumps(payload), encoding="utf-8")

    bundle = build_screening_bundle(make_config(fixture))
    reasons = {item["sample_id"]: item["reason"] for item in bundle.skipped}
    assert reasons["bad/missing_image"] == "missing_image"
    assert reasons["bad/no_patient"] == "missing_patient_id"
    assert reasons["bad/unknown_label"] == "unknown_or_missing_label"
    assert reasons["bad/corrupt_image"] == "corrupted_image"
    assert len(bundle.samples) == 8


def test_split_conflict_and_patient_leakage_raise(screening_processed_dataset: dict, tmp_path: Path):
    fixture = screening_processed_dataset
    manifest = json.loads(fixture["split_manifest"].read_text(encoding="utf-8"))
    manifest["splits"]["test"].append(
        {"sample_id": fixture["records"][0]["sample_id"], "group_id": "p1"}
    )
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(json.dumps(manifest), encoding="utf-8")
    config = make_config(fixture)
    config.split_manifest = bad_manifest
    with pytest.raises(ScreeningDatasetError, match="Split mismatch"):
        build_screening_bundle(config)

    payload = json.loads(fixture["processed_index"].read_text(encoding="utf-8"))
    # Put one p1 frame in test while p1/v2 remains in train to create patient leakage.
    payload["records"][0]["split"] = "test"
    bad_index = tmp_path / "bad_index.json"
    bad_index.write_text(json.dumps(payload), encoding="utf-8")
    config_2 = make_config(fixture, processed_index=bad_index, split_manifest=None)
    with pytest.raises(ScreeningDatasetError, match="Patient leakage"):
        build_screening_bundle(config_2)


def test_arcade_has_no_screening_labels_and_is_rejected(screening_processed_dataset: dict):
    fixture = screening_processed_dataset
    report = inspect_screening_label_sources(fixture["dataset_config"])
    assert report["CADICA"]["screening_label_available"] is True
    assert report["ARCADE"]["screening_label_available"] is False
    assert "segmentation" in report["ARCADE"]["reason"].lower()

    with pytest.raises(UnsupportedScreeningLabelSource, match="ARCADE"):
        ScreeningDataConfig.from_configs(
            fixture["dataset_config"],
            fixture["model_config"],
            fixture["training_config"],
            pipeline_config=fixture["pipeline_config"],
            source_name="ARCADE",
        )


def test_transform_and_dataset_item_shapes(screening_processed_dataset: dict):
    fixture = screening_processed_dataset
    config = make_config(fixture)
    bundle = build_screening_bundle(config)
    dataset = ScreeningDataset(bundle.subset("train"), config.transform)
    item = dataset[0]
    assert set(item) == {"image", "label", "index"}
    assert item["image"].shape == (1, 32, 32)
    assert item["image"].dtype == torch.float32
    assert item["label"].ndim == 0
    assert int(item["index"]) == 0

    transform_rgb = ScreeningImageTransform(
        ScreeningTransformConfig(
            image_size=(16, 20), in_chans=3, normalize=True, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)
        )
    )
    constant = torch.full((32, 48), 128, dtype=torch.uint8).numpy()
    tensor = transform_rgb.transform_array(constant)
    assert tensor.shape == (3, 16, 20)
    assert torch.allclose(tensor, torch.full_like(tensor, (128 / 255.0 - 0.5) / 0.5), atol=1e-4)

    transform_no_norm = ScreeningImageTransform(
        ScreeningTransformConfig(image_size=(16, 16), in_chans=1, normalize=False)
    )
    tensor_2 = transform_no_norm.transform_array(constant)
    assert tensor_2.shape == (1, 16, 16)
    assert torch.allclose(tensor_2, torch.full_like(tensor_2, 128 / 255.0), atol=1e-4)

    with pytest.raises(ScreeningDatasetError):
        transform_no_norm.transform_array(torch.zeros((2, 2, 2, 2), dtype=torch.uint8).numpy())
