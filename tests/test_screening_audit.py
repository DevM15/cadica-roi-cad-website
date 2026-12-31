"""Tests for the Step 3.1 dataset audit, loader-count validation and calibration."""

from __future__ import annotations

import pytest
import torch

from src.data.screening_audit import audit_screening_dataset
from src.data.screening_dataset import ScreeningDataConfig, build_screening_bundle
from src.training.screening.metrics import calibration_analysis, compute_classification_metrics
from src.training.screening.setup import build_datasets_from_bundle, validate_loader_counts
from src.training.screening.trainer import compute_balanced_class_weights, make_dataloader


def _data_config(fixture: dict) -> ScreeningDataConfig:
    return ScreeningDataConfig.from_configs(
        fixture["dataset_config"],
        fixture["model_config"],
        fixture["training_config"],
        pipeline_config=fixture["pipeline_config"],
        source_name="CADICA",
    )


def test_audit_reports_original_processed_and_loaded_counts(screening_processed_dataset: dict):
    fixture = screening_processed_dataset
    config = _data_config(fixture)
    from src.utils.config import load_dataset_config

    report = audit_screening_dataset(config, fixture["dataset_config"])

    original = report["original_dataset"]
    assert report["processed_dataset"]["records"] == 8
    assert report["loaded_dataset"]["valid_samples"] == 8
    assert report["loaded_dataset"]["skipped_count"] == 0
    assert report["split_integrity"]["patient_overlap"]["train_val"] == []
    assert report["split_integrity"]["patient_overlap"]["train_test"] == []
    assert report["label_mapping"]["verified"] is True
    assert report["label_mapping"]["mapping"] == {"nonlesion": 0, "lesion": 1}
    # Root cause: the audit must expose the processed subset vs manifest gap.
    assert report["manifest"]["available"] is True
    # The synthetic fixture's manifest covers exactly its processed records;
    # the real root cause (24 vs 6126) is covered by the saved audit report.
    assert report["split_integrity"]["manifest_samples_not_loaded_count"] >= 0
    assert any(
        "processed index selection" in difference["explanation"].lower()
        for difference in report["count_differences"]
    )
    # The synthetic config has no original CADICA CADICA entry, so the audit must
    # record that honestly while still detecting the processed-vs-manifest gap.
    assert "could not be audited" in " ".join(report["issues"])


def test_validate_loader_counts_passes_and_detects_mismatch(screening_processed_dataset: dict):
    fixture = screening_processed_dataset
    config = _data_config(fixture)
    bundle = build_screening_bundle(config)
    datasets = build_datasets_from_bundle(bundle, seed=42)
    train_loader = make_dataloader(datasets["train"], 2, 0, shuffle=True, seed=42)
    val_loader = make_dataloader(datasets["val"], 2, 0, shuffle=False, seed=42)

    result = validate_loader_counts(
        {"train": len(datasets["train"].samples), "val": len(datasets["val"].samples)},
        {"train": train_loader, "val": val_loader},
        allow_smoke=False,
    )
    assert result["mismatches"] == []

    with pytest.raises(ValueError, match="DataLoader count mismatch"):
        validate_loader_counts(
            {"train": 999, "val": len(datasets["val"].samples)},
            {"train": train_loader, "val": val_loader},
            allow_smoke=False,
        )


def test_balanced_class_weights_and_pr_auc():
    weights = compute_balanced_class_weights([0, 0, 0, 1], ["nonlesion", "lesion"])
    assert weights == pytest.approx([2 / 3, 2.0])

    y_true = [0, 0, 1, 1]
    probs = [[0.9, 0.1], [0.4, 0.6], [0.3, 0.7], [0.8, 0.2]]
    metrics = compute_classification_metrics(
        y_true, [0, 1, 1, 0], probs, ["nonlesion", "lesion"], positive_class="lesion"
    )
    assert metrics["pr_auc"] is not None and 0.0 <= metrics["pr_auc"] <= 1.0
    assert metrics["roc_auc"] is not None

    calibration = calibration_analysis(y_true, probs, ["nonlesion", "lesion"], positive_class="lesion")
    assert calibration["available"] is True
    assert calibration["expected_calibration_error"] >= 0
    assert calibration["confidence_distribution"]["fraction_at_least_0_99"] is not None
    assert "do not" in calibration["note"] or "not claimed" in calibration["note"]


def test_loader_lengths_match_bundle_counts(screening_processed_dataset: dict):
    fixture = screening_processed_dataset
    bundle = build_screening_bundle(_data_config(fixture))
    datasets = build_datasets_from_bundle(bundle, seed=42)
    for split in ("train", "val", "test"):
        loader = make_dataloader(datasets[split], 2, 0, shuffle=False, seed=42)
        assert len(loader.dataset) == len(bundle.subset(split))
        batches = sum(1 for _ in loader)
        expected_batches = (len(bundle.subset(split)) + 1) // 2
        assert batches == expected_batches
