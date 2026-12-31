"""Full processed CADICA coverage tests (run when Step 3.2 artifacts exist)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data.screening_dataset import ScreeningDataConfig, build_screening_bundle
from src.training.screening.setup import build_datasets_from_bundle, validate_loader_counts
from src.training.screening import make_dataloader
from src.utils.config import PROJECT_ROOT, load_config, load_dataset_config

PROCESSED_INDEX = (
    PROJECT_ROOT / "data" / "processed" / "CADICA" / "metadata" / "preprocessing_index.json"
)
pytestmark = pytest.mark.skipif(
    not PROCESSED_INDEX.is_file(),
    reason="Full Step 3.2 CADICA preprocessing artifacts are not present.",
)


def _bundle():
    return build_screening_bundle(
        ScreeningDataConfig.from_configs(
            load_dataset_config(),
            load_config("model"),
            load_config("training"),
            pipeline_config=load_config("pipeline"),
            source_name="CADICA",
        )
    )


def test_full_processed_cadica_counts_and_split_integrity():
    bundle = _bundle()
    assert len(bundle.samples) == 6126
    assert bundle.skipped == []
    assert len(bundle.subset("train")) == 4411
    assert len(bundle.subset("val")) == 681
    assert len(bundle.subset("test")) == 1034
    assert bundle.split_summary["integrity"]["leakage_detected"] is False
    assert bundle.split_summary["integrity"]["train_val_patient_overlap"] == []
    assert bundle.split_summary["integrity"]["test_train_val_patient_overlap"] == []
    assert bundle.class_distribution["train"] == {"nonlesion": 1739, "lesion": 2672}
    assert bundle.class_distribution["val"] == {"nonlesion": 85, "lesion": 596}
    assert bundle.class_distribution["test"] == {"nonlesion": 306, "lesion": 728}
    assert bundle.patient_counts == {"train": 29, "val": 5, "test": 8}


def test_full_training_config_has_no_sample_limits():
    screening = load_config("training")["screening"]
    assert "max_train_samples" not in screening
    assert "max_val_samples" not in screening
    assert screening["use_class_weights"] is True
    assert screening["decision_threshold"] == 0.5
    assert screening["early_stopping_patience"] is not None


def test_full_dataloader_counts_match():
    bundle = _bundle()
    datasets = build_datasets_from_bundle(bundle, seed=42)
    loaders = {
        split: make_dataloader(datasets[split], 128, 0, shuffle=False, seed=42)
        for split in ("train", "val", "test")
    }
    result = validate_loader_counts(
        {split: len(datasets[split].samples) for split in ("train", "val", "test")},
        loaders,
        allow_smoke=False,
    )
    assert result["mismatches"] == []
