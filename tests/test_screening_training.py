"""Tests for screening metrics, training loop, checkpointing and resume."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.screening_dataset import ScreeningDataConfig, ScreeningDataset, build_screening_bundle
from src.models.screening import SwinScreeningModel
from src.training.screening import (
    ScreeningTrainer,
    ScreeningTrainingConfig,
    TrainingError,
    TrainingOOMError,
    compute_classification_metrics,
    make_dataloader,
    render_metrics_markdown,
)
from src.training.screening.setup import (
    build_datasets_from_bundle,
    build_preprocessing_metadata,
    screening_model_config_from_configs,
)


def build_trainer(fixture: dict, epochs: int = 2, resume_from: str | None = None):
    data_config = ScreeningDataConfig.from_configs(
        fixture["dataset_config"],
        fixture["model_config"],
        fixture["training_config"],
        pipeline_config=fixture["pipeline_config"],
        source_name="CADICA",
    )
    bundle = build_screening_bundle(data_config)
    datasets = build_datasets_from_bundle(bundle, seed=42)
    overrides = {
        "epochs": epochs,
        "batch_size": 2,
        "num_workers": 0,
        "device": "cpu",
        "mixed_precision": False,
        "resume_from": resume_from,
    }
    training_config = ScreeningTrainingConfig.from_configs(
        fixture["training_config"],
        model_config=fixture["model_config"],
        overrides=overrides,
    )
    train_loader = make_dataloader(
        datasets["train"],
        2,
        0,
        shuffle=True,
        seed=42,
        pin_memory=False,
    )
    val_loader = make_dataloader(
        datasets["val"],
        2,
        0,
        shuffle=False,
        seed=42,
        pin_memory=False,
    )
    model_config = screening_model_config_from_configs(fixture["model_config"])
    model = SwinScreeningModel(model_config)
    trainer = ScreeningTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        class_names=bundle.config.class_names,
        model_config=model_config.to_dict(),
        preprocessing_config=build_preprocessing_metadata(bundle, fixture["pipeline_config"]),
        split_summary=bundle.split_summary,
        device=torch.device("cpu"),
    )
    return trainer, bundle


def test_binary_metrics_and_markdown():
    y_true = [0, 1, 1, 0, 1, 0]
    y_pred = [0, 1, 0, 0, 1, 1]
    probabilities = np.array(
        [[0.8, 0.2], [0.1, 0.9], [0.6, 0.4], [0.7, 0.3], [0.2, 0.8], [0.4, 0.6]]
    )
    metrics = compute_classification_metrics(
        y_true, y_pred, probabilities, ["nonlesion", "lesion"], positive_class="lesion"
    )
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics["positive_class"] == "lesion"
    assert metrics["positive_class_index"] == 1
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["recall"] <= 1.0
    assert 0.0 <= metrics["specificity"] <= 1.0
    assert metrics["roc_auc"] is not None and 0.0 <= metrics["roc_auc"] <= 1.0
    assert set(metrics["per_class"]) == {"nonlesion", "lesion"}
    assert metrics["confusion_matrix"] == [[2, 1], [1, 2]]
    markdown = render_metrics_markdown(metrics, title="Test Metrics")
    assert "# Test Metrics" in markdown
    assert "lesion" in markdown
    assert "Confusion matrix" in markdown
    assert "do not establish clinical" in metrics["note"]


def test_multiclass_metrics():
    y_true = [0, 1, 2, 2, 1, 0]
    y_pred = [0, 2, 2, 2, 1, 0]
    probs = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.2, 0.7],
            [0.05, 0.05, 0.9],
            [0.1, 0.1, 0.8],
            [0.1, 0.8, 0.1],
            [0.7, 0.2, 0.1],
        ]
    )
    metrics = compute_classification_metrics(y_true, y_pred, probs, ["a", "b", "c"])
    assert metrics["accuracy"] == pytest.approx(5 / 6)
    assert set(metrics["per_class"]) == {"a", "b", "c"}
    assert metrics["roc_auc"] is not None
    assert len(metrics["confusion_matrix"]) == 3


def test_trainer_training_checkpoint_save_reload_and_resume(
    screening_processed_dataset: dict, tmp_path: Path
):
    trainer, bundle = build_trainer(screening_processed_dataset, epochs=2)
    assert trainer.use_amp is False
    assert trainer.device.type == "cpu"
    summary = trainer.fit()
    assert summary["epochs_completed"] == 2
    assert summary["amp_enabled"] is False
    assert len(summary["history"]) == 2
    assert summary["best_value"] is not None
    assert summary["amp_enabled"] is False

    checkpoint_dir = trainer.config.checkpoint_dir
    assert (checkpoint_dir / "best.pt").is_file()
    assert (checkpoint_dir / "last.pt").is_file()
    assert (checkpoint_dir / "epoch_001.pt").is_file()
    assert (checkpoint_dir / "epoch_002.pt").is_file()
    assert (trainer.config.report_dir / "training_history.json").is_file()
    assert (trainer.config.report_dir / "training_summary.json").is_file()
    assert (trainer.config.log_dir / "train_log.jsonl").is_file()

    payload = ScreeningTrainer.load_checkpoint_file(checkpoint_dir / "last.pt", map_location="cpu")
    assert payload["epoch"] == 2
    assert payload["class_names"] == ["nonlesion", "lesion"]
    assert payload["model_config"]["in_chans"] == 1
    assert payload["preprocessing"]["transform"]["image_size"] == [32, 32]
    assert "fse" in payload["preprocessing"]

    # Reload state into a fresh model and verify output reproducibility.
    model_config = screening_model_config_from_configs(screening_processed_dataset["model_config"])
    reloaded = SwinScreeningModel(model_config)
    reloaded.load_state_dict(payload["model_state_dict"], strict=True)
    trainer.model.eval()
    reloaded.eval()
    sample = torch.randn(1, 1, 32, 32)
    with torch.inference_mode():
        assert torch.allclose(trainer.model(sample), reloaded(sample), atol=1e-6)

    # Resume from the last checkpoint and complete one additional epoch.
    resumed_trainer, _ = build_trainer(
        screening_processed_dataset,
        epochs=3,
        resume_from=str(checkpoint_dir / "last.pt"),
    )
    resumed_summary = resumed_trainer.fit()
    assert resumed_summary["epochs_completed"] == 3
    assert len(resumed_summary["history"]) == 3
    assert resumed_summary["history"][0]["epoch"] == 1
    resumed_payload = ScreeningTrainer.load_checkpoint_file(
        checkpoint_dir / "last.pt", map_location="cpu"
    )
    assert resumed_payload["epoch"] == 3


def test_trainer_rejects_empty_validation(screening_processed_dataset: dict):
    trainer, bundle = build_trainer(screening_processed_dataset, epochs=1)
    empty_dataset = ScreeningDataset([], bundle.config.transform)
    trainer.val_loader = make_dataloader(
        empty_dataset, 2, 0, shuffle=False, seed=42, pin_memory=False
    )
    with pytest.raises(TrainingError, match="Validation loader is empty"):
        trainer.fit()


def test_oom_detection_helper(screening_processed_dataset: dict):
    trainer, _ = build_trainer(screening_processed_dataset, epochs=1)
    exc = RuntimeError("CUDA out of memory. Tried to allocate 512 MiB")
    assert trainer._is_oom(exc) is True
    oom = trainer._handle_oom(exc)
    assert isinstance(oom, TrainingOOMError)
    assert "batch_size" in str(oom)


def test_training_config_validation():
    with pytest.raises(TrainingError):
        ScreeningTrainingConfig(batch_size=0)
    with pytest.raises(TrainingError):
        ScreeningTrainingConfig(epochs=0)
    with pytest.raises(TrainingError):
        ScreeningTrainingConfig(optimizer="unknown")
    with pytest.raises(TrainingError):
        ScreeningTrainingConfig(best_metric="bad_metric")
    with pytest.raises(TrainingError):
        ScreeningTrainingConfig(scheduler_name="unknown")
    with pytest.raises(TrainingError):
        ScreeningTrainingConfig(decision_threshold=0.0)
