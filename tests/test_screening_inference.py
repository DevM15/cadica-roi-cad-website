"""Tests for screening inference interface and checkpoint loading."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.screening_dataset import ScreeningTransformConfig
from src.inference import ScreeningInference, ScreeningInferenceError
from src.models.screening import SwinScreeningModel
from src.training.screening.setup import screening_model_config_from_configs


def create_checkpoint(fixture: dict, path: Path) -> Path:
    model_config = screening_model_config_from_configs(fixture["model_config"])
    model = SwinScreeningModel(model_config)
    transform_config = ScreeningTransformConfig.from_configs(
        fixture["model_config"], fixture["training_config"]
    )
    payload = {
        "checkpoint_version": 1,
        "epoch": 1,
        "model_state_dict": model.state_dict(),
        "class_names": model_config.classes,
        "model_config": model_config.to_dict(),
        "preprocessing": {
            "transform": transform_config.to_dict(),
            "fse": fixture["pipeline_config"]["preprocessing"]["fse"],
        },
        "training_config": {"positive_class": "lesion", "mixed_precision": False},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def test_single_prediction_probabilities_and_inputs(
    screening_processed_dataset: dict, tmp_path: Path
):
    checkpoint = create_checkpoint(screening_processed_dataset, tmp_path / "best.pt")
    inference = ScreeningInference(checkpoint, device="cpu")
    record = screening_processed_dataset["records"][0]
    image_path = screening_processed_dataset["processed_root"] / record["processed_relpath"]

    result = inference.predict(image_path)
    assert set(["predicted_index", "predicted_class", "confidence", "probabilities", "logits"]).issubset(result)
    assert result["predicted_class"] in ["nonlesion", "lesion"]
    assert result["predicted_index"] in {0, 1}
    assert set(result["probabilities"]) == {"nonlesion", "lesion"}
    assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    assert result["confidence"] == pytest.approx(max(result["probabilities"].values()), abs=1e-6)
    assert len(result["logits"]) == 2

    # Array input follows the same preprocessing path.
    from src.preprocessing.pipeline import load_image

    array = load_image(image_path, grayscale=True)
    array_result = inference.predict(array)
    assert array_result["predicted_class"] in ["nonlesion", "lesion"]
    assert array_result["probabilities"] == pytest.approx(result["probabilities"], abs=1e-5)

    # Optional FSE preprocessing for raw keyframes.
    raw_result = inference.predict(image_path, apply_fse=True)
    assert raw_result["apply_fse"] is True
    assert sum(raw_result["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)


def test_batch_inference_handles_invalid_items(
    screening_processed_dataset: dict, tmp_path: Path
):
    checkpoint = create_checkpoint(screening_processed_dataset, tmp_path / "best.pt")
    inference = ScreeningInference(checkpoint, device="cpu")
    records = screening_processed_dataset["records"]
    path_one = screening_processed_dataset["processed_root"] / records[0]["processed_relpath"]
    path_two = screening_processed_dataset["processed_root"] / records[1]["processed_relpath"]
    results = inference.predict_batch(
        [path_one, tmp_path / "missing.png", path_two], batch_size=2
    )
    assert len(results) == 3
    assert results[0]["predicted_class"] in ["nonlesion", "lesion"]
    assert "error" in results[1]
    assert "not found" in results[1]["error"].lower() or "invalid" in results[1]["error"].lower()
    assert results[2]["predicted_class"] in ["nonlesion", "lesion"]


def test_invalid_inputs_and_checkpoint_errors(
    screening_processed_dataset: dict, tmp_path: Path
):
    with pytest.raises(ScreeningInferenceError, match="Checkpoint not found"):
        ScreeningInference(tmp_path / "missing.pt", device="cpu")

    checkpoint = create_checkpoint(screening_processed_dataset, tmp_path / "best.pt")
    inference = ScreeningInference(checkpoint, device="cpu")

    with pytest.raises(ScreeningInferenceError):
        inference.predict(tmp_path / "does_not_exist.png")
    with pytest.raises(ScreeningInferenceError):
        inference.predict(np.zeros((2, 2, 2, 2), dtype=np.uint8))
    with pytest.raises(ScreeningInferenceError):
        inference.predict(np.zeros((2, 2), dtype=np.int32))

    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not-image")
    with pytest.raises(ScreeningInferenceError):
        inference.predict(corrupt)


def test_inference_batch_returns_error_entries_for_corrupt_input(
    screening_processed_dataset: dict, tmp_path: Path
):
    checkpoint = create_checkpoint(screening_processed_dataset, tmp_path / "best.pt")
    inference = ScreeningInference(checkpoint, device="cpu", default_apply_fse=True)
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not-image")
    results = inference.predict_batch([corrupt])
    assert len(results) == 1
    assert "error" in results[0]
