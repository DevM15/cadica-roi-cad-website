"""Tests for export_screening_checkpoint.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    path = PROJECT_ROOT / "scripts" / "export_screening_checkpoint.py"
    spec = importlib.util.spec_from_file_location("export_screening_checkpoint_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _training_checkpoint() -> dict:
    return {
        "checkpoint_version": 1,
        "epoch": 2,
        "model_state_dict": {"head.weight": torch.zeros(2, 4)},
        "optimizer_state_dict": {"state": {"big": "payload"}},
        "scheduler_state_dict": {"last_epoch": 2},
        "scaler_state_dict": {"scale": 1024.0},
        "history": [{"epoch": 1, "train_loss": 0.5}],
        "best_metric": "val_roc_auc",
        "best_value": 0.543,
        "best_epoch": 2,
        "class_names": ["nonlesion", "lesion"],
        "model_config": {
            "model_name": "swin_tiny_patch4_window7_224",
            "in_chans": 1,
            "num_classes": 2,
            "classes": ["nonlesion", "lesion"],
            "pretrained": True,
        },
        "preprocessing": {
            "input_mode": "fse_processed",
            "transform": {"image_size": [224, 224], "in_chans": 1, "mean": [0.5], "std": [0.5]},
            "fse": {"enabled": True},
        },
        "training_config": {
            "positive_class": "lesion",
            "decision_threshold": 0.5,
            "extra_training_state": "drop me",
        },
        "decision_threshold": 0.5,
    }


def test_export_payload_keeps_inference_keys_and_strips_training_state():
    module = _load_module()
    exported = module.export_payload(
        _training_checkpoint(),
        source_checkpoint="best.pt",
        metrics={"accuracy": 0.68, "f1": 0.8, "roc_auc": 0.54},
    )
    assert exported["export_format"] == "screening_inference_v1"
    assert set(exported["model_state_dict"]) == {"head.weight"}
    assert torch.equal(exported["model_state_dict"]["head.weight"], torch.zeros(2, 4))
    assert exported["model_config"]["pretrained"] is False
    assert exported["class_names"] == ["nonlesion", "lesion"]
    assert exported["preprocessing"]["fse"]["enabled"] is True
    assert exported["training_config"] == {"positive_class": "lesion", "decision_threshold": 0.5}
    assert exported["decision_threshold"] == 0.5
    assert exported["export_metadata"]["source_checkpoint"] == "best.pt"
    assert exported["export_metadata"]["evaluation_metrics"]["accuracy"] == 0.68
    for dropped in ("optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict", "history", "epoch"):
        assert dropped not in exported


def test_export_payload_rejects_invalid_checkpoint():
    module = _load_module()
    with pytest.raises(ValueError):
        module.export_payload({"class_names": ["nonlesion", "lesion"]})


def test_exported_model_loads_with_screening_inference(tmp_path):
    """Round-trip through the real ScreeningInference interface on a tiny Swin model."""
    from src.inference.screening_inference import ScreeningInference
    from src.models.screening.swin_transformer import ScreeningModelConfig, SwinScreeningModel

    module = _load_module()
    model_config = ScreeningModelConfig(
        model_name="swin_tiny_patch4_window7_224",
        image_size=(224, 224),
        in_chans=1,
        num_classes=2,
        classes=["nonlesion", "lesion"],
        pretrained=False,
        drop_path_rate=0.0,
        head_dropout=0.0,
    )
    model = SwinScreeningModel(model_config)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "class_names": ["nonlesion", "lesion"],
        "model_config": model_config.to_dict(),
        "preprocessing": {
            "transform": {"image_size": [224, 224], "in_chans": 1, "mean": [0.5], "std": [0.5]},
        },
        "training_config": {"positive_class": "lesion", "decision_threshold": 0.5},
    }
    exported = module.export_payload(checkpoint, source_checkpoint="synthetic.pt")
    output = tmp_path / "serving.pt"
    torch.save(exported, output)

    inference = ScreeningInference(output, device="cpu", default_apply_fse=False)
    result = inference.predict(np.zeros((64, 64), dtype=np.uint8))
    assert result["predicted_class"] in {"nonlesion", "lesion"}
    assert 0.0 <= result["confidence"] <= 1.0
    assert inference.class_names == ["nonlesion", "lesion"]
