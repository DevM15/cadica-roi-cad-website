"""Tests for the configurable Swin Transformer screening model."""

from __future__ import annotations

import pytest
import torch

from src.models.screening import ScreeningModelConfig, ScreeningModelError, SwinScreeningModel


def tiny_config(**overrides) -> ScreeningModelConfig:
    values = {
        "model_name": "swin_tiny_patch4_window7_224",
        "image_size": [32, 32],
        "in_chans": 1,
        "classes": ["nonlesion", "lesion"],
        "pretrained": False,
        "drop_rate": 0.0,
        "attn_drop_rate": 0.0,
        "drop_path_rate": 0.0,
        "head_dropout": 0.0,
    }
    values.update(overrides)
    return ScreeningModelConfig.from_mapping(values)


def test_forward_logits_and_probabilities():
    model = SwinScreeningModel(tiny_config())
    model.eval()
    inputs = torch.randn(2, 1, 32, 32)
    with torch.inference_mode():
        logits = model(inputs)
        probabilities = model.predict_proba(inputs)
    assert logits.shape == (2, 2)
    assert probabilities.shape == (2, 2)
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(2), atol=1e-5)
    assert torch.all(probabilities >= 0)
    assert model.class_names == ["nonlesion", "lesion"]
    assert model.num_classes == 2


def test_configurable_classes_channels_and_hidden_head():
    config = tiny_config(
        in_chans=3,
        classes=["a", "b", "c"],
        num_classes=3,
        head_hidden_dim=8,
    )
    model = SwinScreeningModel(config)
    model.eval()
    with torch.inference_mode():
        logits = model(torch.randn(1, 3, 32, 32))
    assert logits.shape == (1, 3)
    assert model.head.layers[-1].out_features == 3


def test_forward_rejects_invalid_shapes():
    model = SwinScreeningModel(tiny_config())
    with pytest.raises(ValueError, match="Expected input tensor"):
        model(torch.randn(2, 32, 32))
    with pytest.raises(ValueError, match="input channel"):
        model(torch.randn(1, 3, 32, 32))


def test_config_validation_errors():
    with pytest.raises(ValueError):
        ScreeningModelConfig.from_mapping({"classes": ["a", "b"], "num_classes": 3})
    with pytest.raises(ValueError):
        ScreeningModelConfig.from_mapping({"image_size": [0, 32]})
    with pytest.raises(ValueError):
        ScreeningModelConfig.from_mapping({"drop_path_rate": 2.0})
    with pytest.raises(ValueError):
        ScreeningModelConfig.from_mapping({"classes": []})


def test_invalid_backbone_raises_clear_error():
    with pytest.raises(ScreeningModelError):
        SwinScreeningModel(tiny_config(model_name="definitely_not_a_swin_model"))


def test_pretrained_failure_raises_documented_error(monkeypatch):
    def fail_create_model(*args, **kwargs):
        raise RuntimeError("network unavailable")

    import timm

    monkeypatch.setattr(timm, "create_model", fail_create_model)
    config = tiny_config(pretrained=True, pretrained_source="timm test registry")
    with pytest.raises(ScreeningModelError, match="pretrained"):
        SwinScreeningModel(config)
