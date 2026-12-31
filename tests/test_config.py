"""Tests for YAML configuration loading and environment expansion."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.utils.config import ConfigError, load_config, load_dataset_config, resolve_path


def test_project_configs_load_and_contain_required_sections():
    dataset_config = load_dataset_config()
    assert set(["CADICA", "ARCADE", "CSH"]).issubset(dataset_config["datasets"])
    assert dataset_config["image_size"] == [512, 512]
    cadica = dataset_config["datasets"]["CADICA"]
    assert cadica["split"]["group_by"] == "patient"
    assert 0 < cadica["split"]["test_ratio"] < 1

    training_config = load_config("training")
    for key in ["seed", "device", "batch_size", "num_workers", "train_ratio", "test_ratio"]:
        assert key in training_config

    model_config = load_config("model")
    assert set(model_config["stages"]) == {
        "screening",
        "vessel_segmentation",
        "lesion_detection",
        "stenosis_segmentation",
        "severity_classification",
    }
    assert model_config["stages"]["screening"]["status"] == "implemented"
    assert model_config["stages"]["screening"]["architecture"] == "swin_transformer"
    assert all(
        stage["status"] == "not_implemented"
        for name, stage in model_config["stages"].items()
        if name != "screening"
    )

    pipeline_config = load_config("pipeline")
    assert pipeline_config["data"]["splits_dir"] == "data/splits"


def test_env_placeholder_expansion_and_default(tmp_path: Path, monkeypatch):
    (tmp_path / "custom.yaml").write_text(
        "root: '${TEST_CADICA_ROOT:-Dataset/default}'\n"
        "other: '${UNSET_VAR_NO_DEFAULT}'\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("TEST_CADICA_ROOT", raising=False)
    monkeypatch.delenv("UNSET_VAR_NO_DEFAULT", raising=False)
    config = load_config("custom", base_dir=tmp_path)
    assert config["root"] == "Dataset/default"
    assert config["other"] == "${UNSET_VAR_NO_DEFAULT}"

    monkeypatch.setenv("TEST_CADICA_ROOT", "D:/data/CADICA")
    config = load_config("custom", base_dir=tmp_path)
    assert config["root"] == "D:/data/CADICA"


def test_missing_or_invalid_config_raises(tmp_path: Path):
    with pytest.raises(ConfigError):
        load_config("does_not_exist", base_dir=tmp_path)

    (tmp_path / "broken.yaml").write_text("datasets: [\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config("broken", base_dir=tmp_path)


def test_resolve_path_absolute_and_relative():
    absolute = resolve_path("C:/data/CADICA")
    assert absolute.is_absolute()
    relative = resolve_path("Dataset/Angiograph/CADICA")
    assert relative.is_absolute()
    assert relative.as_posix().endswith("Dataset/Angiograph/CADICA")
