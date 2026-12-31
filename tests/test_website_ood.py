"""Tests for OOD / selective-prediction verification checks."""

from __future__ import annotations

import numpy as np
import pytest

from website.backend.ood import OODReference


def _write_ref(tmp_path, bank=None, threshold=0.3, conf=0.6, entropy=0.66):
    bank = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32) if bank is None else bank
    path = tmp_path / "ood_reference.npz"
    np.savez_compressed(
        path,
        feature_bank=bank,
        distance_threshold=np.float32(threshold),
        confidence_threshold=np.float32(conf),
        entropy_threshold=np.float32(entropy),
        metadata=np.array("test"),
    )
    return OODReference(path)


def _normal_image() -> np.ndarray:
    rng = np.random.RandomState(0)
    return (rng.normal(128, 40, size=(64, 64)).clip(0, 255)).astype(np.uint8)


def test_embedding_distance_and_missing_file(tmp_path):
    ref = _write_ref(tmp_path)
    assert ref.available is True
    assert ref.embedding_distance([2.0, 0.0, 0.0]) == pytest.approx(0.0)
    assert ref.embedding_distance([0.0, 0.0, 1.0]) == pytest.approx(1.0)

    missing = OODReference(tmp_path / "nope.npz")
    assert missing.available is False
    assert missing.error and "not found" in missing.error.lower()
    result = missing.verify({"nonlesion": 0.1, "lesion": 0.9}, feature=[1, 0, 0], image=_normal_image())
    assert result["abstain"] is False
    assert result["status"] == "in_distribution"
    assert result["ood_score"] is None


def test_in_distribution_confident_prediction(tmp_path):
    ref = _write_ref(tmp_path)
    result = ref.verify(
        {"nonlesion": 0.15, "lesion": 0.85},
        feature=[1.0, 0.0, 0.0],
        image=_normal_image(),
    )
    assert result["abstain"] is False
    assert result["status"] == "in_distribution"
    assert result["reasons"] == []
    assert result["ood_score"] == pytest.approx(0.0, abs=1e-6)
    assert result["ood_threshold"] == pytest.approx(0.3)
    assert "no ground truth" in result["note"].lower()


def test_out_of_distribution_feature_abstains(tmp_path):
    ref = _write_ref(tmp_path)
    result = ref.verify(
        {"nonlesion": 0.1, "lesion": 0.9},
        feature=[0.0, 0.0, 1.0],
        image=_normal_image(),
    )
    assert result["abstain"] is True
    assert result["status"] == "out_of_distribution"
    assert "embedding_distance_above_threshold" in result["reasons"]
    assert result["ood_score"] > result["ood_threshold"]


def test_low_confidence_marks_uncertain(tmp_path):
    ref = _write_ref(tmp_path)
    result = ref.verify(
        {"nonlesion": 0.48, "lesion": 0.52},
        feature=[1.0, 0.0, 0.0],
        image=_normal_image(),
    )
    assert result["abstain"] is True
    assert result["status"] == "uncertain"
    assert "low_confidence" in result["reasons"]
    assert "high_entropy" in result["reasons"]


def test_blank_image_fails_input_sanity(tmp_path):
    ref = _write_ref(tmp_path)
    result = ref.verify(
        {"nonlesion": 0.05, "lesion": 0.95},
        feature=[1.0, 0.0, 0.0],
        image=np.zeros((64, 64), dtype=np.uint8),
    )
    assert result["abstain"] is True
    assert result["status"] == "out_of_distribution"
    assert "input_intensity_out_of_range" in result["reasons"]
    assert "input_low_contrast" in result["reasons"]
    assert result["quality"]["std"] == 0.0
