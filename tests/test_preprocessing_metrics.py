"""Tests for preprocessing metrics and visualization output."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.evaluation.preprocessing_metrics import (
    aggregate_metrics,
    compare_preprocessing,
    create_comparison_figure,
    image_statistics,
)


def make_images():
    original = np.tile(np.linspace(20, 200, 64, dtype=np.uint8), (48, 1))
    gaussian = original.copy()
    fse = np.clip(original.astype(np.int16) + 20, 0, 255).astype(np.uint8)
    return original, gaussian, fse


def test_image_statistics_include_required_fields():
    image = make_images()[0]
    stats = image_statistics(image)
    assert stats["width"] == 64 and stats["height"] == 48
    assert len(stats["histogram"]) == 256
    assert 20 <= stats["mean"] <= 200
    assert stats["std"] > 0
    assert stats["min"] >= 0 and stats["max"] <= 255


def test_compare_preprocessing_reports_contrast_detail_and_warnings():
    original, gaussian, fse = make_images()
    metrics = compare_preprocessing(original, gaussian, fse, 0.012)
    assert metrics["dimensions"]["fse"] == [64, 48]
    assert metrics["processing_time_seconds"] == 0.012
    assert "std_gain" in metrics["contrast"]
    assert "laplacian_variance_fse" in metrics["detail"]
    assert "clipping_fraction" in metrics["enhancement"]
    assert "warnings" in metrics
    assert "diagnostic" in metrics["note"].lower()

    aggregate = aggregate_metrics([metrics, metrics])
    assert aggregate["images"] == 2
    assert aggregate["total_processing_time_seconds"] > 0


def test_constant_output_warning_and_over_enhancement_warning():
    constant = np.full((20, 20), 50, dtype=np.uint8)
    metrics = compare_preprocessing(constant, constant, constant, 0.001)
    assert "constant_output" in metrics["warnings"]

    original = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
    saturated = np.zeros((64, 64), dtype=np.uint8)
    saturated[:, ::2] = 255
    over = compare_preprocessing(original, original, saturated, 0.001)
    assert "over_enhancement_risk" in over["warnings"]


def test_dimension_mismatch_warning():
    original = np.zeros((16, 16), dtype=np.uint8)
    resized = np.zeros((8, 8), dtype=np.uint8)
    metrics = compare_preprocessing(original, resized, resized, 0.001)
    assert "dimension_mismatch" in metrics["warnings"]


def test_comparison_figure_is_created(tmp_path: Path):
    original, gaussian, fse = make_images()
    metrics = compare_preprocessing(original, gaussian, fse, 0.002)
    output = tmp_path / "comparison.png"
    path = create_comparison_figure(
        original, gaussian, fse, output, title="test comparison", metrics=metrics
    )
    assert path == output
    assert output.is_file() and output.stat().st_size > 0
