"""Unit tests for ROI gate helpers (no heavy model loading)."""

from __future__ import annotations

import numpy as np

from website.backend.roi_gate import ROIGateService


def test_crop_at_clips_and_pads():
    image = np.arange(16, dtype=np.uint8).reshape(4, 4)
    crop = ROIGateService._crop_at(image, cx=0.0, cy=0.0, size=4)
    assert crop.shape == (4, 4)
    assert crop.dtype == np.uint8
    assert int(crop[2:, 2:].sum()) == int(image[:2, :2].sum())

    center = ROIGateService._crop_at(image, cx=2.0, cy=2.0, size=2)
    assert center.shape == (2, 2)
    assert int(center.sum()) == int(image[1:3, 1:3].sum())


def test_missing_config_marks_service_unavailable(tmp_path):
    service = ROIGateService(tmp_path / "missing_roi_gate_config.json")
    assert service.available is False
    assert service.error and "not found" in service.error.lower()
