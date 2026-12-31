"""Unit tests for FSE loading, Gaussian filtering and CDF equalization."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.preprocessing.fse import (
    FSEConfig,
    FSEPreprocessor,
    cdf_equalize,
    ensure_uint8,
    fse_preprocess,
    gaussian_filter,
    to_grayscale,
)
from src.preprocessing.pipeline import ImageLoadError


def gradient_image(height: int = 64, width: int = 96) -> np.ndarray:
    row = np.linspace(20, 235, width, dtype=np.uint8)
    return np.tile(row, (height, 1))


def test_grayscale_conversion_rgb_and_bgr():
    image = np.zeros((10, 12, 3), dtype=np.uint8)
    image[:, :, 0] = 255  # blue channel in BGR / red in RGB
    bgr_gray = to_grayscale(image, channel_order="bgr")
    rgb_gray = to_grayscale(image, channel_order="rgb")
    assert bgr_gray.shape == (10, 12)
    assert rgb_gray.shape == (10, 12)
    assert bgr_gray.dtype == np.uint8
    assert not np.array_equal(bgr_gray, rgb_gray)

    gray = np.full((5, 6), 7, dtype=np.uint8)
    assert np.array_equal(to_grayscale(gray), gray)


def test_ensure_uint8_accepts_uint8_and_float_unit_range():
    uint8 = gradient_image()
    assert ensure_uint8(uint8) is uint8
    float_image = uint8.astype(np.float32) / 255.0
    converted = ensure_uint8(float_image)
    assert converted.dtype == np.uint8
    assert np.max(converted) <= 255


def test_gaussian_filter_shape_and_uniform_preservation():
    uniform = np.full((32, 40), 128, dtype=np.uint8)
    filtered = gaussian_filter(uniform, kernel_size=(15, 5), sigma_x=2.0, sigma_y=1.0)
    assert filtered.shape == uniform.shape
    assert filtered.dtype == np.uint8
    assert np.all(filtered == 128)

    gradient = gradient_image()
    gradient_filtered = gaussian_filter(gradient)
    assert gradient_filtered.shape == gradient.shape


def test_cdf_equalization_spreads_histogram_and_preserves_shape():
    image = gradient_image()
    equalized = cdf_equalize(image)
    assert equalized.shape == image.shape
    assert equalized.dtype == np.uint8
    assert equalized.std() > image.std()
    assert equalized.min() == 0
    assert equalized.max() == 255


def test_cdf_equalization_constant_image_is_safe():
    constant = np.full((16, 16), 73, dtype=np.uint8)
    equalized = cdf_equalize(constant)
    assert np.array_equal(equalized, constant)


def test_fse_preserves_dimensions_and_is_reproducible():
    image = gradient_image(80, 120)
    config = FSEConfig(kernel_size=(15, 5), sigma_x=2.0, sigma_y=1.0)
    processor = FSEPreprocessor(config)
    first = processor.process(image)
    second = processor.process(image)
    assert first.shape == image.shape
    assert first.dtype == np.uint8
    assert np.array_equal(first, second)

    stages = processor.process(image, return_stages=True)
    assert set(stages) == {"original", "gaussian", "fse"}
    assert stages["gaussian"].shape == image.shape
    assert stages["fse"].shape == image.shape


def test_fse_path_loading_and_rgb_input(tmp_path: Path):
    image = gradient_image(48, 64)
    rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    path = tmp_path / "rgb.png"
    cv2.imwrite(str(path), rgb)

    output = fse_preprocess(path)
    assert output.shape == (48, 64)
    assert output.dtype == np.uint8

    # In-memory RGB array follows channel_order and still returns grayscale shape
    output_rgb = fse_preprocess(rgb, channel_order="bgr")
    assert output_rgb.shape == (48, 64)


def test_fse_config_validation_and_mapping():
    config = FSEConfig.from_mapping(
        {"kernel_size": [15, 5], "sigma_xy": [1.5, 0.8], "cdf_equalization": True}
    )
    assert config.kernel_size == (15, 5)
    assert config.sigma_x == 1.5
    assert config.sigma_y == 0.8
    assert config.apply_cdf_equalization is True
    with pytest.raises(ValueError):
        FSEConfig(kernel_size=(0, 5))
    with pytest.raises(ValueError):
        FSEConfig.from_mapping({"sigma_xy": "invalid"})
    with pytest.raises(ValueError):
        FSEConfig(channel_order="hsv")
    with pytest.raises(ValueError):
        FSEConfig(normalize="bad")


def test_fse_corrupted_image_handling(tmp_path: Path):
    path = tmp_path / "corrupt.png"
    path.write_bytes(b"not-an-image")
    with pytest.raises(ImageLoadError):
        fse_preprocess(path)
    with pytest.raises(ImageLoadError):
        fse_preprocess(tmp_path / "missing.png")
