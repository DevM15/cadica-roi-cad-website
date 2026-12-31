"""Filtering Smoothing Equalization (FSE) for coronary angiography images.

FSE has two deterministic stages:

1. Gaussian filtering with a configurable anisotropic kernel (default 15x5).
2. Grayscale histogram equalization using the cumulative distribution function (CDF).

It does not use CLAHE. Image dimensions are preserved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.preprocessing.pipeline import load_image


@dataclass
class FSEConfig:
    """Configuration for the FSE pipeline.

    ``kernel_size`` is interpreted as OpenCV ``(width, height)``. The documented
    FSE interpretation "15x5 sliding Gaussian window" therefore maps to
    ``(width=15, height=5)`` by default: 15 horizontal samples and 5 vertical samples.
    Swap to ``(5, 15)`` if the intended orientation is vertical-first.

    ``sigma_x`` / ``sigma_y`` control Gaussian spread in pixels. Small values keep
    small vessel structures; very large default-from-kernel sigmas over-smooth.
    """

    kernel_size: tuple[int, int] = (15, 5)
    sigma_x: float = 2.0
    sigma_y: float = 1.0
    apply_cdf_equalization: bool = True
    border_type: int = cv2.BORDER_REFLECT_101
    channel_order: str = "bgr"
    normalize: str = "none"  # none | minmax

    def __post_init__(self) -> None:
        if len(self.kernel_size) != 2:
            raise ValueError("kernel_size must contain two values: (width, height)")
        width, height = (int(self.kernel_size[0]), int(self.kernel_size[1]))
        if width <= 0 or height <= 0:
            raise ValueError("kernel_size values must be positive")
        self.kernel_size = (width, height)
        self.sigma_x = float(self.sigma_x)
        self.sigma_y = float(self.sigma_y)
        if self.sigma_x < 0 or self.sigma_y < 0:
            raise ValueError("Gaussian sigmas must be non-negative")
        self.channel_order = str(self.channel_order).lower()
        if self.channel_order not in {"bgr", "rgb"}:
            raise ValueError("channel_order must be 'bgr' or 'rgb'")
        self.normalize = str(self.normalize).lower()
        if self.normalize not in {"none", "minmax"}:
            raise ValueError("normalize must be 'none' or 'minmax'")

    @classmethod
    def from_mapping(cls, mapping: dict[str, Any] | None = None, **overrides: Any) -> "FSEConfig":
        data: dict[str, Any] = dict(mapping or {})
        data.update(overrides)

        kernel = data.get("kernel_size", (15, 5))
        if not isinstance(kernel, (list, tuple)) or len(kernel) != 2:
            raise ValueError("kernel_size must be a two-element list/tuple")

        sigma = data.get("sigma_xy", data.get("sigma", (2.0, 1.0)))
        if isinstance(sigma, (int, float)):
            sigma_x = sigma_y = float(sigma)
        elif isinstance(sigma, (list, tuple)) and len(sigma) in {1, 2}:
            sigma_x = float(sigma[0])
            sigma_y = float(sigma[1]) if len(sigma) == 2 else float(sigma[0])
        else:
            raise ValueError("sigma/sigma_xy must be a number or one/two-element list")

        if "sigma_x" in data:
            sigma_x = float(data["sigma_x"])
        if "sigma_y" in data:
            sigma_y = float(data["sigma_y"])

        normalize = data.get("normalize", "none")
        if isinstance(normalize, bool):
            normalize = "minmax" if normalize else "none"

        return cls(
            kernel_size=(int(kernel[0]), int(kernel[1])),
            sigma_x=sigma_x,
            sigma_y=sigma_y,
            apply_cdf_equalization=bool(
                data.get("cdf_equalization", data.get("apply_cdf_equalization", True))
            ),
            border_type=int(data.get("border_type", cv2.BORDER_REFLECT_101)),
            channel_order=str(data.get("channel_order", "bgr")),
            normalize=str(normalize),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kernel_size": list(self.kernel_size),
            "sigma_x": self.sigma_x,
            "sigma_y": self.sigma_y,
            "apply_cdf_equalization": self.apply_cdf_equalization,
            "border_type": self.border_type,
            "channel_order": self.channel_order,
            "normalize": self.normalize,
        }


def to_grayscale(image: np.ndarray, channel_order: str = "bgr") -> np.ndarray:
    """Convert a grayscale/RGB/BGR image array to a 2-D grayscale array."""
    array = np.asarray(image)
    if array.ndim == 2:
        return array
    if array.ndim != 3:
        raise ValueError(f"Unsupported image shape: {array.shape}")
    channels = array.shape[2]
    if channels == 1:
        return array[:, :, 0]
    order = str(channel_order).lower()
    if channels == 3:
        code = cv2.COLOR_RGB2GRAY if order == "rgb" else cv2.COLOR_BGR2GRAY
    elif channels == 4:
        code = cv2.COLOR_RGBA2GRAY if order == "rgb" else cv2.COLOR_BGRA2GRAY
    else:
        raise ValueError(f"Unsupported number of channels: {channels}")
    return cv2.cvtColor(array, code)


def ensure_uint8(image: np.ndarray) -> np.ndarray:
    """Validate/convert an image to uint8 without silently changing intensity scale."""
    array = np.asarray(image)
    if array.dtype == np.uint8:
        return array
    if np.issubdtype(array.dtype, np.floating):
        if array.size and float(np.nanmin(array)) >= 0.0 and float(np.nanmax(array)) <= 1.0:
            return np.clip(np.rint(array * 255.0), 0, 255).astype(np.uint8)
        raise ValueError("Floating images must be normalized to [0, 1] or converted to uint8")
    raise ValueError(f"Unsupported image dtype {array.dtype}; expected uint8")


def gaussian_filter(
    image: np.ndarray,
    kernel_size: tuple[int, int] = (15, 5),
    sigma_x: float = 2.0,
    sigma_y: float = 1.0,
    border_type: int = cv2.BORDER_REFLECT_101,
) -> np.ndarray:
    """Apply a configurable anisotropic Gaussian filter (OpenCV width, height order)."""
    array = ensure_uint8(to_grayscale(image))
    width, height = int(kernel_size[0]), int(kernel_size[1])
    if width <= 0 or height <= 0:
        raise ValueError("Gaussian kernel dimensions must be positive")
    if sigma_x < 0 or sigma_y < 0:
        raise ValueError("Gaussian sigmas must be non-negative")
    return cv2.GaussianBlur(
        array,
        (width, height),
        sigmaX=float(sigma_x),
        sigmaY=float(sigma_y),
        borderType=int(border_type),
    )


def cdf_equalize(image: np.ndarray) -> np.ndarray:
    """Grayscale CDF histogram equalization with a lookup table.

    Constant-intensity images are returned unchanged instead of dividing by zero.
    Dimensions and dtype (uint8) are preserved.
    """
    array = ensure_uint8(to_grayscale(image))
    if array.size == 0:
        return array.copy()
    if int(array.min()) == int(array.max()):
        return array.copy()

    histogram = np.bincount(array.ravel(), minlength=256).astype(np.float64)
    cdf = np.cumsum(histogram)
    nonzero = np.flatnonzero(histogram)
    cdf_min = float(cdf[nonzero[0]])
    denominator = float(array.size) - cdf_min
    if denominator <= 0:
        return array.copy()

    lookup = np.rint((cdf - cdf_min) / denominator * 255.0)
    lookup = np.clip(lookup, 0, 255).astype(np.uint8)
    return lookup[array]


def normalize_minmax(image: np.ndarray) -> np.ndarray:
    """Optionally stretch the current intensity range to [0, 255]."""
    array = ensure_uint8(to_grayscale(image))
    if array.size == 0 or int(array.min()) == int(array.max()):
        return array.copy()
    return cv2.normalize(array, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


class FSEPreprocessor:
    """Deterministic FSE pipeline: optional Gaussian filtering + CDF equalization."""

    def __init__(self, config: FSEConfig | dict[str, Any] | None = None, **overrides: Any) -> None:
        if isinstance(config, FSEConfig):
            data = config.to_dict()
            data.update(overrides)
            self.config = FSEConfig.from_mapping(data)
        else:
            self.config = FSEConfig.from_mapping(config, **overrides)

    def process(
        self,
        image: str | Path | np.ndarray,
        return_stages: bool = False,
    ) -> np.ndarray | dict[str, np.ndarray]:
        """Process a path or array. Paths are loaded as grayscale via OpenCV."""
        if isinstance(image, (str, Path)):
            original = load_image(image, grayscale=True)
        else:
            original = to_grayscale(np.asarray(image), channel_order=self.config.channel_order)
        original = ensure_uint8(original)

        filtered = gaussian_filter(
            original,
            kernel_size=self.config.kernel_size,
            sigma_x=self.config.sigma_x,
            sigma_y=self.config.sigma_y,
            border_type=self.config.border_type,
        )
        equalized = (
            cdf_equalize(filtered)
            if self.config.apply_cdf_equalization
            else filtered.copy()
        )
        if self.config.normalize == "minmax":
            equalized = normalize_minmax(equalized)

        if return_stages:
            return {"original": original, "gaussian": filtered, "fse": equalized}
        return equalized


def fse_preprocess(
    image: str | Path | np.ndarray,
    config: FSEConfig | dict[str, Any] | None = None,
    **overrides: Any,
) -> np.ndarray:
    """Convenience API: ``processed = fse_preprocess(image)``."""
    return FSEPreprocessor(config=config, **overrides).process(image)
