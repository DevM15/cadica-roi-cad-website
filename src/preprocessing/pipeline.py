"""Basic medical image loading and preprocessing primitives (no model code)."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class ImageLoadError(RuntimeError):
    """Raised when an image is missing, unreadable or corrupted."""


def is_image_file(path: Path | str) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def list_image_files(directory: Path | str, recursive: bool = False) -> list[Path]:
    directory = Path(directory)
    if not directory.is_dir():
        return []
    iterator: Iterable[Path] = directory.rglob("*") if recursive else directory.iterdir()
    return sorted(p for p in iterator if p.is_file() and is_image_file(p))


def probe_image(path: Path | str) -> dict[str, Any]:
    """Read image header metadata without decoding pixels.

    PNG files are parsed from the IHDR chunk for speed; other formats use Pillow.
    Raises ImageLoadError for missing/empty/unparseable files.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise ImageLoadError(f"Image file not found: {file_path}")
    if file_path.stat().st_size == 0:
        raise ImageLoadError(f"Image file is empty: {file_path}")

    try:
        with file_path.open("rb") as handle:
            header = handle.read(33)
        if header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR":
            width, height = struct.unpack(">II", header[16:24])
            bit_depth, color_type = header[24], header[25]
            mode = {0: "L", 2: "RGB", 3: "P", 4: "LA", 6: "RGBA"}.get(color_type, "?")
            if width <= 0 or height <= 0:
                raise ImageLoadError(f"Invalid PNG dimensions: {file_path}")
            return {
                "format": "PNG",
                "width": int(width),
                "height": int(height),
                "mode": mode,
                "bit_depth": int(bit_depth),
            }
    except OSError as exc:
        raise ImageLoadError(f"Cannot read image header {file_path}: {exc}") from exc

    try:
        with Image.open(file_path) as image:
            image.verify()
        with Image.open(file_path) as image:
            return {
                "format": image.format or "UNKNOWN",
                "width": int(image.width),
                "height": int(image.height),
                "mode": image.mode,
            }
    except Exception as exc:  # Pillow raises several formats-specific errors
        raise ImageLoadError(f"Cannot parse image {file_path}: {exc}") from exc


def verify_image_decode(path: Path | str) -> None:
    """Fully decode an image to detect corruption beyond the header."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ImageLoadError(f"Image file not found: {file_path}")
    try:
        with Image.open(file_path) as image:
            image.verify()
        with Image.open(file_path) as image:
            image.load()
    except Exception as exc:
        raise ImageLoadError(f"Corrupted image {file_path}: {exc}") from exc


def load_image(path: Path | str, grayscale: bool = True) -> np.ndarray:
    """Load an image as a NumPy array; raises ImageLoadError on failure."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ImageLoadError(f"Image file not found: {file_path}")
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(file_path), flag)
    if image is None:
        raise ImageLoadError(f"Failed to decode image: {file_path}")
    return image


def load_image_rgb(path: Path | str) -> np.ndarray:
    """Load an image as BGR (OpenCV default) 3-channel array."""
    return load_image(path, grayscale=False)


class PreprocessingPipeline:
    """Minimal deterministic preprocessing for later stages.

    Preserves original dimensions unless resize_to is explicitly provided.
    """

    def __init__(
        self,
        grayscale: bool = True,
        resize_to: tuple[int, int] | list[int] | None = None,
    ) -> None:
        self.grayscale = grayscale
        self.resize_to = tuple(resize_to) if resize_to else None

    def process(self, path: Path | str) -> np.ndarray:
        image = load_image(path, grayscale=self.grayscale)
        if self.resize_to is not None:
            width, height = self.resize_to
            if (image.shape[1], image.shape[0]) != (width, height):
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
        return image
