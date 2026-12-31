"""Quantitative and visual quality checks for FSE preprocessing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


def image_statistics(image: np.ndarray) -> dict[str, Any]:
    array = np.asarray(image)
    if array.ndim != 2:
        array = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    values = array.astype(np.float64).ravel()
    histogram = np.bincount(array.ravel(), minlength=256).astype(np.int64)
    percentiles = np.percentile(values, [1, 5, 50, 95, 99]) if values.size else [0] * 5
    return {
        "height": int(array.shape[0]),
        "width": int(array.shape[1]),
        "mean": float(values.mean()) if values.size else 0.0,
        "std": float(values.std()) if values.size else 0.0,
        "min": int(array.min()) if array.size else 0,
        "max": int(array.max()) if array.size else 0,
        "median": float(percentiles[2]),
        "p01": float(percentiles[0]),
        "p05": float(percentiles[1]),
        "p95": float(percentiles[3]),
        "p99": float(percentiles[4]),
        "dynamic_range": int(array.max()) - int(array.min()) if array.size else 0,
        "rms_contrast": float(values.std()) if values.size else 0.0,
        "histogram": histogram.tolist(),
        "zero_fraction": float((array == 0).mean()) if array.size else 0.0,
        "saturated_fraction": float((array == 255).mean()) if array.size else 0.0,
    }


def _laplacian_variance(image: np.ndarray) -> float:
    array = np.asarray(image)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return float(cv2.Laplacian(array, cv2.CV_64F).var())


def _edge_density(image: np.ndarray) -> float:
    array = np.asarray(image)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    edges = cv2.Canny(array, 50, 150)
    return float((edges > 0).mean())


def _noise_proxy(image: np.ndarray) -> float:
    array = np.asarray(image)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    residual = array.astype(np.float64) - cv2.medianBlur(array, 3).astype(np.float64)
    return float(residual.std())


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    if denominator <= 1e-12:
        return None
    return numerator / denominator


def compare_preprocessing(
    original: np.ndarray,
    gaussian: np.ndarray,
    fse: np.ndarray,
    processing_time_seconds: float,
) -> dict[str, Any]:
    """Compare original, Gaussian-filtered and FSE outputs.

    These are image-quality measurements only. They do not establish diagnostic
    accuracy improvement; that requires downstream model evaluation.
    """
    original_stats = image_statistics(original)
    gaussian_stats = image_statistics(gaussian)
    fse_stats = image_statistics(fse)

    original_lap = _laplacian_variance(original)
    gaussian_lap = _laplacian_variance(gaussian)
    fse_lap = _laplacian_variance(fse)
    original_edges = _edge_density(original)
    gaussian_edges = _edge_density(gaussian)
    fse_edges = _edge_density(fse)
    original_noise = _noise_proxy(original)
    gaussian_noise = _noise_proxy(gaussian)
    fse_noise = _noise_proxy(fse)

    clipping_fraction = fse_stats["zero_fraction"] + fse_stats["saturated_fraction"]
    sharpness_ratio = _safe_ratio(fse_lap, original_lap)
    gaussian_sharpness_ratio = _safe_ratio(gaussian_lap, original_lap)
    edge_density_ratio = _safe_ratio(fse_edges, original_edges)
    noise_ratio = _safe_ratio(fse_noise, original_noise)

    warnings: list[str] = []
    if np.asarray(fse).size == 0:
        warnings.append("empty_output")
    if fse_stats["std"] < 1e-6:
        warnings.append("constant_output")
    if (fse_stats["height"], fse_stats["width"]) != (
        original_stats["height"],
        original_stats["width"],
    ):
        warnings.append("dimension_mismatch")
    if clipping_fraction > 0.02:
        warnings.append("over_enhancement_risk")
    # Detail loss requires both reduced Laplacian sharpness and reduced edge density.
    if sharpness_ratio is not None and sharpness_ratio < 0.35 and (
        edge_density_ratio is not None and edge_density_ratio < 0.75
    ):
        warnings.append("possible_detail_loss")
    # The mandated Gaussian stage reduces high-frequency Laplacian energy by design;
    # flag excessive smoothing only when severe or when edge density also collapses.
    if (gaussian_sharpness_ratio is not None and gaussian_sharpness_ratio < 0.03) or (
        edge_density_ratio is not None and edge_density_ratio < 0.5
    ):
        warnings.append("excessive_smoothing")
    if noise_ratio is not None and noise_ratio > 1.5:
        warnings.append("noise_amplification_risk")

    return {
        "dimensions": {
            "original": [original_stats["width"], original_stats["height"]],
            "gaussian": [gaussian_stats["width"], gaussian_stats["height"]],
            "fse": [fse_stats["width"], fse_stats["height"]],
        },
        "statistics": {
            "original": original_stats,
            "gaussian": gaussian_stats,
            "fse": fse_stats,
        },
        "contrast": {
            "std_gain": fse_stats["std"] - original_stats["std"],
            "std_ratio": _safe_ratio(fse_stats["std"], original_stats["std"]),
            "dynamic_range_gain": fse_stats["dynamic_range"] - original_stats["dynamic_range"],
            "gaussian_std_ratio": _safe_ratio(gaussian_stats["std"], original_stats["std"]),
        },
        "detail": {
            "laplacian_variance_original": original_lap,
            "laplacian_variance_gaussian": gaussian_lap,
            "laplacian_variance_fse": fse_lap,
            "sharpness_ratio": sharpness_ratio,
            "gaussian_sharpness_ratio": gaussian_sharpness_ratio,
            "edge_density_original": original_edges,
            "edge_density_gaussian": gaussian_edges,
            "edge_density_fse": fse_edges,
            "edge_density_ratio": edge_density_ratio,
        },
        "noise": {
            "original_proxy": original_noise,
            "gaussian_proxy": gaussian_noise,
            "fse_proxy": fse_noise,
            "noise_ratio": noise_ratio,
        },
        "enhancement": {
            "clipping_fraction": clipping_fraction,
            "zero_fraction": fse_stats["zero_fraction"],
            "saturated_fraction": fse_stats["saturated_fraction"],
        },
        "processing_time_seconds": float(processing_time_seconds),
        "warnings": warnings,
        "note": "Image-quality metrics only; they do not establish diagnostic accuracy.",
    }


def aggregate_metrics(metrics_list: Iterable[dict[str, Any]]) -> dict[str, Any]:
    metrics = list(metrics_list)
    if not metrics:
        return {"images": 0}
    std_gains = [m["contrast"]["std_gain"] for m in metrics]
    std_ratios = [
        m["contrast"]["std_ratio"]
        for m in metrics
        if m["contrast"]["std_ratio"] is not None
    ]
    times = [m["processing_time_seconds"] for m in metrics]
    warning_counts: dict[str, int] = {}
    for metric in metrics:
        for warning in metric.get("warnings", []):
            warning_counts[warning] = warning_counts.get(warning, 0) + 1
    return {
        "images": len(metrics),
        "mean_std_gain": float(np.mean(std_gains)),
        "mean_std_ratio": float(np.mean(std_ratios)) if std_ratios else None,
        "mean_processing_time_seconds": float(np.mean(times)),
        "total_processing_time_seconds": float(np.sum(times)),
        "warning_counts": warning_counts,
        "note": "Aggregated image-quality measurements, not clinical performance.",
    }


def create_comparison_figure(
    original: np.ndarray,
    gaussian: np.ndarray,
    fse: np.ndarray,
    output_path: Path | str,
    title: str = "FSE comparison",
    metrics: dict[str, Any] | None = None,
    histogram: bool = True,
) -> Path:
    """Save a 3-panel comparison (plus optional histogram) as an image file."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    panels = 4 if histogram else 3
    figure, axes = plt.subplots(1, panels, figsize=(4.2 * panels, 4.2))
    stats = metrics["statistics"] if metrics else None

    def add_image(axis, image, name, key):
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        label = name
        if stats:
            label += (
                f"\nmean={stats[key]['mean']:.1f} std={stats[key]['std']:.1f}"
                f" range=[{stats[key]['min']},{stats[key]['max']}]"
            )
        axis.set_title(label, fontsize=9)
        axis.axis("off")

    add_image(axes[0], original, "Original", "original")
    add_image(axes[1], gaussian, "Gaussian filtered", "gaussian")
    add_image(axes[2], fse, "FSE enhanced", "fse")

    if histogram:
        axes[3].plot(np.arange(256), np.bincount(np.asarray(original).ravel(), minlength=256), label="original", alpha=0.7)
        axes[3].plot(np.arange(256), np.bincount(np.asarray(fse).ravel(), minlength=256), label="FSE", alpha=0.7)
        axes[3].set_title("Intensity histogram", fontsize=9)
        axes[3].set_xlabel("intensity")
        axes[3].set_ylabel("pixels")
        axes[3].legend(fontsize=7)
        axes[3].grid(alpha=0.2)

    figure.suptitle(title, fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(figure)
    return path
