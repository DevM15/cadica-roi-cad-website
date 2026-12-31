"""Plots and calibration helpers for screening evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.training.screening.metrics import (
    calibration_analysis,
    precision_recall_curve_data,
    roc_curve_data,
)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    return path


def create_confusion_matrix_plot(confusion_matrix: np.ndarray, class_names: Sequence[str], output_path: Path | str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(confusion_matrix)
    figure, axis = plt.subplots(figsize=(5.2, 4.4))
    image = axis.imshow(cm, cmap="Blues")
    axis.set_title("Confusion matrix")
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_xticks(range(len(class_names)), list(class_names), rotation=30, ha="right")
    axis.set_yticks(range(len(class_names)), list(class_names))
    threshold = cm.max() / 2 if cm.size and cm.max() > 0 else 0
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            color = "white" if cm[row, col] > threshold else "black"
            axis.text(col, row, str(int(cm[row, col])), ha="center", va="center", color=color)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    path = _save(figure, Path(output_path))
    plt.close(figure)
    return path


def create_roc_plot(
    y_true: Sequence[int],
    probabilities: np.ndarray | Sequence[Sequence[float]],
    positive_index: int,
    class_names: Sequence[str],
    output_path: Path | str,
    roc_auc: float | None = None,
) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = roc_curve_data(y_true, probabilities, positive_index)
    if data is None:
        return None
    figure, axis = plt.subplots(figsize=(5.2, 4.4))
    label = f"ROC AUC = {roc_auc:.4f}" if roc_auc is not None else "ROC"
    axis.plot(data["fpr"], data["tpr"], label=label)
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="chance")
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title(f"ROC curve ({class_names[positive_index]})")
    axis.legend()
    axis.grid(alpha=0.25)
    path = _save(figure, Path(output_path))
    plt.close(figure)
    return path


def create_pr_plot(
    y_true: Sequence[int],
    probabilities: np.ndarray | Sequence[Sequence[float]],
    positive_index: int,
    class_names: Sequence[str],
    output_path: Path | str,
    pr_auc: float | None = None,
) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = precision_recall_curve_data(y_true, probabilities, positive_index)
    if data is None:
        return None
    figure, axis = plt.subplots(figsize=(5.2, 4.4))
    label = f"PR AUC = {pr_auc:.4f}" if pr_auc is not None else "PR"
    axis.plot(data["recall"], data["precision"], label=label)
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title(f"Precision-recall curve ({class_names[positive_index]})")
    axis.legend()
    axis.grid(alpha=0.25)
    path = _save(figure, Path(output_path))
    plt.close(figure)
    return path


def create_loss_curves(history: Sequence[dict[str, Any]], output_path: Path | str) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not history:
        return None
    epochs = [entry.get("epoch", index + 1) for index, entry in enumerate(history)]
    train_loss = [entry.get("train_loss") for entry in history]
    val_loss = [entry.get("val_loss") for entry in history]
    figure, axis = plt.subplots(figsize=(6.2, 4.4))
    axis.plot(epochs, train_loss, marker="o", label="train")
    axis.plot(epochs, val_loss, marker="s", label="validation")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.set_title("Training and validation loss")
    axis.legend()
    axis.grid(alpha=0.25)
    path = _save(figure, Path(output_path))
    plt.close(figure)
    return path


def create_class_distribution_plot(
    true_distribution: dict[str, int],
    predicted_distribution: dict[str, int],
    output_path: Path | str,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    classes = sorted(set(true_distribution) | set(predicted_distribution))
    x = np.arange(len(classes))
    width = 0.38
    figure, axis = plt.subplots(figsize=(6.2, 4.4))
    axis.bar(x - width / 2, [true_distribution.get(name, 0) for name in classes], width, label="true")
    axis.bar(x + width / 2, [predicted_distribution.get(name, 0) for name in classes], width, label="predicted")
    axis.set_xticks(x, classes)
    axis.set_ylabel("Samples")
    axis.set_title("Class-wise true vs predicted distribution")
    axis.legend()
    figure.tight_layout()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return path


def create_calibration_plot(
    y_true: Sequence[int],
    probabilities: np.ndarray | Sequence[Sequence[float]],
    class_names: Sequence[str],
    positive_class: str | None,
    output_path: Path | str,
    n_bins: int = 10,
) -> tuple[Path | None, dict[str, Any]]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    analysis = calibration_analysis(y_true, probabilities, class_names, positive_class, n_bins=n_bins)
    bins = [bin_entry for bin_entry in analysis.get("reliability", []) if bin_entry["count"] > 0]
    if not bins:
        return None, analysis
    figure, axis = plt.subplots(figsize=(5.2, 4.4))
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="perfect calibration")
    axis.plot(
        [bin_entry["mean_confidence"] for bin_entry in bins],
        [bin_entry["accuracy"] for bin_entry in bins],
        marker="o",
        label="reliability",
    )
    axis.set_xlabel("Mean predicted confidence")
    axis.set_ylabel("Accuracy")
    axis.set_title("Reliability diagram (descriptive only)")
    axis.legend()
    axis.grid(alpha=0.25)
    path = _save(figure, Path(output_path))
    plt.close(figure)
    return path, analysis
