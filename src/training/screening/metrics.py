"""Classification metrics for keyframe screening."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    probabilities: np.ndarray | Sequence[Sequence[float]] | None,
    class_names: Sequence[str],
    positive_class: str | None = None,
) -> dict[str, Any]:
    """Compute image-level classification metrics; not clinical diagnostic claims."""
    true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    names = [str(name) for name in class_names]
    num_classes = len(names)
    if len(true) != len(pred):
        raise ValueError("y_true and y_pred must have the same length")
    if true.size == 0:
        raise ValueError("Cannot compute metrics on an empty prediction set")
    if np.any((true < 0) | (true >= num_classes)) or np.any((pred < 0) | (pred >= num_classes)):
        raise ValueError("Labels contain out-of-range class indices")

    probs = None
    if probabilities is not None:
        probs = np.asarray(probabilities, dtype=np.float64)
        if probs.ndim != 2 or probs.shape[0] != len(true) or probs.shape[1] != num_classes:
            raise ValueError(
                f"probabilities must have shape [{len(true)}, {num_classes}], got {probs.shape}"
            )

    labels = list(range(num_classes))
    cm = confusion_matrix(true, pred, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        true, pred, labels=labels, average=None, zero_division=0
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        true, pred, labels=labels, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        true, pred, labels=labels, average="weighted", zero_division=0
    )

    per_class: dict[str, Any] = {}
    for index, name in enumerate(names):
        tn = int(cm.sum()) - int(cm[index, :].sum()) - int(cm[:, index].sum()) + int(cm[index, index])
        fp = int(cm[:, index].sum()) - int(cm[index, index])
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        per_class[name] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
            "specificity": specificity,
        }

    result: dict[str, Any] = {
        "num_samples": int(len(true)),
        "class_names": names,
        "accuracy": float(accuracy_score(true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(true, pred)),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "confusion_matrix": cm.astype(int).tolist(),
        "per_class": per_class,
        "true_distribution": {
            names[index]: int((true == index).sum()) for index in range(num_classes)
        },
        "predicted_distribution": {
            names[index]: int((pred == index).sum()) for index in range(num_classes)
        },
        "roc_auc": None,
        "pr_auc": None,
        "roc_auc_note": "ROC-AUC not computed.",
        "pr_auc_note": "PR-AUC not computed.",
        "note": (
            "Image-level classification metrics only; they do not establish clinical "
            "diagnostic performance."
        ),
    }

    if num_classes == 2:
        positive_name = str(positive_class) if positive_class is not None else names[1]
        if positive_name not in names:
            raise ValueError(f"positive_class '{positive_name}' is not in class_names")
        positive_index = names.index(positive_name)
        binary_precision, binary_recall, binary_f1, _ = precision_recall_fscore_support(
            true == positive_index,
            pred == positive_index,
            average="binary",
            zero_division=0,
        )
        cm_local = cm
        if positive_index == 0:
            # Reorder confusion matrix so index 1 is the positive class.
            cm_local = cm_local[::-1, ::-1]
        tn = int(cm_local[0, 0])
        fp = int(cm_local[0, 1])
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        result.update(
            {
                "positive_class": positive_name,
                "positive_class_index": positive_index,
                "precision": float(binary_precision),
                "recall": float(binary_recall),
                "f1": float(binary_f1),
                "specificity": specificity,
                "sensitivity": float(binary_recall),
            }
        )
        if probs is not None and len(set(true.tolist())) == 2:
            binary_true = (true == positive_index).astype(int)
            try:
                result["roc_auc"] = float(
                    roc_auc_score(binary_true, probs[:, positive_index])
                )
                result["roc_auc_note"] = (
                    f"Binary ROC-AUC for positive class '{positive_name}'."
                )
            except ValueError as exc:
                result["roc_auc_note"] = f"ROC-AUC unavailable: {exc}"
            try:
                result["pr_auc"] = float(
                    average_precision_score(binary_true, probs[:, positive_index])
                )
                result["pr_auc_note"] = (
                    f"Binary PR-AUC (average precision) for positive class '{positive_name}'."
                )
            except ValueError as exc:
                result["pr_auc_note"] = f"PR-AUC unavailable: {exc}"
        else:
            result["roc_auc_note"] = (
                "ROC-AUC requires probabilities and both classes present in y_true."
            )
            result["pr_auc_note"] = (
                "PR-AUC requires probabilities and both classes present in y_true."
            )
    else:
        result["f1"] = float(f1_macro)
        result["precision"] = float(precision_macro)
        result["recall"] = float(recall_macro)
        if probs is not None and len(set(true.tolist())) == num_classes:
            try:
                result["roc_auc"] = float(
                    roc_auc_score(
                        true,
                        probs,
                        multi_class="ovr",
                        average="macro",
                        labels=labels,
                    )
                )
                result["roc_auc_note"] = "Multiclass one-vs-rest macro ROC-AUC."
            except ValueError as exc:
                result["roc_auc_note"] = f"ROC-AUC unavailable: {exc}"
        else:
            result["roc_auc_note"] = (
                "Multiclass ROC-AUC requires all classes present in y_true and probabilities."
            )
    return result


def roc_curve_data(
    y_true: Sequence[int], probabilities: np.ndarray | Sequence[Sequence[float]], positive_index: int = 1
) -> dict[str, Any] | None:
    """ROC curve points for validation/test evaluation plots."""
    true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probabilities, dtype=np.float64)
    if len(set(true.tolist())) < 2:
        return None
    fpr, tpr, thresholds = roc_curve((true == positive_index).astype(int), probs[:, positive_index])
    return {
        "fpr": [float(value) for value in fpr],
        "tpr": [float(value) for value in tpr],
        "thresholds": [float(value) for value in thresholds],
    }


def precision_recall_curve_data(
    y_true: Sequence[int], probabilities: np.ndarray | Sequence[Sequence[float]], positive_index: int = 1
) -> dict[str, Any] | None:
    """Precision-recall curve points for validation/test evaluation plots."""
    true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probabilities, dtype=np.float64)
    if len(set(true.tolist())) < 2:
        return None
    precision, recall, thresholds = precision_recall_curve(
        (true == positive_index).astype(int), probs[:, positive_index]
    )
    return {
        "precision": [float(value) for value in precision],
        "recall": [float(value) for value in recall],
        "thresholds": [float(value) for value in thresholds],
    }


def calibration_analysis(
    y_true: Sequence[int],
    probabilities: np.ndarray | Sequence[Sequence[float]],
    class_names: Sequence[str],
    positive_class: str | None = None,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Confidence/ECE analysis (validation/test reporting only; no test-set fitting)."""
    true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    probs = np.asarray(probabilities, dtype=np.float64)
    names = [str(name) for name in class_names]
    positive_name = str(positive_class) if positive_class is not None else names[-1]
    positive_index = names.index(positive_name) if positive_name in names else len(names) - 1
    if len(true) == 0 or probs.ndim != 2:
        return {"available": False, "note": "Calibration requires non-empty predictions."}
    predicted = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    correct = (predicted == true).astype(float)
    reliability: list[dict[str, Any]] = []
    ece = 0.0
    for bin_index in range(int(n_bins)):
        low = bin_index / float(n_bins)
        high = (bin_index + 1) / float(n_bins)
        mask = (confidence >= low) & (confidence < high if bin_index < n_bins - 1 else confidence <= high)
        count = int(mask.sum())
        if count == 0:
            reliability.append(
                {"bin": bin_index, "range": [low, high], "count": 0, "mean_confidence": None, "accuracy": None}
            )
            continue
        mean_confidence = float(confidence[mask].mean())
        accuracy = float(correct[mask].mean())
        ece += (count / len(true)) * abs(mean_confidence - accuracy)
        reliability.append(
            {
                "bin": bin_index,
                "range": [low, high],
                "count": count,
                "mean_confidence": mean_confidence,
                "accuracy": accuracy,
            }
        )
    correct_conf = confidence[correct == 1]
    incorrect_conf = confidence[correct == 0]
    return {
        "available": True,
        "positive_class": positive_name,
        "n_bins": int(n_bins),
        "num_samples": int(len(true)),
        "expected_calibration_error": float(ece),
        "reliability": reliability,
        "confidence_distribution": {
            "mean": float(confidence.mean()) if len(confidence) else None,
            "min": float(confidence.min()) if len(confidence) else None,
            "max": float(confidence.max()) if len(confidence) else None,
            "median": float(np.median(confidence)) if len(confidence) else None,
            "fraction_at_least_0_99": float((confidence >= 0.99).mean()) if len(confidence) else None,
        },
        "correct_confidence_mean": float(correct_conf.mean()) if len(correct_conf) else None,
        "incorrect_confidence_mean": float(incorrect_conf.mean()) if len(incorrect_conf) else None,
        "note": (
            "Confidence calibration is reported descriptively only. Probabilities are not "
            "claimed clinically calibrated without sufficient validation data, and no "
            "calibration was fitted on the test set."
        ),
    }


def render_metrics_markdown(metrics: dict[str, Any], title: str = "Screening Evaluation") -> str:
    lines = [f"# {title}", ""]
    lines.append(f"- **Samples:** {metrics['num_samples']}")
    lines.append(f"- **Accuracy:** {metrics['accuracy']:.4f}")
    lines.append(f"- **Balanced accuracy:** {metrics['balanced_accuracy']:.4f}")
    lines.append(f"- **Precision (macro):** {metrics['precision_macro']:.4f}")
    lines.append(f"- **Recall (macro):** {metrics['recall_macro']:.4f}")
    lines.append(f"- **F1 (macro):** {metrics['f1_macro']:.4f}")
    if "positive_class" in metrics:
        lines.append(f"- **Positive class:** {metrics['positive_class']}")
        lines.append(f"- **Precision (positive):** {metrics['precision']:.4f}")
        lines.append(f"- **Recall / sensitivity:** {metrics['recall']:.4f}")
        lines.append(f"- **Specificity:** {metrics['specificity']:.4f}")
        lines.append(f"- **F1 (positive):** {metrics['f1']:.4f}")
    lines.append(
        f"- **ROC-AUC:** {metrics['roc_auc'] if metrics['roc_auc'] is not None else 'N/A'}"
    )
    lines.append(f"- **ROC-AUC note:** {metrics['roc_auc_note']}")
    lines.append(
        f"- **PR-AUC:** {metrics.get('pr_auc') if metrics.get('pr_auc') is not None else 'N/A'}"
    )
    lines.append(f"- **PR-AUC note:** {metrics.get('pr_auc_note', 'PR-AUC not computed.')}")
    lines.append("")
    lines.append("## Per-class performance")
    lines.append("")
    lines.append("| Class | Precision | Recall | F1 | Specificity | Support |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name, values in metrics["per_class"].items():
        lines.append(
            f"| {name} | {values['precision']:.4f} | {values['recall']:.4f} | "
            f"{values['f1']:.4f} | {values['specificity']:.4f} | {values['support']} |"
        )
    lines.append("")
    lines.append("## Confusion matrix")
    lines.append("")
    names = metrics["class_names"]
    lines.append("| True \\ Predicted | " + " | ".join(names) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in names) + " |")
    for index, name in enumerate(names):
        row = metrics["confusion_matrix"][index]
        lines.append(f"| {name} | " + " | ".join(str(value) for value in row) + " |")
    lines.append("")
    lines.append(f"> {metrics['note']}")
    lines.append("")
    return "\n".join(lines)
