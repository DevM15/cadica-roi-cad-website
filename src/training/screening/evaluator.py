"""Evaluation loop for the screening model."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.training.screening.metrics import compute_classification_metrics
from src.utils.device import autocast_context, to_device_non_blocking


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    class_names: list[str],
    criterion: nn.Module | None = None,
    mixed_precision: bool = False,
    positive_class: str | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Run validation/test inference and return loss, metrics and predictions.

    ``threshold`` is the documented default decision rule: argmax for multiclass,
    positive-class probability >= threshold for binary.
    """
    model.eval()
    use_amp = bool(mixed_precision and device.type == "cuda" and torch.cuda.is_available())
    total_loss = 0.0
    total_count = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    probabilities: list[list[float]] = []
    indices: list[int] = []

    for batch in dataloader:
        images = to_device_non_blocking(batch["image"], device)
        labels = batch["label"].to(device, non_blocking=True)
        with autocast_context(device, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels) if criterion is not None else None
        batch_probs = torch.softmax(logits.detach().float(), dim=-1).cpu().numpy()
        batch_labels = labels.detach().cpu().numpy().astype(int).tolist()
        if len(class_names) == 2:
            positive_name = positive_class if positive_class is not None else class_names[1]
            positive_index = class_names.index(positive_name)
            binary_pred = (batch_probs[:, positive_index] >= float(threshold)).astype(int)
            batch_pred = np.where(binary_pred == 1, positive_index, 1 - positive_index)
        else:
            batch_pred = batch_probs.argmax(axis=1).astype(int)
        y_true.extend(batch_labels)
        y_pred.extend(batch_pred.tolist())
        probabilities.extend(batch_probs.tolist())
        indices.extend(batch["index"].detach().cpu().numpy().astype(int).tolist())
        if loss is not None:
            total_loss += float(loss.item()) * len(batch_labels)
            total_count += len(batch_labels)

    metrics = compute_classification_metrics(
        y_true,
        y_pred,
        np.asarray(probabilities),
        class_names,
        positive_class=positive_class,
    )
    return {
        "loss": (total_loss / total_count) if total_count > 0 else None,
        "metrics": metrics,
        "indices": indices,
        "true_labels": y_true,
        "predicted_labels": y_pred,
        "probabilities": probabilities,
        "threshold": float(threshold),
    }


def build_prediction_records(
    samples: list[Any],
    indices: list[int],
    true_labels: list[int],
    predicted_labels: list[int],
    probabilities: list[list[float]],
    class_names: list[str],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for position, index in enumerate(indices):
        sample = samples[int(index)]
        probs = probabilities[position]
        predicted_index = int(predicted_labels[position])
        records.append(
            {
                "sample_id": sample.sample_id,
                "patient_id": sample.patient_id,
                "video_id": sample.video_id,
                "split": sample.split,
                "image_path": sample.image_path,
                "true_index": int(true_labels[position]),
                "true_label": class_names[int(true_labels[position])],
                "predicted_index": predicted_index,
                "predicted_label": class_names[predicted_index],
                "confidence": float(max(probs)),
                "probabilities": {
                    name: float(probs[class_index])
                    for class_index, name in enumerate(class_names)
                },
            }
        )
    return records
