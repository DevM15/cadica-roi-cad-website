"""Screening training package."""

from src.training.screening.evaluator import build_prediction_records, evaluate_model
from src.training.screening.metrics import (
    calibration_analysis,
    compute_classification_metrics,
    precision_recall_curve_data,
    render_metrics_markdown,
    roc_curve_data,
)
from src.training.screening.trainer import (
    ScreeningTrainer,
    ScreeningTrainingConfig,
    TrainingError,
    TrainingOOMError,
    compute_balanced_class_weights,
    make_dataloader,
    seed_everything,
)

__all__ = [
    "ScreeningTrainer",
    "ScreeningTrainingConfig",
    "TrainingError",
    "TrainingOOMError",
    "build_prediction_records",
    "calibration_analysis",
    "compute_balanced_class_weights",
    "compute_classification_metrics",
    "evaluate_model",
    "make_dataloader",
    "precision_recall_curve_data",
    "render_metrics_markdown",
    "roc_curve_data",
    "seed_everything",
]
