"""Training pipeline for Swin Transformer screening."""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.training.screening.evaluator import evaluate_model
from src.training.screening.metrics import compute_classification_metrics
from src.utils.config import resolve_path
from src.utils.device import (
    autocast_context,
    dataloader_pin_memory,
    get_device_info,
    resolve_device,
    to_device_non_blocking,
)

_TRAINING_ERROR_MARKER = True


def compute_balanced_class_weights(
    labels: list[int] | np.ndarray,
    class_names: list[str],
) -> list[float]:
    """Inverse-frequency class weights from training labels only."""
    array = np.asarray(labels, dtype=np.int64).reshape(-1)
    counts = np.bincount(array, minlength=len(class_names)).astype(np.float64)
    if len(array) == 0 or np.any(counts <= 0):
        raise TrainingError(
            "Cannot compute balanced class weights: every class must have at least one training sample"
        )
    weights = len(array) / (len(class_names) * counts)
    return [float(value) for value in weights]


class TrainingError(RuntimeError):
    """Raised for invalid training configuration or state."""


class TrainingOOMError(TrainingError):
    """Raised with actionable guidance when CUDA runs out of memory."""


def seed_everything(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_dataloader(
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    seed: int,
    pin_memory: bool = False,
) -> DataLoader:
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=max(1, int(batch_size)),
        shuffle=bool(shuffle),
        num_workers=max(0, int(num_workers)),
        pin_memory=bool(pin_memory),
        generator=generator,
        worker_init_fn=_seed_worker if int(num_workers) > 0 else None,
        drop_last=False,
    )


@dataclass
class ScreeningTrainingConfig:
    # NOTE: the engineering specification and Paper 4 do not state screening
    # optimizer/epoch/LR values. These are explicit configurable placeholders.
    seed: int = 42
    batch_size: int = 16
    num_workers: int = 4
    epochs: int = 10
    optimizer: str = "adamw"
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    momentum: float = 0.9
    scheduler_name: str = "cosine"
    scheduler_eta_min: float = 1e-6
    scheduler_step_size: int = 10
    scheduler_gamma: float = 0.1
    mixed_precision: bool = True
    grad_clip_norm: float | None = 1.0
    checkpoint_dir: Path = field(default_factory=lambda: resolve_path("outputs/screening/checkpoints"))
    report_dir: Path = field(default_factory=lambda: resolve_path("outputs/screening/reports"))
    prediction_dir: Path = field(default_factory=lambda: resolve_path("outputs/screening/predictions"))
    log_dir: Path = field(default_factory=lambda: resolve_path("logs/screening"))
    resume_from: Path | None = None
    save_every_epochs: int = 1
    best_metric: str = "val_loss"
    early_stopping_patience: int | None = None
    pin_memory: bool = True
    class_weights: list[float] | None = None
    use_class_weights: bool = True
    decision_threshold: float = 0.5
    device: str = "auto"
    positive_class: str | None = None
    validation_fraction: float = 0.15
    protected_output_dir: bool = False

    def __post_init__(self) -> None:
        self.seed = int(self.seed)
        self.batch_size = int(self.batch_size)
        if self.batch_size <= 0:
            raise TrainingError("batch_size must be positive")
        self.num_workers = int(max(0, self.num_workers))
        self.epochs = int(self.epochs)
        if self.epochs <= 0:
            raise TrainingError("epochs must be positive")
        self.optimizer = str(self.optimizer).lower()
        if self.optimizer not in {"adamw", "adam", "sgd"}:
            raise TrainingError("optimizer must be adamw | adam | sgd")
        self.learning_rate = float(self.learning_rate)
        if self.learning_rate <= 0:
            raise TrainingError("learning_rate must be positive")
        self.weight_decay = float(self.weight_decay)
        self.momentum = float(self.momentum)
        self.scheduler_name = str(self.scheduler_name).lower()
        if self.scheduler_name not in {"cosine", "step", "none"}:
            raise TrainingError("scheduler name must be cosine | step | none")
        self.scheduler_eta_min = float(self.scheduler_eta_min)
        self.scheduler_step_size = int(max(1, self.scheduler_step_size))
        self.scheduler_gamma = float(self.scheduler_gamma)
        self.mixed_precision = bool(self.mixed_precision)
        self.checkpoint_dir = resolve_path(self.checkpoint_dir)
        self.report_dir = resolve_path(self.report_dir)
        self.prediction_dir = resolve_path(self.prediction_dir)
        self.log_dir = resolve_path(self.log_dir)
        if self.resume_from is not None:
            self.resume_from = resolve_path(self.resume_from)
        self.save_every_epochs = int(max(0, self.save_every_epochs))
        self.best_metric = str(self.best_metric).lower()
        if self.best_metric not in {
            "val_loss",
            "val_accuracy",
            "val_f1",
            "val_roc_auc",
        }:
            raise TrainingError(
                "best_metric must be val_loss | val_accuracy | val_f1 | val_roc_auc"
            )
        if self.early_stopping_patience is not None:
            self.early_stopping_patience = int(max(1, self.early_stopping_patience))
        if self.grad_clip_norm is not None:
            self.grad_clip_norm = float(self.grad_clip_norm)
        if self.class_weights is not None:
            self.class_weights = [float(value) for value in self.class_weights]
        self.use_class_weights = bool(self.use_class_weights)
        self.decision_threshold = float(self.decision_threshold)
        if not 0.0 < self.decision_threshold < 1.0:
            raise TrainingError("decision_threshold must be between 0 and 1 (exclusive)")
        self.pin_memory = bool(self.pin_memory)
        self.protected_output_dir = bool(self.protected_output_dir)
        self.device = str(self.device or "auto")

    @classmethod
    def from_configs(
        cls,
        training_config: dict[str, Any],
        model_config: dict[str, Any] | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> "ScreeningTrainingConfig":
        block = (training_config.get("screening", {}) or {})
        scheduler = block.get("scheduler", {}) or {}
        model_screening = ((model_config or {}).get("stages", {}) or {}).get("screening", {}) or {}
        classes = [str(name) for name in model_screening.get("classes", ["nonlesion", "lesion"])]
        values: dict[str, Any] = {
            "seed": block.get("seed", training_config.get("seed", 42)),
            "batch_size": block.get("batch_size", training_config.get("batch_size", 16)),
            "num_workers": block.get("num_workers", training_config.get("num_workers", 4)),
            "epochs": block.get("epochs", 10),
            "optimizer": block.get("optimizer", "adamw"),
            "learning_rate": block.get("learning_rate", 1e-4),
            "weight_decay": block.get("weight_decay", 1e-4),
            "momentum": block.get("momentum", 0.9),
            "scheduler_name": scheduler.get("name", "cosine"),
            "scheduler_eta_min": scheduler.get("eta_min", 1e-6),
            "scheduler_step_size": scheduler.get("step_size", 10),
            "scheduler_gamma": scheduler.get("gamma", 0.1),
            "mixed_precision": block.get("mixed_precision", True),
            "grad_clip_norm": block.get("grad_clip_norm", 1.0),
            "checkpoint_dir": block.get("checkpoint_dir", "outputs/screening/checkpoints"),
            "report_dir": block.get("report_dir", "outputs/screening/reports"),
            "prediction_dir": block.get("prediction_dir", "outputs/screening/predictions"),
            "log_dir": block.get("log_dir", "logs/screening"),
            "resume_from": block.get("resume_from"),
            "save_every_epochs": block.get("save_every_epochs", 1),
            "best_metric": block.get("best_metric", "val_loss"),
            "early_stopping_patience": block.get("early_stopping_patience"),
            "pin_memory": block.get("pin_memory", True),
            "class_weights": block.get("class_weights"),
            "use_class_weights": block.get("use_class_weights", True),
            "decision_threshold": block.get("decision_threshold", 0.5),
            "device": block.get("device", training_config.get("device", "auto")),
            "positive_class": block.get("positive_class", classes[1] if len(classes) > 1 else None),
            "validation_fraction": block.get("validation_fraction", 0.15),
            "protected_output_dir": block.get("protected_output_dir", False),
        }
        for key, value in (overrides or {}).items():
            if value is not None:
                values[key] = value
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "batch_size": self.batch_size,
            "num_workers": self.num_workers,
            "epochs": self.epochs,
            "optimizer": self.optimizer,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "momentum": self.momentum,
            "scheduler_name": self.scheduler_name,
            "scheduler_eta_min": self.scheduler_eta_min,
            "scheduler_step_size": self.scheduler_step_size,
            "scheduler_gamma": self.scheduler_gamma,
            "mixed_precision": self.mixed_precision,
            "grad_clip_norm": self.grad_clip_norm,
            "checkpoint_dir": str(self.checkpoint_dir),
            "report_dir": str(self.report_dir),
            "prediction_dir": str(self.prediction_dir),
            "log_dir": str(self.log_dir),
            "resume_from": str(self.resume_from) if self.resume_from else None,
            "save_every_epochs": self.save_every_epochs,
            "best_metric": self.best_metric,
            "early_stopping_patience": self.early_stopping_patience,
            "pin_memory": self.pin_memory,
            "class_weights": self.class_weights,
            "use_class_weights": self.use_class_weights,
            "decision_threshold": self.decision_threshold,
            "device": self.device,
            "positive_class": self.positive_class,
            "validation_fraction": self.validation_fraction,
            "protected_output_dir": self.protected_output_dir,
        }


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


class ScreeningTrainer:
    """Reusable trainer with validation, checkpointing, resume and AMP support."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: ScreeningTrainingConfig,
        class_names: list[str],
        model_config: dict[str, Any],
        preprocessing_config: dict[str, Any] | None = None,
        split_summary: dict[str, Any] | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.class_names = [str(name) for name in class_names]
        self.model_config = dict(model_config)
        self.preprocessing_config = dict(preprocessing_config or {})
        self.split_summary = dict(split_summary or {})
        self.device = device if device is not None else resolve_device(config.device)
        self.model.to(self.device)

        if config.positive_class is not None:
            if config.positive_class not in self.class_names:
                raise TrainingError(
                    f"positive_class '{config.positive_class}' is not in {self.class_names}"
                )
            self.positive_class = config.positive_class
        else:
            self.positive_class = self.class_names[1] if len(self.class_names) > 1 else self.class_names[0]

        explicit_weights = config.class_weights
        if explicit_weights is not None and len(explicit_weights) != len(self.class_names):
            raise TrainingError("class_weights length must match number of classes")
        weights_list = explicit_weights
        self.class_weights_source = "explicit_config" if explicit_weights is not None else None
        if explicit_weights is None and config.use_class_weights:
            train_labels = []
            train_dataset = getattr(train_loader, "dataset", None)
            train_samples = getattr(train_dataset, "samples", None)
            if train_samples is not None:
                train_labels = [int(sample.label_index) for sample in train_samples]
            if train_labels:
                weights_list = compute_balanced_class_weights(train_labels, self.class_names)
                self.class_weights_source = "balanced_training_labels"
        self.effective_class_weights = weights_list
        weights_tensor = None
        if weights_list is not None:
            weights_tensor = torch.tensor(weights_list, dtype=torch.float32, device=self.device)
        self.criterion = nn.CrossEntropyLoss(weight=weights_tensor)
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        self.use_amp = bool(
            config.mixed_precision and self.device.type == "cuda" and torch.cuda.is_available()
        )
        self.scaler = (
            torch.amp.GradScaler("cuda", enabled=True) if self.use_amp else None
        )
        self.history: list[dict[str, Any]] = []
        self.best_value: float | None = None
        self.best_epoch: int | None = None
        self.start_epoch = 0
        self.config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.config.report_dir.mkdir(parents=True, exist_ok=True)
        self.config.log_dir.mkdir(parents=True, exist_ok=True)
        self.config.prediction_dir.mkdir(parents=True, exist_ok=True)

    def _build_optimizer(self) -> torch.optim.Optimizer:
        params = self.model.parameters()
        if self.config.optimizer == "adamw":
            return torch.optim.AdamW(
                params,
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )
        if self.config.optimizer == "adam":
            return torch.optim.Adam(
                params,
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )
        return torch.optim.SGD(
            params,
            lr=self.config.learning_rate,
            momentum=self.config.momentum,
            weight_decay=self.config.weight_decay,
        )

    def _build_scheduler(self) -> torch.optim.lr_scheduler.LRScheduler | None:
        if self.config.scheduler_name == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=max(1, self.config.epochs),
                eta_min=self.config.scheduler_eta_min,
            )
        if self.config.scheduler_name == "step":
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.scheduler_step_size,
                gamma=self.config.scheduler_gamma,
            )
        return None

    def _checkpoint_payload(self, completed_epochs: int) -> dict[str, Any]:
        return {
            "checkpoint_version": 1,
            "epoch": int(completed_epochs),
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "scaler_state_dict": self.scaler.state_dict() if self.scaler else None,
            "best_metric": self.config.best_metric,
            "best_value": self.best_value,
            "best_epoch": self.best_epoch,
            "class_names": list(self.class_names),
            "model_config": self.model_config,
            "preprocessing": self.preprocessing_config,
            "training_config": self.config.to_dict(),
            "class_weights": self.effective_class_weights,
            "class_weights_source": self.class_weights_source,
            "decision_threshold": self.config.decision_threshold,
            "split_summary": self.split_summary,
            "history": self.history,
            "device": str(self.device),
        }

    def save_checkpoint(self, path: Path | str, completed_epochs: int) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        torch.save(self._checkpoint_payload(completed_epochs), temporary)
        os.replace(temporary, target)
        return target

    @staticmethod
    def load_checkpoint_file(path: Path | str, map_location: Any = "cpu") -> dict[str, Any]:
        checkpoint_path = Path(path)
        if not checkpoint_path.is_file():
            raise TrainingError(f"Checkpoint not found: {checkpoint_path}")
        try:
            payload = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        except TypeError:  # older torch without weights_only
            payload = torch.load(checkpoint_path, map_location=map_location)
        if not isinstance(payload, dict) or "model_state_dict" not in payload:
            raise TrainingError(f"Invalid checkpoint payload: {checkpoint_path}")
        return payload

    def resume_from_checkpoint(self, path: Path | str) -> dict[str, Any]:
        payload = self.load_checkpoint_file(path, map_location=self.device)
        if list(payload.get("class_names", self.class_names)) != self.class_names:
            raise TrainingError(
                f"Checkpoint classes {payload.get('class_names')} do not match {self.class_names}"
            )
        saved_model_config = payload.get("model_config", {}) or {}
        for key in ("model_name", "in_chans", "num_classes"):
            if key in saved_model_config and str(saved_model_config[key]) != str(self.model_config.get(key)):
                raise TrainingError(
                    f"Checkpoint model config mismatch for '{key}': "
                    f"{saved_model_config[key]} vs {self.model_config.get(key)}"
                )
        self.model.load_state_dict(payload["model_state_dict"], strict=True)
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        if self.scheduler is not None and payload.get("scheduler_state_dict") is not None:
            self.scheduler.load_state_dict(payload["scheduler_state_dict"])
        if self.scaler is not None and payload.get("scaler_state_dict") is not None:
            self.scaler.load_state_dict(payload["scaler_state_dict"])
        self.start_epoch = int(payload.get("epoch", 0))
        self.best_value = payload.get("best_value")
        self.best_epoch = payload.get("best_epoch")
        self.history = list(payload.get("history", []))
        return payload

    @staticmethod
    def _is_oom(exc: BaseException) -> bool:
        if isinstance(exc, getattr(torch, "OutOfMemoryError", ())):
            return True
        if isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", ())):
            return True
        return "out of memory" in str(exc).lower()

    def _handle_oom(self, exc: BaseException) -> TrainingOOMError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return TrainingOOMError(
            "CUDA out of memory during screening training. Reduce training.screening.batch_size, "
            "increase gradient accumulation/step skipping, or use a smaller input size. "
            "The CUDA cache was cleared."
        )

    def _train_epoch(self, epoch_index: int) -> dict[str, Any]:
        self.model.train()
        total_loss = 0.0
        total_count = 0
        y_true: list[int] = []
        y_pred: list[int] = []
        probabilities: list[list[float]] = []
        start = time.perf_counter()
        for batch in self.train_loader:
            try:
                images = to_device_non_blocking(batch["image"], self.device)
                labels = batch["label"].to(self.device, non_blocking=True)
                self.optimizer.zero_grad(set_to_none=True)
                with autocast_context(self.device, enabled=self.use_amp):
                    logits = self.model(images)
                    loss = self.criterion(logits, labels)
                if not torch.isfinite(loss):
                    raise TrainingError("Non-finite training loss encountered")
                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    if self.config.grad_clip_norm is not None:
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                    if self.config.grad_clip_norm is not None:
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
                    self.optimizer.step()
            except Exception as exc:
                if self._is_oom(exc):
                    raise self._handle_oom(exc) from exc
                raise
            batch_probs = torch.softmax(logits.detach().float(), dim=-1).cpu().numpy()
            batch_labels = labels.detach().cpu().numpy().astype(int).tolist()
            y_true.extend(batch_labels)
            y_pred.extend(batch_probs.argmax(axis=1).astype(int).tolist())
            probabilities.extend(batch_probs.tolist())
            total_loss += float(loss.item()) * len(batch_labels)
            total_count += len(batch_labels)

        # Recompute predictions at the configured threshold for training-metric
        # consistency (default 0.5; argmax for binary is probability > 0.5).
        if len(self.class_names) == 2:
            positive_index = self.class_names.index(self.positive_class)
            prob_array = np.asarray(probabilities)
            y_pred = np.where(
                prob_array[:, positive_index] >= self.config.decision_threshold,
                positive_index,
                1 - positive_index,
            ).astype(int).tolist()
        metrics = compute_classification_metrics(
            y_true,
            y_pred,
            np.asarray(probabilities),
            self.class_names,
            positive_class=self.positive_class,
        )
        return {
            "loss": total_loss / total_count if total_count else None,
            "metrics": metrics,
            "epoch_seconds": time.perf_counter() - start,
            "samples": total_count,
        }

    def _validate_epoch(self) -> dict[str, Any]:
        try:
            result = evaluate_model(
                self.model,
                self.val_loader,
                self.device,
                self.class_names,
                criterion=self.criterion,
                mixed_precision=self.use_amp,
                positive_class=self.positive_class,
                threshold=self.config.decision_threshold,
            )
        except Exception as exc:
            if self._is_oom(exc):
                raise self._handle_oom(exc) from exc
            raise
        return {"loss": result["loss"], "metrics": result["metrics"]}

    def _best_metric_value(self, val_loss: float | None, val_metrics: dict[str, Any]) -> tuple[float | None, str]:
        metric = self.config.best_metric
        if metric == "val_loss":
            return val_loss, "val_loss"
        key_map = {
            "val_accuracy": "accuracy",
            "val_f1": "f1" if len(self.class_names) == 2 else "f1_macro",
            "val_roc_auc": "roc_auc",
        }
        key = key_map[metric]
        value = val_metrics.get(key)
        if value is None:
            return val_loss, "val_loss (fallback: requested metric unavailable)"
        return float(value), metric

    def fit(self, epochs: int | None = None) -> dict[str, Any]:
        train_dataset_len = len(getattr(self.train_loader, "dataset", []))
        val_dataset_len = len(getattr(self.val_loader, "dataset", []))
        if train_dataset_len == 0 or val_dataset_len == 0:
            raise TrainingError(
                "Validation loader is empty or training loader is empty: loaders must be non-empty. "
                f"Train samples={train_dataset_len}, validation samples={val_dataset_len}."
            )
        if self.config.protected_output_dir:
            protected_dir = self.config.checkpoint_dir
            marker = protected_dir / ".step31_protected.json"
            if not marker.is_file():
                protected_dir.mkdir(parents=True, exist_ok=True)
                marker.write_text(
                    json.dumps(
                        {
                            "preserved_from": "Step 3 smoke run",
                            "note": "Existing checkpoints are preserved; Step 3.1 full-training uses protected subdirectories.",
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
        if epochs is not None:
            self.config.epochs = int(epochs)
            if isinstance(self.scheduler, torch.optim.lr_scheduler.CosineAnnealingLR):
                self.scheduler.T_max = max(1, self.config.epochs)

        if self.config.resume_from is not None:
            self.resume_from_checkpoint(self.config.resume_from)

        patience_counter = 0
        for epoch_index in range(self.start_epoch, self.config.epochs):
            epoch_start = time.perf_counter()
            train_result = self._train_epoch(epoch_index)
            val_result = self._validate_epoch()
            if self.scheduler is not None:
                self.scheduler.step()
            current_lr = float(self.optimizer.param_groups[0]["lr"])
            metric_value, metric_name = self._best_metric_value(val_result["loss"], val_result["metrics"])

            completed_epochs = epoch_index + 1
            history_entry = {
                "epoch": completed_epochs,
                "train_loss": train_result["loss"],
                "val_loss": val_result["loss"],
                "train_metrics": train_result["metrics"],
                "val_metrics": val_result["metrics"],
                "learning_rate": current_lr,
                "best_metric_used": metric_name,
                "epoch_seconds": time.perf_counter() - epoch_start,
            }
            self.history.append(history_entry)

            lowered = self.config.best_metric == "val_loss" or metric_name.startswith("val_loss")
            improved = False
            if metric_value is not None:
                if self.best_value is None:
                    improved = True
                elif lowered:
                    improved = metric_value < self.best_value
                else:
                    improved = metric_value > self.best_value
            if improved:
                self.best_value = float(metric_value)
                self.best_epoch = completed_epochs
                patience_counter = 0
                self.save_checkpoint(self.config.checkpoint_dir / "best.pt", completed_epochs)
            else:
                patience_counter += 1

            last_path = self.save_checkpoint(self.config.checkpoint_dir / "last.pt", completed_epochs)
            if (
                self.config.save_every_epochs > 0
                and completed_epochs % self.config.save_every_epochs == 0
            ):
                self.save_checkpoint(
                    self.config.checkpoint_dir / f"epoch_{completed_epochs:03d}.pt",
                    completed_epochs,
                )

            _atomic_json(self.config.report_dir / "training_history.json", self.history)
            with (self.config.log_dir / "train_log.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(history_entry, ensure_ascii=False, default=str) + "\n")

            val_metrics = val_result["metrics"]
            print(
                f"Epoch {completed_epochs}/{self.config.epochs} "
                f"train_loss={train_result['loss']:.4f} val_loss={val_result['loss']:.4f} "
                f"val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['f1']:.4f} "
                f"best={self.best_value}"
            )

            if (
                self.config.early_stopping_patience is not None
                and patience_counter >= self.config.early_stopping_patience
            ):
                print(
                    f"Early stopping after {completed_epochs} epochs "
                    f"(patience={self.config.early_stopping_patience})"
                )
                break

        completed = self.history[-1]["epoch"] if self.history else self.start_epoch
        summary = {
            "epochs_configured": self.config.epochs,
            "epochs_completed": completed,
            "best_metric": self.config.best_metric,
            "best_value": self.best_value,
            "best_epoch": self.best_epoch,
            "best_checkpoint": str(self.config.checkpoint_dir / "best.pt")
            if (self.config.checkpoint_dir / "best.pt").is_file()
            else None,
            "last_checkpoint": str(self.config.checkpoint_dir / "last.pt"),
            "class_names": list(self.class_names),
            "training_config": self.config.to_dict(),
            "class_weights": self.effective_class_weights,
            "class_weights_source": self.class_weights_source,
            "decision_threshold": self.config.decision_threshold,
            "model_config": self.model_config,
            "preprocessing": self.preprocessing_config,
            "split_summary": self.split_summary,
            "history": self.history,
            "device": str(self.device),
            "device_info": get_device_info(),
            "amp_enabled": self.use_amp,
            "note": (
                "Training and validation metrics are image-level only and do not establish "
                "clinical diagnostic performance."
            ),
        }
        _atomic_json(self.config.report_dir / "training_summary.json", summary)
        return summary
