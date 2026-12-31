"""Reusable inference interface for the Swin Transformer screening stage."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from src.data.screening_dataset import (
    ScreeningDatasetError,
    ScreeningImageTransform,
    ScreeningTransformConfig,
)
from src.models.screening.swin_transformer import ScreeningModelConfig, SwinScreeningModel
from src.preprocessing.fse import FSEConfig, FSEPreprocessor, to_grayscale
from src.preprocessing.pipeline import ImageLoadError, load_image
from src.utils.device import resolve_device, to_device_non_blocking


class ScreeningInferenceError(RuntimeError):
    """Raised when a screening checkpoint or input image cannot be processed."""


def _load_checkpoint(path: Path | str, map_location: Any = "cpu") -> dict[str, Any]:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise ScreeningInferenceError(f"Checkpoint not found: {checkpoint_path}")
    try:
        payload = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    except TypeError:  # older torch
        payload = torch.load(checkpoint_path, map_location=map_location)
    except Exception as exc:
        raise ScreeningInferenceError(f"Failed to load checkpoint {checkpoint_path}: {exc}") from exc
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ScreeningInferenceError(f"Invalid screening checkpoint: {checkpoint_path}")
    return payload


class ScreeningInference:
    """Load a trained Swin screening checkpoint and predict on angiography keyframes."""

    def __init__(
        self,
        checkpoint_path: Path | str,
        device: str | torch.device = "auto",
        default_apply_fse: bool = False,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = (
            device if isinstance(device, torch.device) else resolve_device(str(device))
        )
        self.checkpoint = _load_checkpoint(self.checkpoint_path, map_location=self.device)
        self.class_names = [str(name) for name in self.checkpoint.get("class_names", [])]
        model_config_data = self.checkpoint.get("model_config", {}) or {}
        if self.class_names and "classes" not in model_config_data:
            model_config_data = {**model_config_data, "classes": self.class_names}
        self.model_config = ScreeningModelConfig.from_mapping(model_config_data)
        if self.class_names and self.class_names != self.model_config.classes:
            raise ScreeningInferenceError(
                f"Checkpoint class_names {self.class_names} do not match model classes "
                f"{self.model_config.classes}"
            )
        self.class_names = list(self.model_config.classes)

        self.model = SwinScreeningModel(self.model_config)
        try:
            self.model.load_state_dict(self.checkpoint["model_state_dict"], strict=True)
        except Exception as exc:
            raise ScreeningInferenceError(
                f"Checkpoint weights do not match the screening model: {exc}"
            ) from exc
        self.model.to(self.device)
        self.model.eval()

        preprocessing = self.checkpoint.get("preprocessing", {}) or {}
        transform_data = preprocessing.get("transform", preprocessing)
        self.transform_config = ScreeningTransformConfig(
            image_size=tuple(transform_data.get("image_size", self.model_config.image_size)),
            in_chans=int(transform_data.get("in_chans", self.model_config.in_chans)),
            normalize=bool(transform_data.get("normalize", True)),
            mean=tuple(transform_data.get("mean", [0.5])),
            std=tuple(transform_data.get("std", [0.5])),
        )
        self.transform = ScreeningImageTransform(self.transform_config)

        fse_block = preprocessing.get("fse")
        self.fse_processor = (
            FSEPreprocessor(FSEConfig.from_mapping(fse_block)) if fse_block else None
        )
        self.default_apply_fse = bool(default_apply_fse)

    @property
    def positive_class(self) -> str | None:
        return self.checkpoint.get("training_config", {}).get("positive_class")

    def _prepare_tensor(
        self,
        image: str | Path | np.ndarray,
        apply_fse: bool | None,
    ) -> torch.Tensor:
        use_fse = self.default_apply_fse if apply_fse is None else bool(apply_fse)
        try:
            if isinstance(image, (str, Path)):
                array = load_image(image, grayscale=True)
            else:
                array = np.asarray(image)
                if array.ndim == 3:
                    array = to_grayscale(array, channel_order="bgr")
                if array.ndim != 2:
                    raise ScreeningInferenceError(
                        f"Expected a 2-D grayscale or 3-D image array, got shape {array.shape}"
                    )
            if use_fse:
                if self.fse_processor is None:
                    raise ScreeningInferenceError(
                        "FSE preprocessing requested but checkpoint contains no FSE configuration"
                    )
                array = self.fse_processor.process(array)
            return self.transform.transform_array(array)
        except ScreeningInferenceError:
            raise
        except (ImageLoadError, ScreeningDatasetError, ValueError) as exc:
            source = str(image) if isinstance(image, (str, Path)) else "array"
            raise ScreeningInferenceError(f"Invalid screening input {source}: {exc}") from exc

    def predict(
        self,
        image: str | Path | np.ndarray,
        apply_fse: bool | None = None,
    ) -> dict[str, Any]:
        """Predict one keyframe; returns class, probabilities and confidence."""
        tensor = self._prepare_tensor(image, apply_fse)
        with torch.inference_mode():
            batch = tensor.unsqueeze(0).to(self.device, non_blocking=True)
            logits = self.model(batch)
            probabilities = torch.softmax(logits.float(), dim=-1)[0].detach().cpu().numpy()
        predicted_index = int(probabilities.argmax())
        return {
            "predicted_index": predicted_index,
            "predicted_class": self.class_names[predicted_index],
            "confidence": float(probabilities[predicted_index]),
            "probabilities": {
                name: float(probabilities[index])
                for index, name in enumerate(self.class_names)
            },
            "logits": [float(value) for value in logits[0].detach().float().cpu().tolist()],
            "input": str(image) if isinstance(image, (str, Path)) else "array",
            "apply_fse": self.default_apply_fse if apply_fse is None else bool(apply_fse),
        }

    def predict_batch(
        self,
        images: Sequence[str | Path | np.ndarray],
        apply_fse: bool | None = None,
        batch_size: int = 8,
    ) -> list[dict[str, Any]]:
        """Batched prediction; invalid inputs produce an error entry instead of being dropped."""
        items = list(images)
        results: list[dict[str, Any] | None] = [None] * len(items)
        valid_positions: list[int] = []
        valid_tensors: list[torch.Tensor] = []
        for position, item in enumerate(items):
            try:
                valid_tensors.append(self._prepare_tensor(item, apply_fse))
                valid_positions.append(position)
            except ScreeningInferenceError as exc:
                results[position] = {
                    "error": str(exc),
                    "input": str(item) if isinstance(item, (str, Path)) else "array",
                }

        batch_size = max(1, int(batch_size))
        for start in range(0, len(valid_positions), batch_size):
            chunk_positions = valid_positions[start : start + batch_size]
            chunk_tensors = valid_tensors[start : start + batch_size]
            chunk = torch.stack(chunk_tensors, dim=0)
            with torch.inference_mode():
                batch = to_device_non_blocking(chunk, self.device)
                logits = self.model(batch)
                probabilities = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            for row, position in enumerate(chunk_positions):
                probs = probabilities[row]
                predicted_index = int(probs.argmax())
                item = items[position]
                results[position] = {
                    "predicted_index": predicted_index,
                    "predicted_class": self.class_names[predicted_index],
                    "confidence": float(probs[predicted_index]),
                    "probabilities": {
                        name: float(probs[index])
                        for index, name in enumerate(self.class_names)
                    },
                    "logits": [float(value) for value in logits[row].detach().float().cpu().tolist()],
                    "input": str(item) if isinstance(item, (str, Path)) else "array",
                    "apply_fse": self.default_apply_fse if apply_fse is None else bool(apply_fse),
                }
        return [result for result in results if result is not None]
