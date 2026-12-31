"""Configurable Swin Transformer screening model backed by timm."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from src.models.screening.screening_head import ScreeningHead


class ScreeningModelError(RuntimeError):
    """Raised when the Swin Transformer backbone or pretrained weights cannot be built."""


@dataclass
class ScreeningModelConfig:
    model_name: str = "swin_tiny_patch4_window7_224"
    image_size: tuple[int, int] = (224, 224)  # (height, width)
    in_chans: int = 1
    num_classes: int = 2
    classes: list[str] = field(default_factory=lambda: ["nonlesion", "lesion"])
    pretrained: bool = False
    pretrained_source: str = "timm (HuggingFace Hub / timm registry)"
    drop_rate: float = 0.0
    attn_drop_rate: float = 0.0
    drop_path_rate: float = 0.1
    head_dropout: float = 0.2
    head_hidden_dim: int | None = None

    def __post_init__(self) -> None:
        self.model_name = str(self.model_name)
        if not self.model_name:
            raise ValueError("model_name must be non-empty")
        if len(self.image_size) != 2:
            raise ValueError("image_size must be [height, width]")
        self.image_size = (int(self.image_size[0]), int(self.image_size[1]))
        if self.image_size[0] <= 0 or self.image_size[1] <= 0:
            raise ValueError("image_size values must be positive")
        self.in_chans = int(self.in_chans)
        if self.in_chans <= 0:
            raise ValueError("in_chans must be positive")
        self.classes = [str(name) for name in self.classes]
        if not self.classes:
            raise ValueError("classes must be non-empty")
        self.num_classes = int(self.num_classes)
        if self.num_classes != len(self.classes):
            raise ValueError(
                f"num_classes={self.num_classes} does not match number of classes={len(self.classes)}"
            )
        for name in ["drop_rate", "attn_drop_rate", "drop_path_rate", "head_dropout"]:
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
            setattr(self, name, value)
        if self.head_hidden_dim is not None:
            self.head_hidden_dim = int(self.head_hidden_dim)
            if self.head_hidden_dim <= 0:
                raise ValueError("head_hidden_dim must be positive when provided")

    @classmethod
    def from_mapping(
        cls,
        mapping: dict[str, Any] | None = None,
        default_classes: list[str] | None = None,
    ) -> "ScreeningModelConfig":
        data = dict(mapping or {})
        classes = data.get("classes", default_classes or ["nonlesion", "lesion"])
        head = data.get("head", {}) or {}
        return cls(
            model_name=data.get("model_name", "swin_tiny_patch4_window7_224"),
            image_size=tuple(data.get("image_size", (224, 224))),
            in_chans=int(data.get("in_chans", 1)),
            num_classes=int(data.get("num_classes", len(classes))),
            classes=list(classes),
            pretrained=bool(data.get("pretrained", False)),
            pretrained_source=str(data.get("pretrained_source", "timm (HuggingFace Hub / timm registry)")),
            drop_rate=float(data.get("drop_rate", 0.0)),
            attn_drop_rate=float(data.get("attn_drop_rate", 0.0)),
            drop_path_rate=float(data.get("drop_path_rate", 0.1)),
            head_dropout=float(head.get("dropout", data.get("head_dropout", 0.2))),
            head_hidden_dim=head.get("hidden_dim", data.get("head_hidden_dim")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "image_size": list(self.image_size),
            "in_chans": self.in_chans,
            "num_classes": self.num_classes,
            "classes": list(self.classes),
            "pretrained": self.pretrained,
            "pretrained_source": self.pretrained_source,
            "drop_rate": self.drop_rate,
            "attn_drop_rate": self.attn_drop_rate,
            "drop_path_rate": self.drop_path_rate,
            "head_dropout": self.head_dropout,
            "head_hidden_dim": self.head_hidden_dim,
        }


class SwinScreeningModel(nn.Module):
    """Swin Transformer backbone with a configurable screening classification head."""

    def __init__(self, config: ScreeningModelConfig | dict[str, Any] | None = None) -> None:
        super().__init__()
        if isinstance(config, ScreeningModelConfig):
            self.config = config
        else:
            self.config = ScreeningModelConfig.from_mapping(config)

        try:
            import timm
        except ImportError as exc:  # pragma: no cover - dependency check
            raise ScreeningModelError(
                "timm is required for the Swin Transformer screening model. "
                "Install it with: pip install timm"
            ) from exc

        kwargs = {
            "pretrained": self.config.pretrained,
            "in_chans": self.config.in_chans,
            "img_size": self.config.image_size,
            "num_classes": 0,
            "drop_rate": self.config.drop_rate,
            "attn_drop_rate": self.config.attn_drop_rate,
            "drop_path_rate": self.config.drop_path_rate,
        }
        try:
            backbone = timm.create_model(self.config.model_name, **kwargs)
        except Exception as exc:
            if self.config.pretrained:
                raise ScreeningModelError(
                    f"Could not load pretrained Swin Transformer '{self.config.model_name}' "
                    f"from {self.config.pretrained_source}: {exc}. "
                    "Check network access / timm weight availability, or set "
                    "stages.screening.pretrained: false for explicit random initialization."
                ) from exc
            raise ScreeningModelError(
                f"Could not create Swin Transformer '{self.config.model_name}': {exc}"
            ) from exc

        num_features = getattr(backbone, "num_features", None)
        if num_features is None:
            try:
                num_features = int(backbone.feature_info.channels()[-1])
            except Exception as exc:
                raise ScreeningModelError(
                    f"Unable to determine feature dimension for '{self.config.model_name}'"
                ) from exc
        self.backbone = backbone
        self.num_features = int(num_features)
        self.head = ScreeningHead(
            in_features=self.num_features,
            num_classes=self.config.num_classes,
            dropout=self.config.head_dropout,
            hidden_dim=self.config.head_hidden_dim,
        )

    @property
    def class_names(self) -> list[str]:
        return list(self.config.classes)

    @property
    def num_classes(self) -> int:
        return self.config.num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected input tensor [B, C, H, W], got shape {tuple(x.shape)}")
        if x.shape[1] != self.config.in_chans:
            raise ValueError(
                f"Expected {self.config.in_chans} input channel(s), got {x.shape[1]}"
            )
        features = self.backbone(x)
        if features.ndim > 2:
            features = torch.flatten(features, 1)
        return self.head(features)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward(x), dim=-1)


def build_screening_model(
    config: ScreeningModelConfig | dict[str, Any] | None = None,
) -> SwinScreeningModel:
    return SwinScreeningModel(config)
