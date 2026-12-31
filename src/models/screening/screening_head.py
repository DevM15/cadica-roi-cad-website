"""Classification head for the Swin Transformer screening model."""

from __future__ import annotations

import torch
from torch import nn


class ScreeningHead(nn.Module):
    """Dropout + linear classification head (optionally with one hidden layer)."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        dropout: float = 0.0,
        hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        if in_features <= 0:
            raise ValueError("in_features must be positive")
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        if not 0.0 <= float(dropout) <= 1.0:
            raise ValueError("dropout must be in [0, 1]")
        self.in_features = int(in_features)
        self.num_classes = int(num_classes)
        layers: list[nn.Module] = [nn.Dropout(float(dropout))]
        if hidden_dim is not None:
            hidden_dim = int(hidden_dim)
            if hidden_dim <= 0:
                raise ValueError("hidden_dim must be positive when provided")
            layers.extend(
                [
                    nn.Linear(self.in_features, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(float(dropout)),
                    nn.Linear(hidden_dim, self.num_classes),
                ]
            )
        else:
            layers.append(nn.Linear(self.in_features, self.num_classes))
        self.layers = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)
