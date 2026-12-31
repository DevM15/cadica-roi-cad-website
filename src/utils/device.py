"""Device detection and CUDA/CPU helpers for Colab T4 and local development."""

from __future__ import annotations

import platform
import sys
from contextlib import nullcontext
from typing import Any

import torch


def get_device_info() -> dict[str, Any]:
    """Report CPU/GPU/CUDA details without assuming CUDA exists."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "device_count": torch.cuda.device_count(),
        "gpu": None,
        "fp16_supported": False,
    }
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        properties = torch.cuda.get_device_properties(0)
        major, minor = torch.cuda.get_device_capability(0)
        info["gpu"] = {
            "name": properties.name,
            "total_memory_bytes": int(properties.total_memory),
            "total_memory_gb": round(properties.total_memory / (1024**3), 2),
            "capability": f"{major}.{minor}",
            "multi_processor_count": int(properties.multi_processor_count),
        }
        info["fp16_supported"] = major >= 7
    return info


def resolve_device(preference: str = "auto") -> torch.device:
    """Resolve 'auto' | 'cpu' | 'cuda' | 'cuda:N' safely."""
    preference = str(preference or "auto").lower()
    if preference == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if preference.startswith("cuda"):
        if not torch.cuda.is_available():
            return torch.device("cpu")
        try:
            device = torch.device(preference)
        except (RuntimeError, ValueError):
            return torch.device("cuda:0")
        if device.type == "cuda" and device.index is not None:
            if device.index >= torch.cuda.device_count():
                return torch.device("cuda:0")
        return device
    return torch.device("cpu")


def dataloader_pin_memory(device: torch.device, requested: bool = True) -> bool:
    return bool(requested and device.type == "cuda" and torch.cuda.is_available())


def autocast_context(device: torch.device, enabled: bool = True) -> Any:
    """FP16 autocast for CUDA training; a safe no-op on CPU.

    FSE preprocessing itself is uint8 CPU OpenCV, so autocast is not used there.
    """
    if enabled and device.type == "cuda" and torch.cuda.is_available():
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def to_device_non_blocking(batch: Any, device: torch.device) -> Any:
    """Recursively move tensors to a device with non_blocking=True where possible."""
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, dict):
        return {key: to_device_non_blocking(value, device) for key, value in batch.items()}
    if isinstance(batch, (list, tuple)):
        return type(batch)(to_device_non_blocking(value, device) for value in batch)
    return batch


def cuda_memory_summary() -> dict[str, Any] | None:
    if not torch.cuda.is_available():
        return None
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "max_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "max_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }
