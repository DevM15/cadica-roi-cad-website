"""CPU/GPU compatibility checks for device utilities."""

from __future__ import annotations

import torch

from src.utils.device import (
    autocast_context,
    dataloader_pin_memory,
    get_device_info,
    resolve_device,
    to_device_non_blocking,
)


def test_device_info_has_expected_keys():
    info = get_device_info()
    for key in [
        "python",
        "torch",
        "cuda_available",
        "cuda_version",
        "device_count",
        "gpu",
        "fp16_supported",
    ]:
        assert key in info


def test_cpu_resolution_and_pin_memory_fallback():
    device = resolve_device("cpu")
    assert device.type == "cpu"
    assert dataloader_pin_memory(device, True) is False
    auto = resolve_device("auto")
    assert auto.type in {"cpu", "cuda"}


def test_non_blocking_tensor_transfer_on_cpu():
    batch = {"tensor": torch.zeros(2, 3), "nested": [torch.ones(1)]}
    moved = to_device_non_blocking(batch, torch.device("cpu"))
    assert moved["tensor"].device.type == "cpu"
    assert moved["nested"][0].device.type == "cpu"


def test_autocast_context_is_safe_on_cpu():
    with autocast_context(torch.device("cpu"), enabled=True):
        result = torch.ones(2) + 1
    assert result.tolist() == [2.0, 2.0]
