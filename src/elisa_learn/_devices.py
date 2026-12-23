"""Which devices can train networks on this machine, and how a device is named.

A device is "cpu" or a GPU backend: "metal", "cuda" or "rocm". A GPU
backend's name alone picks its default device. Followed by a colon and a
number, such as "cuda:1", it picks that one of the backend's devices, as the
backend numbers them: the CUDA driver's or HIP's device numbers, or the order
Metal lists a Mac's GPUs in.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._types import Device

# Every backend a network can name: the CPU, then the GPU backends.
_GPU_DEVICES = ("metal", "cuda", "rocm")
_DEVICES = ("cpu", *_GPU_DEVICES)


def _check_device(device: Device) -> None:
    """Refuse a device name no backend answers to."""
    kind, colon, number = device.partition(":") if isinstance(device, str) else (None, "", "")
    numbered = number.isascii() and number.isdecimal()
    if kind not in _DEVICES or (colon and (kind == "cpu" or not numbered)):
        raise ValueError(f"unknown device {device!r}; choose cpu, metal, cuda or rocm, or a GPU backend and the "
                         f"number of one of its devices, such as cuda:1")


def _device_kind(device: Device) -> str:
    """The backend a device name picks: "cpu", "metal", "cuda" or "rocm"."""
    return device.partition(":")[0]


def _device_number(device: Device) -> int | None:
    """The number of the device a name picks among its backend's, or None for the backend's default."""
    number = device.partition(":")[2]
    return int(number) if number else None


def device_count(kind: str) -> int:
    """How many devices backend `kind` sees on this machine: one for "cpu", and none for a GPU backend that is not
    built or cannot load. Devices numbered from zero up to this count, such as "cuda:1", can each train networks."""
    if kind not in _DEVICES:
        raise ValueError(f"unknown backend {kind!r}; choose cpu, metal, cuda or rocm")
    if kind == "cpu":
        return 1
    from ._gpu_training._native import device_count as gpu_count
    return gpu_count(kind)


@cache
def available_devices() -> tuple[Device, ...]:
    """The devices a network can train on here, "cpu" first, as a tuple.

    The CPU counts when its backend is built. A GPU counts when its backend
    is built, loads, and accepts a one-neuron network. The answer is kept
    after the first call.
    """
    from ._layers import DenseGLE, _cpu_backend
    from ._network import MultilayerGLE
    devices = []
    try:
        _cpu_backend()
        devices.append("cpu")
    except RuntimeError:
        pass
    for device in _GPU_DEVICES:
        try:
            MultilayerGLE([DenseGLE(1, 1, 1, [0.0])], device=device)
        except (RuntimeError, OSError):
            continue
        devices.append(device)
    return tuple(devices)
