"""Which devices can train networks on this machine, and how a device is named.

A device is "cpu" or a GPU backend: "metal", "cuda" or "rocm". A GPU
backend's name alone picks its default device. Followed by a colon and a
number, such as "cuda:1", it picks that one of the backend's devices, as the
backend numbers them: the CUDA driver's or HIP's device numbers, or the order
Metal lists a Mac's GPUs in.
"""

from __future__ import annotations

import os
from ctypes import POINTER, c_char_p, c_int32, c_size_t, c_uint64
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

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
    count, folder = (c_uint64 * 1)(), os.fsencode(Path(__file__).parent)
    return 0 if _counting()(kind.encode(), folder, count, 1, None, 0) else count[0]


@cache
def _counting() -> Callable[..., int]:
    """The library's function that counts a backend's devices."""
    from . import _library_binding
    signature = (c_char_p, c_char_p, POINTER(c_uint64), c_size_t, c_char_p, c_size_t)
    return _library_binding.functions("device_", {"count": signature}, c_int32)["count"]


@cache
def available_devices() -> tuple[Device, ...]:
    """The devices a network can train on here, "cpu" first, as a tuple.

    The CPU counts when its backend is built. A GPU counts when its backend
    is built, loads, and makes a trainer. The answer is kept
    after the first call.
    """
    from ._layers import _cpu_backend
    devices: list[Device] = []
    try:
        _cpu_backend()
        devices.append("cpu")
    except RuntimeError:
        pass
    devices.extend(filter(_works, _GPU_DEVICES))
    return tuple(devices)


def _works(device: Device) -> bool:
    """Whether networks can go to a GPU."""
    from ._library_calls import _NOTHING, quick, whole
    from .networks._block_learner import _device
    try:
        return not quick("device_works")(whole(_device(device)), *_NOTHING)
    except ValueError:  # the library cannot open the backend
        return False
