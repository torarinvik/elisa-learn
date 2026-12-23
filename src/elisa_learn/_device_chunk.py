"""A chunk of a population's inputs or targets that stays on its device between calls."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._gpu_training._gpu import DeviceFrames
    from ._types import Device, Floats


def _owned(values: Floats) -> array[float]:
    """An FP32 array of `values` that nothing else can change."""
    owned = array("f")
    owned.frombytes(memoryview(values).cast("B"))
    return owned


class DeviceChunk:
    """One chunk of a population's inputs or targets, packed once and kept on its device.

    `GLEPopulation.to_device()` makes them and `train()` takes them in place
    of buffers, so a chunk trained on again and again is packed, and on a GPU
    copied to the device, only once. `shape` is (networks, steps, batch,
    width) and `device` the device that holds the values.
    """
    shape: tuple[int, int, int, int]

    def __init__(self, values: Floats | DeviceFrames, device: Device, shape: tuple[int, int, int, int]) -> None:
        self._values, self.device, self.shape = values, device, shape

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return f"DeviceChunk(shape={self.shape}, device={self.device!r})"
