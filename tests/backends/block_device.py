"""The GPU the block-learning tests train on: the device under test where it is CUDA or ROCm, else Metal."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING
import sys

import elisa_learn

if TYPE_CHECKING:
    from collections.abc import Callable

    from elisa_learn import GLEPopulation, MultilayerGLE

_PACKAGE = Path(elisa_learn.__file__).parent
_TESTED = os.environ.get("ELISA_TEST_DEVICE", "cpu")
BLOCK_DEVICE = _TESTED if _TESTED in ("cuda", "rocm") else "metal"
# What each backend needs built to learn in blocks: its host, and the block kernels its device compiles.
_BUILT = {"metal": ("_metal.dylib", "_metal_sources/block_kernels.metal"),
          "cuda": ("_cuda.so", "_cuda_block_kernels.ptx"), "rocm": ("_rocm.so", "_rocm_block_kernels.hsaco")}
_PLATFORM = {"metal": "darwin", "cuda": "linux", "rocm": "linux"}
BLOCKS_BUILT = (sys.platform.startswith(_PLATFORM[BLOCK_DEVICE])
                and all((_PACKAGE / name).exists() for name in _BUILT[BLOCK_DEVICE]))
# The backend's host library, whether or not it is built.
HOST = _PACKAGE / _BUILT[BLOCK_DEVICE][0]
NOT_BUILT = f"needs the {BLOCK_DEVICE} host and its block kernels; build them with `make {BLOCK_DEVICE}`"


def held_afterwards(model: MultilayerGLE, train: Callable[[MultilayerGLE], object]) -> tuple[int, int]:
    """The bytes a network holds on the device after `train`, whose rule keeps moments that the network had none of, and those
    of its like that never learned otherwise. The state from before those moments goes when they come."""
    fresh = type(model).from_state_dict(model.state_dict(), device=model.device)
    for one in (model, fresh):
        train(one)
    assert model._gpu is not None and fresh._gpu is not None
    return model._gpu.metrics()["allocated_bytes"], fresh._gpu.metrics()["allocated_bytes"]


# The damping floors under which the device takes a curvature's products and just does not, and who then keeps the factors.
DEVICE_FLOOR, PROCESSOR_FLOOR = 1e-3, 1e-3 * (1 - 1e-6)
ON_DEVICE, ON_PROCESSOR = 1, 2


def curvature_place(model: MultilayerGLE | GLEPopulation) -> int:
    """Who keeps the factors: `ON_DEVICE`, `ON_PROCESSOR`, or zero for nobody yet."""
    assert model._gpu is not None
    return model._gpu._report().curvature
