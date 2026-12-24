"""The GPU the block-learning tests train on: the device under test where it is CUDA or ROCm, else Metal."""

from __future__ import annotations

import os
from pathlib import Path
from array import array
from typing import TYPE_CHECKING
import sys

import elisa_learn

if TYPE_CHECKING:
    from collections.abc import Callable

    from elisa_learn import GLEPopulation, MultilayerGLE
    from elisa_learn._gpu_training._gpu import GPUTraining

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
    return model._gpu.held_bytes, fresh._gpu.held_bytes


# The damping floors under which the device takes a curvature's products and just does not, and who then keeps the factors.
DEVICE_FLOOR, PROCESSOR_FLOOR = 1e-3, 1e-3 * (1 - 1e-6)
ON_DEVICE, ON_PROCESSOR = 1, 2
# The most diagonal blocks of a factor, NewtonBlocks::MOST, and what a layer's solver reports take, NewtonStatuses::A_LAYER.
_REPORTS_A_LAYER = 4 * 16


def curvature_place(model: MultilayerGLE | GLEPopulation) -> int:
    """Who keeps the factors: `ON_DEVICE`, `ON_PROCESSOR`, or zero for nobody yet."""
    assert model._gpu is not None
    return model._gpu._report().curvature


def damp(gpu: GPUTraining, network: int, damping: float) -> None:
    """Give a network a damping that no rule would, and have its factors inverted anew."""
    counts, dampings = gpu.progress()
    counts[5], dampings[network] = 0, damping
    gpu.go_on(counts, dampings)


def factor_count(gpu: GPUTraining) -> int:
    """How many values the factors of one network take."""
    widths = gpu.shape[1]
    return sum(outputs ** 2 + (inputs + 1) ** 2 for inputs, outputs in zip(widths, widths[1:]))


def covers(gpu: GPUTraining) -> list[float]:
    """The share of itself by which every diagonal value of a damped factor of n rows was raised, times n, when the device
    last inverted each network's factors: zero where the solver took them as they were, and the last share tried where the
    processor inverted them. It lies just before the solver's reports."""
    widths, found = gpu.shape[1], []
    layers = list(zip(widths, widths[1:]))
    stride = 2 * factor_count(gpu) + 1 + sum(2 * (inputs + 1) * outputs + 2 + _REPORTS_A_LAYER for inputs, outputs in layers)
    for network in range(gpu.networks):
        cover = array("f", [0.0])
        gpu.read_curvature(cover, (network + 1) * stride - _REPORTS_A_LAYER * len(layers) - 1)
        found.append(cover[0])
    return found
