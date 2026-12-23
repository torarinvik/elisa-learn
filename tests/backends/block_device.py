"""The GPU the block-learning tests train on: the device under test where it is CUDA or ROCm, else Metal."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any
import sys
from unittest import mock
import weakref

import elisa_learn

if TYPE_CHECKING:
    from collections.abc import Callable

    from elisa_learn import MultilayerGLE
    from elisa_learn._planning._contingent import _Outcome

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


def old_state_held(model: MultilayerGLE, owner: object, name: str,
                   train: Callable[..., Any]) -> list[bool]:
    """For each call of `owner.name` while `train()` runs, whether the GPU state `model` had before still lives.
    Starting Adam's moments builds a network's GPU state anew, and the old state's device memory must be gone before
    the new state takes its own, or the widest networks need room for both."""
    before, held = weakref.ref(model._gpu), []
    call = getattr(owner, name)

    def checked(*arguments: Any, **keywords: Any) -> float | tuple[list[float], _Outcome]:
        held.append(before() is not None)
        return call(*arguments, **keywords)
    with mock.patch.object(owner, name, checked):
        train()
    return held
