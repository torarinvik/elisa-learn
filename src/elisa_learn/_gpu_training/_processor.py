"""Block learning on the processor, phase by phase, through the interface that the GPU backends have."""

from __future__ import annotations

from array import array
from ctypes import c_uint, c_void_p
from functools import lru_cache
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from .._layers import _ACTIVATIONS
from .._library_binding import library
from ._gpu import GPUTraining, device_state
from ._signatures import _VIEW, _declare_blocks
from .._live import as_view

if TYPE_CHECKING:
    from ctypes import Array, c_char

    from .._network import MultilayerGLE
    from .._types import LayerParts

# The entry points that the processor has, by the names they have in a GPU backend.
_ENTRIES = ("destroy", "read", "write", "read_blocks", "write_blocks", "run_blocks", "newton", "read_curvature",
            "write_curvature", "invert_curvature")


@lru_cache(maxsize=1)
def _entries() -> SimpleNamespace:
    """Elisa Learn's own library under the names of a GPU backend's entry points."""
    native = library()
    create = native.elisa_learn_processor_create
    create.argtypes, create.restype = [*_VIEW, c_uint, *_VIEW], c_void_p

    def created(threads: int, state: int, count: int, message: Array[c_char], size: int) -> int | None:
        return create(state, count, threads, message, size)

    found = SimpleNamespace(**{f"elisa_gpu_{name}": getattr(native, f"elisa_learn_processor_{name}") for name in _ENTRIES},
                            elisa_gpu_create_compiled=created)
    found.elisa_gpu_destroy.argtypes, found.elisa_gpu_destroy.restype = [c_void_p], None
    found.elisa_gpu_read.argtypes = [c_void_p, *_VIEW, *_VIEW]
    _declare_blocks(found)
    return found


class ProcessorTraining(GPUTraining):
    """A copy of a CPU network's state that the processor trains in blocks, with what blocks keep between calls.

    The network's own layers stay what everything else reads: `load` copies them here before a call, and `store`
    copies them back after it. Matrix products use up to `threads` threads.
    """

    # The processor keeps the factors in double precision, which covers every damping.
    least_damping_floor = 0.0
    is_a_backend = False

    def __init__(self, model: MultilayerGLE, threads: int = 1) -> None:
        self._threads = threads
        super().__init__("cpu", model._layers, self._parts(model), self._activations(model))
        self._shape = self._shape_of(model)

    def _opened(self, device: str) -> tuple[SimpleNamespace, None, int]:
        return _entries(), None, self._threads

    def fits(self, model: MultilayerGLE) -> bool:
        """Whether the network still has the layers and the moments that this trainer was made for."""
        return self._shape == self._shape_of(model)

    def load(self, model: MultilayerGLE) -> None:
        """Take the network's present parameters, state and learning-rate scales."""
        state = array("f")
        for parts in self._parts(model):
            for part in parts:
                state.extend(() if part is None else part)
        self.set_raw_state(state)
        for position, layer in enumerate(model._layers):
            self.set_eta_scale(position, layer.eta_scale)

    def store(self, model: MultilayerGLE) -> None:
        """Put the trained parameters and state into the network's layers."""
        state, first = memoryview(self.raw_state()), 0
        for parts in self._parts(model):
            for part in parts:
                if part is not None:
                    as_view(part)[:] = state[first:first + len(part)]
                    first += len(part)

    @staticmethod
    def _parts(model: MultilayerGLE) -> list[LayerParts]:
        return [device_state(layer, state) for layer, state in zip(model._layers, model._validated_state())]

    @staticmethod
    def _activations(model: MultilayerGLE) -> list[int]:
        return [_ACTIVATIONS.index(layer.activation) for layer in model._layers]

    @classmethod
    def _shape_of(cls, model: MultilayerGLE) -> tuple[Any, ...]:
        return (cls._activations(model),
                [[None if part is None else len(part) for part in parts] for parts in cls._parts(model)])

    def _check_state(self) -> None:
        if self._failed:
            raise RuntimeError("training on the processor failed previously; restore a checkpoint to continue")
