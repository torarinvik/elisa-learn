"""Block learning on the processor, phase by phase, through the interface that the GPU backends have."""

from __future__ import annotations

from array import array
from ctypes import c_uint, c_void_p, create_string_buffer
from functools import lru_cache
from threading import Lock
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from .._layers import _ACTIVATIONS
from .._library_binding import library
from .._live import as_view
from ._native import _view
from ._signatures import _VIEW, _declare_blocks
from ._trainer import _ETA_SCALE_FIELD, Trainer, _float_bits

if TYPE_CHECKING:
    from collections.abc import Sequence
    from ctypes import Array, c_char

    from .._layers import DenseGLE
    from .._network import MultilayerGLE
    from .._types import Floats, LayerParts

# The entry points that the processor has, by the names they have in a GPU backend.
_ENTRIES = {
    "elisa_gpu_destroy": "elisa_learn_processor_destroy",
    "elisa_gpu_read": "elisa_learn_processor_read",
    "elisa_gpu_write": "elisa_learn_processor_write",
    "elisa_gpu_read_blocks": "elisa_learn_processor_read_blocks",
    "elisa_gpu_write_blocks": "elisa_learn_processor_write_blocks",
    "elisa_gpu_run_blocks": "elisa_learn_processor_run_blocks",
    "elisa_gpu_newton": "elisa_learn_processor_newton",
    "elisa_gpu_read_curvature": "elisa_learn_processor_read_curvature",
    "elisa_gpu_write_curvature": "elisa_learn_processor_write_curvature",
    "elisa_gpu_invert_curvature": "elisa_learn_processor_invert_curvature",
}
# The offset the phases read as "this layer has no such part".
_ABSENT = 2**32 - 1
# How many buffers every layer has, ahead of the parts only some layers have.
_PLAIN_PARTS = 7
# Where `_device_state` puts what a new trajectory starts from zero: the soma and error
# potentials, rates, errors and feedback, the traces of learned time constants, and each error's last slope.
_DYNAMIC_PARTS = (2, 3, 4, 5, 6, 9, 12)
# Where `_device_state` puts a layer's backward weights, which the layout's time rate precedes.
_BACKWARD_PART = 11


@lru_cache(maxsize=1)
def _entries() -> SimpleNamespace:
    """Elisa Learn's own library under the names of a GPU backend's entry points."""
    native = library()
    create = native.elisa_learn_processor_create
    create.argtypes, create.restype = [*_VIEW, c_uint, *_VIEW], c_void_p

    def created(threads: int, state: int, count: int, message: Array[c_char], size: int) -> int | None:
        return create(state, count, threads, message, size)

    found = SimpleNamespace(**{there: getattr(native, here) for there, here in _ENTRIES.items()},
                            elisa_gpu_create_compiled=created)
    found.elisa_gpu_destroy.argtypes, found.elisa_gpu_destroy.restype = [c_void_p], None
    found.elisa_gpu_read.argtypes = [c_void_p, *_VIEW, *_VIEW]
    _declare_blocks(found)
    return found


def _device_state(layer: DenseGLE, state: tuple[Floats, ...]) -> LayerParts:
    """A layer's device state: its seven buffers, then each further part, or None where it has none.

    The further parts are the per-neuron time constants with what learning
    them keeps, the backward weights, what learning those keeps between and
    within steps, the aligned weights with what learning them keeps within
    a step, and the velocities and second moments of the forward weights and
    biases.
    """
    if len(layer.plasticity):
        raise ValueError("plasticity runs on the CPU; set_eta_scale() slows or freezes a layer of blocks")
    learns = layer.backward_weights is not None

    def zeros(count: int) -> array[float] | None:
        return array("f", [0]) * count if learns else None

    neurons, inputs = layer.batch * layer.outputs, layer.batch * layer.inputs
    return (*state, layer.tau_m, layer.tau_r, layer.time_state, layer.time_moments,
            layer.backward_weights, layer.error_slope,
            zeros(neurons), zeros(neurons), zeros(inputs), layer.aligned_weights, zeros(neurons), zeros(inputs),
            layer.velocity or None, layer.second_moment or None)


def _packed(layers: Sequence[DenseGLE], states: Sequence[LayerParts]) -> tuple[array[float], list[int], list[int]]:
    """The layers' state in one run of numbers, each layer's description, and what a trajectory keeps between steps."""
    initial, offsets, dynamic = array("f"), [], []
    for layer, state in zip(layers, states):
        offsets += (layer.inputs, layer.outputs)
        for slot, part in enumerate(state):
            if slot == _PLAIN_PARTS:
                offsets.append(_ACTIVATIONS.index(layer.activation))
            if slot == _BACKWARD_PART:
                # The rate the layer's time constants learn at, which each chunk sets.
                offsets.append(_float_bits(0.0))
            offsets.append(_ABSENT if part is None else len(initial))
            if part is not None:
                if slot in _DYNAMIC_PARTS:
                    dynamic += (len(initial), len(part))
                initial.extend(part)
        # The momentum, Nesterov's flag and Adam's settings, which each chunk sets, then the learning-rate scale.
        offsets += (_float_bits(0.0), 0, 0, 0, _float_bits(0.0), _float_bits(0.0), _float_bits(layer.eta_scale))
    return initial, offsets, dynamic


class ProcessorTraining(Trainer):
    """A copy of a CPU network's state that the processor trains in blocks, with what blocks keep between calls.

    The network's own layers stay what everything else reads: `load` copies them here before a call, and `store`
    copies them back after it. Matrix products use up to `threads` threads.
    """

    def __init__(self, model: MultilayerGLE, threads: int = 1) -> None:
        self._handle, self._lock, self._library = None, Lock(), _entries()
        layers = model._layers
        initial, offsets, dynamic = _packed(layers, self._parts(model))
        self._count, self._networks, self._layer_count = len(initial), 1, len(layers)
        self._layout, self._dynamic = (c_uint * len(offsets))(*offsets), (c_uint * len(dynamic))(*dynamic)
        self.has_backward_weights = any(layer.backward_weights is not None for layer in layers)
        self.parameter_count = sum((layer.inputs + 1) * layer.outputs for layer in layers)
        self._block_kept = self.parameter_count + 3 * sum(layer.outputs for layer in layers)
        error, (lent, _owner) = create_string_buffer(1024), _view(initial)
        self._handle = self._library.elisa_gpu_create_compiled(threads, lent.data, lent.len, error, len(error))
        if not self._handle:
            raise RuntimeError(f"cpu: {error.value.decode(errors='replace')}")
        self._shape = self._shape_of(model)

    def __del__(self) -> None:
        if self._handle:
            self._library.elisa_gpu_destroy(self._handle)

    def fits(self, model: MultilayerGLE) -> bool:
        """Whether the network still has the layers and the moments that this trainer was made for."""
        return self._shape == self._shape_of(model)

    def load(self, model: MultilayerGLE) -> None:
        """Take the network's present parameters, state and learning-rate scales."""
        state = array("f")
        for parts in self._parts(model):
            for part in parts:
                state.frombytes(b"" if part is None else as_view(part).tobytes())
        self.set_raw_state(state)
        for position, layer in enumerate(model._layers):
            width = len(self._layout) // self._layer_count
            self._layout[(position + 1) * width - _ETA_SCALE_FIELD] = _float_bits(layer.eta_scale)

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
        return [_device_state(layer, state) for layer, state in zip(model._layers, model._validated_state())]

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
