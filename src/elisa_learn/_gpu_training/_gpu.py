"""Native GPU command submission and packed model state."""

from __future__ import annotations

from array import array
from ctypes import (Structure, addressof, byref, c_double, c_float, c_int, c_uint, c_uint64, c_ulonglong, c_void_p,
                    create_string_buffer)
from math import inf
import os
from struct import Struct
import sys
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING

from .._descent import _QUIET_ADAM
from .._devices import _device_kind, _device_number
from ._curvature import DEVICE_DAMPING_FLOOR
from ._native import _backend, _block_kernels, _kernel_source, _pointer, _view

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from ctypes import CDLL
    from pathlib import Path

    from .._layers import DenseGLE
    from .._types import AdamRule, AlignmentRule, DescentRule, Device, Floats, LayerParts, Losses

_UINT_MAX = 2**32 - 1
# The offset the kernels read as "this layer has no such part".
_ABSENT = _UINT_MAX
# How many buffers every layer has, ahead of the parts only some layers have.
_PLAIN_PARTS = 7
# Where `device_state` puts what a new trajectory starts from zero: the soma and error
# potentials, rates, errors and feedback, the traces of learned time constants, and each error's last slope.
_DYNAMIC_PARTS = (2, 3, 4, 5, 6, 9, 12)
# Where `device_state` puts the parts a checkpoint keeps, in the order checkpoints list them:
# the seven buffers, the time constants, the backward weights, the last slopes, the aligned weights,
# the velocities, the second moments, and what learning the time constants keeps.
_CHECKPOINT_PARTS = (*range(9), 11, 12, 16, 19, 20, 9, 10)
# Where `device_state` puts a layer's backward weights, which the layout's time rate precedes.
_BACKWARD_PART = 11
# Where `device_state` puts each moment.
_MOMENT_PARTS = {"velocity": 19, "second_moment": 20}
# Where a layer's layout keeps the rate its time constants learn at, counted from its first field.
_TIME_RATE_FIELD = 14
# Where a layer's layout keeps, counted back from its end, the momentum, whether it looks ahead by
# Nesterov's rule, Adam's settings and the learning-rate scale, which follow the offsets of its parts.
# Momentum, Nesterov's flag and the four Adam settings, counted back from the end of a layer's fields.
_DESCENT_FIELDS, _ETA_SCALE_FIELD = (7, 6, 5, 4, 3, 2), 1


# Steps per block when a chunk that leaves the weights still runs forward in blocks.
_FORWARD_BLOCK = 64
# The phase of block learning that runs the forward pass and tapes it.
_TAPE_PHASE = 1


class BlockPlan(Structure):
    """What a call asks of a chunk's blocks, as the backend's `BlockHost::Plan` lays it out."""
    _fields_ = [("length", c_uint), ("phases", c_uint), ("boundary", c_uint), ("probing", c_uint),
                ("seed", c_uint), ("continues", c_uint), ("feeds_back", c_uint), ("supervised", c_uint),
                ("record_layer", c_uint), ("passes", c_uint), ("forgetting", c_float), ("strength", c_float), ("cut", c_float),
                ("band", c_float), ("products", c_uint), ("input_halves", c_uint), ("first_sample", c_uint),
                ("whole_batch", c_uint), ("rates", c_uint)]


def device_state(layer: DenseGLE, state: tuple[Floats, ...]) -> LayerParts:
    """A layer's device state: its seven buffers, then each further part, or None where it has none.

    The further parts are the per-neuron time constants with what learning
    them keeps, the backward weights, what learning those keeps between and
    within steps, the aligned weights with what learning them keeps within
    a step, and the velocities and second moments of the forward weights and
    biases.
    """
    if len(layer.plasticity):
        raise ValueError("plasticity runs on the CPU; set_eta_scale() slows or freezes a layer on a GPU")
    learns = layer.backward_weights is not None

    def zeros(count: int) -> array[float] | None:
        return array("f", [0]) * count if learns else None

    neurons, inputs = layer.batch * layer.outputs, layer.batch * layer.inputs
    return (*state, layer.tau_m, layer.tau_r, layer.time_state, layer.time_moments,
            layer.backward_weights, layer.error_slope,
            zeros(neurons), zeros(neurons), zeros(inputs), layer.aligned_weights, zeros(neurons), zeros(inputs),
            layer.velocity or None, layer.second_moment or None)


def _float_bits(value: float, _pack: Callable[[float], bytes] = Struct("f").pack,
                _unpack: Callable[[bytes], tuple[int]] = Struct("I").unpack) -> int:
    """The 32 bits of an FP32 number, as a layout field holds them."""
    return _unpack(_pack(value))[0]


class _KeptMemory(Structure):
    """Device memory the backend filled, with the device and context it lies in, as the CUDA and ROCm hosts'
    `Session::KeptMemory` and the Metal host's `Kept::KeptMemory` lay them out."""
    _fields_ = [("device", c_int), ("context", c_void_p), ("address", c_void_p)]


class DeviceFrames:
    """FP32 values copied into device memory of their own, which chunks read in place of host frames.

    The memory lives as long as this object. It holds a claim of its own on
    the device's context and depends on no trainer, so it may outlive the
    trainer that made it, and Python may finalize the two in either order.
    """

    def __init__(self, library: CDLL, values: Floats, number: int | None = None) -> None:
        self._library, self._count, self._kept = library, len(values), _KeptMemory()
        error, (lent, _owner) = create_string_buffer(1024), _view(values)
        numbered = () if number is None else (number,)
        keep = library.elisa_gpu_keep if number is None else library.elisa_gpu_keep_on
        if not keep(*numbered, lent.data, lent.len, byref(self._kept), error, len(error)):
            raise RuntimeError(error.value.decode(errors="replace"))

    @property
    def address(self) -> int:
        """The device address of the values."""
        return self._kept.address

    def __len__(self) -> int:
        return self._count

    def __del__(self) -> None:
        # Releases nothing but its own memory, which a failed copy left empty.
        if getattr(self, "_kept", None) is not None and self._kept.context:
            self._library.elisa_gpu_release_kept(byref(self._kept))


class GPUTraining:
    """Model state on a GPU.

    `states` holds what `device_state` gives for every layer of every
    network, network by network. `activations` numbers each layer's
    activation, which the networks share.
    """
    seconds: float

    # The backends that run a chunk that leaves the weights still forward in blocks. CUDA and ROCm keep their one
    # launch or matrix multiplies, which their kernels were shaped for.
    _FORWARDS_IN_BLOCKS = ("metal",)
    # The backends whose spans may keep their tape of rates in half precision.
    _HALF_RATES = ("cuda", "rocm")
    # The least damping floor under which the device takes a Gauss-Newton step's products.
    least_damping_floor = DEVICE_DAMPING_FLOOR
    # Whether a library of its own, which the C library finds by its handle, takes the calls.
    is_a_backend = True
    # How long each step of the latest curvature blocks took. None has been timed at first, so the first may be long.
    step_seconds = inf
    _handle: int | None
    phase_seconds: tuple[float, ...] | None

    def __init__(self, device: Device, layers: Sequence[DenseGLE], states: Sequence[LayerParts],
                 activations: Sequence[int], networks: int = 1) -> None:
        self._handle = None
        self._failed = False
        # The passes the last call of run_blocks settled on, as the backend numbers them, or None before one.
        self.settled_passes: int | None = None
        self._lock = Lock()
        kind, self._number = _device_kind(device), _device_number(device)
        if kind == "metal" and sys.platform != "darwin":
            raise RuntimeError("Metal requires macOS and a Metal-capable GPU")
        if kind == "cuda" and not sys.platform.startswith("linux"):
            raise RuntimeError("CUDA requires Linux with a compatible NVIDIA GPU and CUDA toolkit")
        if kind == "rocm" and not sys.platform.startswith("linux"):
            raise RuntimeError("ROCm requires Linux with a supported AMD GPU and ROCm's HIP, hipBLAS and rocSOLVER")
        self._library, library, compiled = self._opened(device)
        native = self._library
        self._forwards_in_blocks = kind in self._FORWARDS_IN_BLOCKS
        # Whether blocks that run as spans may keep their rates as halves.
        self.keeps_half_rates: bool = kind in self._HALF_RATES
        # CUDA and ROCm load the block kernels into a trainer the first time it learns in blocks; Metal compiles them
        # once for every trainer.
        loads_blocks = hasattr(native, "elisa_gpu_load_blocks")
        self._block_kernels = _block_kernels(kind, library) if loads_blocks else None
        self._holds_blocks = not loads_blocks

        initial = array("f")
        offsets: list[int] = []
        dynamic: list[int] = []
        self._counts = tuple(tuple(None if part is None else len(part) for part in state)
                             for state in states)
        self._networks = networks
        # Kernels find later networks from the first one's offsets.
        for position, state in enumerate(states):
            described = position < len(layers)
            if described:
                offsets.extend((layers[position].inputs, layers[position].outputs))
            for slot, part in enumerate(state):
                if described and slot == _PLAIN_PARTS:
                    offsets.append(activations[position])
                if described and slot == _BACKWARD_PART:
                    # The rate the layer's time constants learn at, which each chunk sets.
                    offsets.append(_float_bits(0.0))
                if described:
                    offsets.append(_ABSENT if part is None else len(initial))
                if part is not None:
                    if slot in _DYNAMIC_PARTS:
                        dynamic.extend((len(initial), len(part)))
                    initial.extend(part)
            if described:
                # The momentum, Nesterov's flag and Adam's settings, which each chunk sets, then the
                # learning-rate scale.
                offsets.extend((_float_bits(0.0), 0, 0, 0, _float_bits(0.0), _float_bits(0.0),
                                _float_bits(layers[position].eta_scale)))
        self._count = len(initial)
        if self._count > _UINT_MAX:
            raise ValueError("model state exceeds the GPU backend's 32-bit indexing limit")
        self._layout = (c_uint * len(offsets))(*offsets)
        self._dynamic = (c_uint * len(dynamic))(*dynamic)
        self._layer_count = len(layers)
        self._signal_stride = layers[-1].batch * layers[-1].outputs
        # What each network keeps in the block buffer from call to call: its gradient, then three sums per neuron.
        self._block_kept = self.parameter_count + 3 * sum(layer.outputs for layer in layers)
        error, (lent, _owner) = create_string_buffer(1024), _view(initial)
        if compiled is not None:
            self._handle = native.elisa_gpu_create_compiled(compiled, lent.data, lent.len, error, len(error))
        elif self._number is None:
            self._handle = native.elisa_gpu_create(_kernel_source(kind, library), lent.data, lent.len, error,
                                                   len(error))
        else:
            self._handle = native.elisa_gpu_create_on(self._number, _kernel_source(kind, library), lent.data, lent.len,
                                                      error, len(error))
        if not self._handle:
            raise RuntimeError(f"{device}: {error.value.decode(errors='replace')}")
        self.seconds = 0.
        self.phase_seconds = None

    def _opened(self, device: Device) -> tuple[CDLL, Path, int | None]:
        """The library that trains on `device`, the path of its kernels, and the kernels compiled for every trainer."""
        return _backend(device)

    @property
    def held_bytes(self) -> int:
        """The bytes of every device buffer the trainer holds now, whichever calls made them."""
        return self._library.elisa_gpu_held_bytes(self._handle)

    def keeps_frames(self) -> bool:
        """Whether `keep_frames` can hold values on this backend's device."""
        return hasattr(self._library, "elisa_gpu_keep")

    @property
    def trains_sequences(self) -> bool:
        """Whether the backend runs every sequence of a call in one call of its own, which gathers sequences from
        examples kept on the device there."""
        return hasattr(self._library, "elisa_gpu_train_sequences")

    def keep_frames(self, values: Floats) -> DeviceFrames:
        """`values` in device memory that `run` reads as its frames or signals, uploaded once."""
        return DeviceFrames(self._library, values, self._number)

    def keeps(self, moment: str) -> bool:
        """Whether the layers keep `moment`, one of the moments `_MOMENT_PARTS` names."""
        return any(counts[_MOMENT_PARTS[moment]] is not None for counts in self._counts)

    def _set_descent(self, momentum: float, nesterov: bool, adam: AdamRule) -> None:
        """Give every layer `momentum`, Nesterov's flag and the Adam settings `adam` for the chunks that follow."""
        layout, count = self._layout, self._layer_count
        width = len(layout) // count
        fields = (_float_bits(momentum), nesterov, adam["stepping"], adam["first_step"],
                  _float_bits(adam["second_decay"]), _float_bits(adam["epsilon"]))
        for back, value in zip(_DESCENT_FIELDS, fields):
            layout[width - back::width] = (value,) * count

    def _set_time_rate(self, rate: float) -> None:
        """Give every layer that learns its time constants `rate` for the chunks that follow."""
        width = len(self._layout) // self._layer_count
        self._layout[_TIME_RATE_FIELD::width] = (_float_bits(rate),) * self._layer_count

    def set_eta_scale(self, position: int, scale: float) -> None:
        """Give layer `position` a new learning-rate scale for the chunks that follow."""
        width = len(self._layout) // self._layer_count
        self._layout[(position + 1) * width - _ETA_SCALE_FIELD] = _float_bits(scale)

    def __del__(self) -> None:
        if self._handle:
            self._library.elisa_gpu_destroy(self._handle)

    def run(self, frames: Floats | DeviceFrames, signals: Floats | DeviceFrames, trajectory: array[float],
            record_layer: int, batch: int, steps: int, supervised: bool, parameters: Sequence[float],
            alignment: AlignmentRule, descent: DescentRule = (0.0, False, _QUIET_ADAM),
            time_rate: float = 0.0) -> Losses | None:
        """Run one chunk per network. Returns one loss per network, or one float for a single network.

        `parameters` holds dt, tau_m, tau_r, eta, eta_backward and the factor
        weight decay leaves on the weights each step,
        `alignment` the Phaseless Alignment Learning settings, and
        `descent` the momentum that carries the velocities of layers that
        keep them, whether steps look ahead by Nesterov's rule, and the
        chunk's Adam settings. `time_rate` moves the time constants of the
        layers that learn them. Frames and signals are both host buffers, or
        both `DeviceFrames`. Blocks read host frames alone, so a chunk kept
        on the device runs step by step even where it leaves the weights
        still.
        """
        still = time_rate == 0.0 and self._leaves_weights_still(parameters, alignment, descent)
        if not isinstance(frames, DeviceFrames) and still:
            return self._run_forward(frames, signals, trajectory,  # type: ignore[arg-type]  # the host's, as the frames are
                                     record_layer, batch, steps, supervised, parameters)
        losses = (c_float * self._networks)()
        seconds = c_double()
        memory = c_ulonglong()
        phases = (c_double * 3)() if os.environ.get("ELISA_GPU_PROFILE") == "1" else None
        error = create_string_buffer(1024)
        workspace = len(frames) + len(signals) + len(trajectory)
        if supervised:
            workspace += self._networks * (self._signal_stride + steps + 1)
        if workspace > _UINT_MAX:
            raise ValueError("chunk exceeds the GPU backend's 32-bit indexing limit")
        with self._lock:
            self._check_state()
            self._set_descent(*descent)
            self._set_time_rate(time_rate)
            kept = isinstance(frames, DeviceFrames)
            if kept != isinstance(signals, DeviceFrames):
                raise TypeError("frames and signals must both be kept on the device, or neither")
            sources = (frames.address if isinstance(frames, DeviceFrames) else _pointer(frames),
                       signals.address if isinstance(signals, DeviceFrames) else _pointer(signals))
            shared = (*sources, batch, steps, record_layer, supervised,
                      *parameters, *(alignment[name] for name in ("deviation", "rate", "decay", "seed", "first_step")),
                      losses, _pointer(trajectory), byref(seconds), byref(memory), phases, error, len(error))
            if kept:
                status = self._library.elisa_gpu_run_networks_kept(
                    self._handle, self._layout, self._layer_count, self._networks, *shared)
            elif self._networks > 1:
                status = self._library.elisa_gpu_run_networks(
                    self._handle, self._layout, self._layer_count, self._networks, *shared)
            else:
                status = self._library.elisa_gpu_run(
                    self._handle, self._layout, self._layer_count, *shared)
            if not status:
                self._failed = True
                raise RuntimeError(error.value.decode(errors="replace"))
            self.seconds = seconds.value
            self.phase_seconds = tuple(phases) if phases is not None else None
        if not supervised:
            return None
        return tuple(losses) if self._networks > 1 else losses[0]

    def _leaves_weights_still(self, parameters: Sequence[float], alignment: AlignmentRule,
                              descent: DescentRule) -> bool:
        """Whether a chunk changes nothing but the activity, so that the networks may run it forward in blocks."""
        momentum, _, adam = descent
        quiet = parameters[3] == 0.0 and parameters[4] == 0.0 and momentum == 0.0 and not adam["stepping"]
        still = quiet and alignment["deviation"] == 0.0 and alignment["rate"] == 0.0
        return still and self._forwards_in_blocks and self.learns_blocks

    def _run_forward(self, frames: Floats, signals: Floats, trajectory: array[float], record_layer: int,
                     batch: int, steps: int, supervised: bool, parameters: Sequence[float]) -> Losses | None:
        """Run a chunk that leaves the weights still with one dispatch per block of steps rather than per step.

        Every layer's error neurons hear from the layer above, as in a step
        by step run, so each network's state ends the same.
        """
        started = perf_counter()
        plan = BlockPlan(length=min(steps, _FORWARD_BLOCK), phases=_TAPE_PHASE, feeds_back=1,
                         supervised=int(supervised), record_layer=record_layer, cut=1.0)
        loss = self.run_blocks(frames, signals, batch, steps, (*parameters[:4], parameters[5]), plan,
                               trajectory=trajectory if len(trajectory) else None)
        self.seconds, self.phase_seconds = perf_counter() - started, None
        return loss if supervised else None

    @property
    def learns_blocks(self) -> bool:
        """Whether the backend has the kernels of block learning."""
        built = self._holds_blocks or self._block_kernels is not None
        return built and hasattr(self._library, "elisa_gpu_run_blocks")

    @property
    def supports_masked_targets(self) -> bool:
        return hasattr(self._library, "elisa_gpu_supports_masked_targets")

    def _hold_blocks(self) -> None:
        """Load the block kernels into the trainer, where its backend loads them apart and it does not hold them yet."""
        if not self._holds_blocks:
            error = create_string_buffer(1024)
            if not self._library.elisa_gpu_load_blocks(self._handle, self._block_kernels, error, len(error)):
                raise RuntimeError(error.value.decode(errors="replace"))
            self._holds_blocks = True

    @property
    def has_backward_weights(self) -> bool:
        """Whether a layer carries errors to its inputs through weights of its own."""
        return any(counts[_BACKWARD_PART] is not None for counts in self._counts)

    @property
    def parameter_count(self) -> int:
        """How many forward weights and biases each network has."""
        return sum((counts[0] or 0) + (counts[1] or 0) for counts in self._counts) // self._networks

    @property
    def networks(self) -> int:
        """How many networks the state holds, network by network and each the same size."""
        return self._networks

    def run_blocks(self, frames: Floats, signals: Floats, batch: int, steps: int, parameters: Sequence[float],
                   plan: BlockPlan, descent: DescentRule = (0.0, False, _QUIET_ADAM),
                   trajectory: array[float] | None = None) -> Losses:
        """Run the phases `plan` asks of every block of one chunk per network.

        Returns each network's mean squared failure over its chunk, or one
        float for a single network. `parameters` holds dt, tau_m, tau_r, eta
        and the factor weight decay leaves on the weights at each block's
        step, and `descent` is as `run` takes it. `trajectory`, where given,
        receives the recorded layer's rates. `settled_passes` then holds the
        passes the backend settled on, even where the call failed.
        """
        losses, taken =(c_float * self._networks)(), c_uint()
        error = create_string_buffer(1024)
        with self._lock:
            self._check_state()
            self._hold_blocks()
            self._set_descent(*descent)
            self._set_time_rate(0.0)
            succeeded = self._library.elisa_gpu_run_blocks(
                self._handle, self._layout, self._layer_count, self._networks, _pointer(frames), _pointer(signals),
                batch, steps, *parameters, byref(plan), losses, None if trajectory is None else _pointer(trajectory),
                byref(taken), error, len(error))
            self.settled_passes = taken.value
            if not succeeded:
                self._failed = True
                raise RuntimeError(error.value.decode(errors="replace"))
        return tuple(losses) if self._networks > 1 else losses[0]

    def gradient(self, network: int = 0) -> array[float]:
        """A network's gradient from the last block: layer by layer, the weights' and then the biases'."""
        values = array("f", [0.]) * self.parameter_count
        self._copy(self._library.elisa_gpu_read_blocks, values, network * self._block_kept)
        return values

    def set_gradient(self, values: Floats, network: int = 0) -> None:
        """Replace each of a network's gradients, for a block's step to move its parameters along."""
        self._copy(self._library.elisa_gpu_write_blocks, values, network * self._block_kept)

    @property
    def neuron_count(self) -> int:
        """How many neurons each network has, over all its layers."""
        return (self._block_kept - self.parameter_count) // 3

    def calibration(self, network: int = 0) -> array[float]:
        """What a network keeps for the calibrated boundary: each neuron's running sum of products, then of squares,
        then its gain, the neurons layer by layer."""
        values = array("f", [0.]) * (3 * self.neuron_count)
        self._copy(self._library.elisa_gpu_read_blocks, values, network * self._block_kept + self.parameter_count)
        return values

    def set_calibration(self, values: Floats, network: int = 0) -> None:
        """Replace what a network keeps for the calibrated boundary, laid out as `calibration` gives it."""
        self._copy(self._library.elisa_gpu_write_blocks, values, network * self._block_kept + self.parameter_count)

    @property
    def block_stride(self) -> int:
        """How many values each network keeps in the block buffer from call to call: its gradient, then what
        `calibration` gives."""
        return self._block_kept

    def block_memory(self) -> tuple[int, ...]:
        """Where the block buffer lies: its address, how many FP32 values it holds, and the stream, or on Metal the
        command queue, that orders the work on it. Each network's values lie `block_stride` after the network's
        before it. The address holds until the next call that runs blocks."""
        place, error = (c_uint64 * 3)(), create_string_buffer(1024)
        with self._lock:
            self._check_state()
            if not hasattr(self._library, "elisa_gpu_block_memory"):
                raise RuntimeError("this backend was built before it reported its block buffer; rebuild it")
            if not self._library.elisa_gpu_block_memory(self._handle, place, len(place), error, len(error)):
                raise RuntimeError(error.value.decode(errors="replace"))
        return tuple(place)

    @property
    def keeps_curvature(self) -> bool:
        """Whether the backend keeps the Gauss-Newton step's matrices on the device and takes its products there.
        Metal says whether its device runs the step's kernels; CUDA and ROCm run them wherever they export them."""
        native = self._library
        if not hasattr(native, "elisa_gpu_newton"):
            return False
        return not hasattr(native, "elisa_gpu_keeps_curvature") or bool(native.elisa_gpu_keeps_curvature(self._handle))

    def newton(self, move: int, amount: float = 0.0, block: int = 0) -> None:
        """One move of the Gauss-Newton step on every network's gradient from the last block, as the backend
        numbers the moves; `amount` is the factors' decay for a fold and the step's bound, zero for none, for a
        step, and `block` the rows of each diagonal block of the factors a fold keeps and of the inverses a step
        reads, as `invert_curvature` is told, zero for whole ones."""
        error = create_string_buffer(1024)
        with self._lock:
            self._check_state()
            if not self._library.elisa_gpu_newton(self._handle, move, self._layer_count, self._networks, amount, block,
                                                  error, len(error)):
                self._failed = True
                raise RuntimeError(error.value.decode(errors="replace"))

    def invert_curvature(self, network: int, damping: float, correction: float, block: int = 0) -> bool:
        """Invert a network's damped factors on the device, where its Gauss-Newton step reads them: `damping` is
        relative to the mean curvature, and `correction` the share of their final weight that the factors' running
        means have reached, and `block` the rows of each diagonal block of a factor kept block-diagonal, zero for
        whole factors. Where the device's solver finds a damped factor not positive definite, the device
        inverts the factors anew with every diagonal value raised by a share of itself that covers single
        precision's rounding over the factor's rows, and again with eight times the share while the solver still
        refuses them, a few times at most. A network's next inversion starts at the share its last one needed, and one
        share lower where its first attempt sufficed. Returns whether the last inversion found them positive definite; where it
        did not, the inverses it left are unfit for a step. The backend numbers what an inversion
        came to as its `NewtonLayout::Inversion` does: zero for a failure, one for inverses fit for a step."""
        error = create_string_buffer(1024)
        with self._lock:
            self._check_state()
            outcome = self._library.elisa_gpu_invert_curvature(self._handle, self._layer_count, self._networks, network,
                                                               damping, correction, block, error, len(error))
            if not outcome:
                self._failed = True
                raise RuntimeError(error.value.decode(errors="replace"))
        return outcome == 1

    def read_curvature(self, values: Floats, first: int) -> None:
        """Fill `values` from the device's Gauss-Newton matrices, from value `first` on."""
        self._copy(self._library.elisa_gpu_read_curvature, values, first)

    def write_curvature(self, values: Floats, first: int) -> None:
        """Replace the device's Gauss-Newton matrices from value `first` on by `values`."""
        self._copy(self._library.elisa_gpu_write_curvature, values, first)

    def raw_state(self) -> array[float]:
        """The packed model state of the device."""
        values = array("f", [0.]) * self._count
        self._copy(self._library.elisa_gpu_read, values, None)
        return values

    def set_raw_state(self, values: Floats) -> None:
        """Replace the packed model state of the device."""
        self._copy(self._library.elisa_gpu_write, values, 0)

    def with_trajectory_of(self, state: Floats, other: Floats) -> array[float]:
        """`state` with what a trajectory keeps between steps taken from `other`; both are packed model states."""
        merged = array("f", state)
        for position in range(0, len(self._dynamic), 2):
            first, count = self._dynamic[position], self._dynamic[position + 1]
            merged[first:first + count] = other[first:first + count]  # type: ignore[assignment]  # an array of FP32 as it is
        return merged

    def _copy(self, entry: Callable[..., int], values: Floats, first: int | None) -> None:
        """Copy between `values` and the device through `entry`, from device value `first` on where it takes one."""
        error, (lent, _owner) = create_string_buffer(1024), _view(values)
        where = () if first is None else (first,)
        with self._lock:
            self._check_state()
            if not entry(self._handle, lent.data, lent.len, *where, error, len(error)):
                raise RuntimeError(error.value.decode(errors="replace"))

    def reset(self) -> None:
        """Start a new trajectory on every network, keeping the weights and biases."""
        error = create_string_buffer(1024)
        with self._lock:
            self._check_state()
            if not self._library.elisa_gpu_zero(self._handle, addressof(self._dynamic), len(self._dynamic), error,
                                                len(error)):
                self._failed = True
                raise RuntimeError(error.value.decode(errors="replace"))

    def _check_state(self) -> None:
        if self._failed:
            raise RuntimeError("GPU training failed previously; restore a checkpoint to continue")

    def snapshot(self) -> Iterator[LayerParts]:
        state = self.raw_state()
        offset = 0
        for counts in self._counts:
            layer = []
            for count in counts:
                layer.append(None if count is None else state[offset:offset + count])
                offset += count or 0
            yield [layer[slot] for slot in _CHECKPOINT_PARTS]
