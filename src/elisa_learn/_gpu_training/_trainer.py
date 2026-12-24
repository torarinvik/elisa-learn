"""The calls that a trainer of networks on a device takes, whoever made it and holds its networks."""

from __future__ import annotations

from array import array
from ctypes import Structure, byref, c_float, c_uint, c_uint64, create_string_buffer
from math import inf
from struct import Struct
from typing import TYPE_CHECKING

from .._descent import _QUIET_ADAM
from ._curvature import DEVICE_DAMPING_FLOOR
from ._native import _pointer, _view

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from ctypes import CDLL, Array
    from threading import Lock
    from types import SimpleNamespace

    from .._types import AdamRule, DescentRule, Floats, Losses

_UINT_MAX = 2**32 - 1
# Where a layer's layout keeps the rate its time constants learn at, counted from its first field.
_TIME_RATE_FIELD = 14
# Where a layer's layout keeps, counted back from its end, the momentum, whether it looks ahead by Nesterov's rule, Adam's four
# settings and the learning-rate scale, which follow the offsets of its parts.
_DESCENT_FIELDS, _ETA_SCALE_FIELD = (7, 6, 5, 4, 3, 2), 1


class BlockPlan(Structure):
    """What a call asks of a chunk's blocks, as the backend's `BlockHost::Plan` lays it out."""
    _fields_ = [("length", c_uint), ("phases", c_uint), ("boundary", c_uint), ("probing", c_uint),
                ("seed", c_uint), ("continues", c_uint), ("feeds_back", c_uint), ("supervised", c_uint),
                ("record_layer", c_uint), ("passes", c_uint), ("forgetting", c_float), ("strength", c_float), ("cut", c_float),
                ("band", c_float), ("products", c_uint), ("input_halves", c_uint), ("first_sample", c_uint),
                ("whole_batch", c_uint), ("rates", c_uint)]


def _float_bits(value: float, _pack: Callable[[float], bytes] = Struct("f").pack,
                _unpack: Callable[[bytes], tuple[int]] = Struct("I").unpack) -> int:
    """The 32 bits of an FP32 number, as a layout field holds them."""
    return _unpack(_pack(value))[0]


class Trainer:
    """A trainer whose maker has set where it is and how its networks lie in its state."""

    # Whether spans may keep their tape of rates in half precision.
    keeps_half_rates = False
    # The least damping floor under which the device takes a Gauss-Newton step's products.
    least_damping_floor = DEVICE_DAMPING_FLOOR
    # Whether a library of its own, which the C library finds by its handle, takes the calls.
    is_a_backend = True
    # How long each step of the latest curvature blocks took. None has been timed at first, so the first may be long.
    step_seconds = inf
    # The passes the last call of run_blocks settled on, as the backend numbers them, or None before one.
    settled_passes: int | None = None
    parameter_count: int
    """How many forward weights and biases each network has."""
    _library: CDLL | SimpleNamespace
    _handle: int | None
    _lock: Lock
    _layout: Array[c_uint]
    # What a trajectory keeps between steps in the state: a first number and a count for each layer of each network.
    _dynamic: Array[c_uint]
    _layer_count: int
    _networks: int
    # How many numbers the state has, and how many each network keeps in the block buffer from call to call: its gradient, then
    # three sums per neuron.
    _count: int
    _block_kept: int
    _broken = False

    @property
    def _failed(self) -> bool:
        """Whether the device has failed, after which nothing more comes from it."""
        return self._broken

    @_failed.setter
    def _failed(self, failed: bool) -> None:
        self._broken = failed

    @property
    def held_bytes(self) -> int:
        """The bytes of every device buffer the trainer holds now, whichever calls made them."""
        return self._library.elisa_gpu_held_bytes(self._handle)

    @property
    def trains_sequences(self) -> bool:
        """Whether the backend runs every sequence of a call in one call of its own, which gathers sequences from
        examples kept on the device there."""
        return hasattr(self._library, "elisa_gpu_train_sequences")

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

    @property
    def learns_blocks(self) -> bool:
        """Whether the trainer has the kernels of block learning."""
        return hasattr(self._library, "elisa_gpu_run_blocks")

    def _hold_blocks(self) -> None:
        """Have the kernels of blocks ready, where a trainer loads them apart."""

    @property
    def supports_masked_targets(self) -> bool:
        return hasattr(self._library, "elisa_gpu_supports_masked_targets")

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

    def _check_state(self) -> None:
        if self._failed:
            raise RuntimeError("GPU training failed previously; restore a checkpoint to continue")
