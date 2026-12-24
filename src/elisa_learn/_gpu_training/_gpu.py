"""Networks on a GPU, as handles of the library's network and of its copy on the device."""

from __future__ import annotations

import sys
from array import array
from ctypes import Structure, byref, c_double, c_float, c_size_t, c_uint, c_uint32, c_uint64
from functools import lru_cache
from itertools import chain
from threading import Lock
from typing import TYPE_CHECKING, Any, Final

from .._callers import ShownArray
from .._devices import _device_kind, _device_number
from .._handles import RUNNING
from .._layers import _MODEL_PARTS, _STATE_FIELDS
from .._library_binding import explained
from .._library_calls import _NOTHING, choice, lend, quick, whole
from .._live import as_view
from .._owned import ADAM_STEPS, MOMENTS, STEPS, _extras, _layout, _Room, fill
from ..networks._block_learner import PassPlan, _device
from ..networks._dense_network import NetworkError, Rule, Trial, taken_by
from ._curvature import INSTEAD, Curvature, factor_values
from ._native import _block_kernels, _check_number, _library
from ._trainer import _ETA_SCALE_FIELD, Trainer, _float_bits

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from .._layers import DenseGLE
    from typing_extensions import Unpack

    from .._types import AlignmentRule, DescentRule, Device, DeviceMetrics, Dynamics, Floats, LayerParts, Losses
    from ..networks._block_learner import BlockPlan

_INVALID, _SETTING, _NO_MEMORY = 1, 11, 52
# The backends whose spans may keep their tape of rates in half precision.
_HALF_RATES: Final = ("cuda", "rocm")
_PLATFORMS: Final = {"metal": ("darwin", "Metal requires macOS and a Metal-capable GPU"),
                     "cuda": ("linux", "CUDA requires Linux with a compatible NVIDIA GPU and CUDA toolkit"),
                     "rocm": ("linux", "ROCm requires Linux with a supported AMD GPU and ROCm's HIP, hipBLAS and rocSOLVER")}
# The parts of a layer in the order that checkpoints list them.
_PARTS: Final = (*_STATE_FIELDS, *(name for name in _MODEL_PARTS if name != "plasticity"))


class _Chunk(Structure):
    """`ElisaLearnDeviceChunk`."""

    _fields_ = [*((name, c_uint32) for name in ("supervised", "recorded", "timed", "block")), ("device", PassPlan)]


class _Report(Structure):
    """`ElisaLearnDeviceReport`."""

    _fields_ = [*((name, c_double) for name in ("seconds", "forward_seconds", "feedback_seconds", "learning_seconds")),
                *((name, c_uint64) for name in ("bytes", "blocks", "folds", "kept", "refused")),
                *((name, c_uint32) for name in ("passes", "failed", "curvature", "continues"))]


class _Lent(Structure):
    """`ElisaLearnLentTrainer`."""

    _fields_ = [(name, c_uint64) for name in ("library", "trainer", "state")]


class _Work(Structure):
    """`ElisaLearnOutsideWork`."""

    _fields_ = [("steps", c_uint64), ("adam_steps", c_uint64), ("failed", c_uint32), ("reserved", c_uint32)]


# How many counts the library keeps of what a copy has learned in blocks.
_PROGRESS = 8


@lru_cache(maxsize=1)
def _width() -> Callable[[Any], int]:
    """How many numbers describe the layers of a copy."""
    found = quick("device_network_lent_words")
    found.restype = c_uint64  # type: ignore[attr-defined]  # a function of ctypes
    return found


class DeviceFrames:
    """FP32 values copied into device memory of their own, which chunks read in place of host frames.

    The memory lives as long as this object and depends on no network, so it may outlive the one that it was made for.
    """

    _number = 0

    def __init__(self, number: int, count: int) -> None:
        self._number, self._count = number, count

    @property
    def address(self) -> int:
        """The device address of the values."""
        found = array("Q", (0,))
        _done(quick("device_frames_address")(whole(self._number), *lend(found)))
        return found[0]

    def __len__(self) -> int:
        return self._count

    def __del__(self, _release: Callable[..., int] = quick("device_frames_release")) -> None:
        if self._number:
            _release(whole(self._number))


def _words(status: int, message: array[int] | None) -> str:
    """What a status means, in the device's words where it had any."""
    return (b"" if message is None else message.tobytes()).split(b"\0")[0].decode(errors="replace") or explained(status)


def _done(status: int, message: array[int] | None = None) -> None:
    """Raise what a status other than zero means."""
    if status:
        words = _words(status, message)
        if status in (_INVALID, _SETTING):
            raise NetworkError(status, words)
        if status == RUNNING and message is not None:
            raise RuntimeError(f"{words} is still running on these networks")
        raise MemoryError(words) if status == _NO_MEMORY else RuntimeError(words)


def _counting(counts: bytes, taken: Sequence[tuple[int, int]]) -> array[int]:
    """A layout's counts for networks that have taken these steps and Adam steps, with those of each where they differ."""
    counting = array("Q", counts)
    counting[STEPS], counting[ADAM_STEPS] = taken[0]
    if len(set(taken)) > 1:
        counting.extend(chain.from_iterable(taken))
    return counting


class GPUTraining(Trainer):
    """Networks of one shape that the library has a copy of on a GPU.

    The library holds the networks and takes them on; this class says where they are. What still drives the trainer from
    here borrows it, and the library learns of it through `_check_state` and `_failed`.
    """

    _copy_number = 0

    def __init__(self, device: Device, networks: Sequence[Sequence[DenseGLE]],
                 taken: Sequence[tuple[int, int]] = ((0, 0),)) -> None:
        if any(len(layer.plasticity) for layers in networks for layer in layers):
            raise ValueError("plasticity runs on the CPU; set_eta_scale() slows or freezes a layer on a GPU")
        kind, number = _device_kind(device), _device_number(device)
        platform, refusal = _PLATFORMS[kind]
        if not sys.platform.startswith(platform):
            raise RuntimeError(refusal)
        self._library, library = _library(kind)
        if number is not None:
            _check_number(self._library, kind, number)
        self._device = device
        self.keeps_half_rates = kind in _HALF_RATES
        loads_apart = hasattr(self._library, "elisa_gpu_load_blocks")
        self._has_blocks = not loads_apart or _block_kernels(kind, library) is not None
        self._holds_blocks = not loads_apart
        self._lock, self._message = Lock(), array("B", bytes(1024))
        self._networks, first = len(networks), networks[0]
        self._layer_count = len(first)
        self.shape = (first[0].batch, (first[0].inputs, *(layer.outputs for layer in first)),
                      tuple(layer.activation for layer in first), tuple(map(_extras, first)))
        self.has_backward_weights = any("backward_weights" in extras for extras in self.shape[3])
        self.parameter_count = sum((layer.inputs + 1) * layer.outputs for layer in first)
        self._block_kept = self.parameter_count + 3 * sum(layer.outputs for layer in first)
        self._room = self._own(networks, taken)
        self._open(device)

    def _own(self, networks: Sequence[Sequence[DenseGLE]], taken: Sequence[tuple[int, int]]) -> _Room:
        """Give the library networks with what these layers have, and the steps and the Adam steps that each has taken."""
        moments = max(2 if len(layer.second_moment) else 1 if len(layer.velocity) else 0
                      for layers in networks for layer in layers)
        layout = _layout(*self.shape, moments)
        cells: memoryview[float] = memoryview(array("f", [0.0]) * (layout.cells * len(networks)))
        counts, number = _counting(layout.counts, taken), array("Q", (0,))
        for network, layers in enumerate(networks):
            fill(cells[network * layout.cells:(network + 1) * layout.cells], layers, layout)
        _done(quick("network_own")(*lend(counts), *lend(cells), *lend(number)))
        return _Room(number[0])

    def _open(self, device: Device) -> None:
        """Copy the networks to the device."""
        number = array("Q", (0,))
        try:
            opened = _device(device)
        except NetworkError as error:
            raise RuntimeError(f"{device}: {error}") from error
        status = quick("device_network_open")(whole(self._room.number), whole(opened), *lend(number), *lend(self._message))
        if status and status not in (_INVALID, _SETTING, _NO_MEMORY):
            raise RuntimeError(f"{device}: {_words(status, self._message)}")
        _done(status, self._message)
        self._copy_number = number[0]
        self._locate()

    def _locate(self) -> None:
        """Learn where the trainer and the networks' counts are, which hold until the networks keep more moments."""
        self.counts, _ = self._current()
        self._layout = (c_uint * _width()(whole(self._copy_number)))()
        self._dynamic = (c_uint * (2 * self._layer_count * self._networks))()
        self._borrow(blocks=False)

    def _borrow(self, *, blocks: bool) -> None:
        lent = _Lent()
        _done(quick("device_network_lend")(whole(self._copy_number), choice(blocks), byref(lent), byref(self._layout),
                                           c_size_t(len(self._layout)), byref(self._dynamic), c_size_t(len(self._dynamic)),
                                           *lend(self._message)), self._message)
        self._handle, self._count = lent.trainer, lent.state

    def _current(self) -> tuple[memoryview[int], memoryview[float]]:
        """The networks' counts and cells with all that they have learned."""
        found = array("Q", bytes(32))
        _done(quick("network_lend")(whole(self._room.number), *lend(found)))
        return self._room.view(found[0], found[1], c_uint64, "Q"), self._room.view(found[2], found[3], c_float, "f")

    def brought_back(self) -> tuple[memoryview[int], memoryview[float]]:
        """The library's counts and cells, once they have what the copy has learned."""
        with self._lock:
            return self._current()

    def take_over(self, counts: memoryview[int], cells: memoryview[float]) -> None:
        """Go on as networks of the same shape do, whose counts and cells these are."""
        own_counts, own_cells = self.brought_back()
        own_counts[:], own_cells[:] = counts, cells
        self._asked("device_network_send")

    def __del__(self, _close: Callable[..., int] = quick("device_network_close")) -> None:
        # The copy goes first. The library's network goes with the last view of it.
        if self._copy_number:
            _close(whole(self._copy_number))

    @property
    def learns_blocks(self) -> bool:
        """Whether the backend has the kernels of block learning."""
        return self._has_blocks and hasattr(self._library, "elisa_gpu_run_blocks")

    def _hold_blocks(self) -> None:
        """Load the block kernels into the trainer, where its backend loads them apart and it does not hold them yet."""
        if not self._holds_blocks:
            self._borrow(blocks=True)
            self._holds_blocks = True

    @property
    def _failed(self) -> bool:
        """Whether the device has failed, after which nothing more comes from it."""
        return bool(self._report().failed)

    @_failed.setter
    def _failed(self, failed: bool) -> None:
        if failed:
            self._returned(failed=1)

    def _returned(self, failed: int = 0) -> None:
        """Say that the networks on the device are ahead of the library's."""
        _done(quick("device_network_return")(whole(self._copy_number), byref(_Work(failed=failed))))

    def _check_state(self) -> None:
        super()._check_state()
        self._returned()

    def _report(self) -> _Report:
        report = _Report()
        _done(quick("device_network_report")(whole(self._copy_number), byref(report)))
        return report

    def metrics(self) -> DeviceMetrics:
        """How long the last call kept the device, each phase's time where they were timed, and the memory held there."""
        report = self._report()
        phases = report.forward_seconds, report.feedback_seconds, report.learning_seconds
        return {"seconds": report.seconds, "allocated_bytes": report.bytes, "phase_seconds": phases if any(phases) else None}

    def refused(self, status: int) -> None:
        """Raise what a status means, in the device's words where it had any."""
        _done(status, self._message)

    def _asked(self, name: str, *arguments: Any) -> None:  # noqa: ANN401 - as the function takes them
        """Ask the library's function `name` for something of the copy, with room for the device's words."""
        with self._lock:
            _done(quick(name)(whole(self._copy_number), *arguments, *lend(self._message)), self._message)

    def follow_on(self, continues: bool) -> None:
        """Say whether the next block follows the last one in time."""
        _done(quick("device_network_follow_on")(whole(self._copy_number), choice(continues), *lend(self._message)), self._message)

    def settle(self, plan: BlockPlan) -> None:
        """Get ready for blocks that the caller takes with the trainer itself by a plan, which gets what the first plan with a
        curvature settled."""
        self._asked("device_network_settle", byref(plan))

    def progress(self) -> tuple[array[int], array[float]]:
        """How far the networks' blocks have come, as the library counts it, and each network's damping."""
        counts, dampings = array("Q", bytes(8 * _PROGRESS)), array("d", bytes(8 * self._networks))
        _done(quick("device_network_progress")(whole(self._copy_number), *lend(counts), *lend(dampings)))
        return counts, dampings

    def go_on(self, counts: array[int], dampings: array[float]) -> None:
        """Take over how far blocks have come that the caller took with the trainer itself, laid out as `progress` gives it."""
        _done(quick("device_network_go_on")(whole(self._copy_number), *lend(counts), *lend(dampings)))

    @property
    def dampings(self) -> tuple[float, ...]:
        """Each network's damping, which the trust region moves."""
        return tuple(self.progress()[1])

    def curvature(self, network: int = 0) -> Curvature:
        """A network's curvature as it is now."""
        batch, widths, *_ = self.shape
        shapes = list(zip(widths[1:], widths))
        factors = array("d", bytes(8 * factor_values(shapes)))
        self._asked("device_network_factors", whole(network), *lend(factors))
        return Curvature(shapes, ShownArray(factors, INSTEAD), self.dampings[network], self._report().folds)

    def gradient(self, network: int = 0) -> array[float]:
        """A network's gradient from the last block: layer by layer, the weights' and then the biases'."""
        values = array("f", bytes(4 * self.parameter_count))
        self._asked("device_network_gradient", whole(network), *lend(values))
        return values

    def set_gradient(self, values: Floats, network: int = 0) -> None:
        """Replace each of a network's gradients, for a block's step to move its parameters along."""
        self._asked("device_network_replace_gradient", whole(network), *lend(as_view(values)))

    def calibration(self, network: int = 0) -> array[float]:
        """What a network keeps for the calibrated boundary: each neuron's running sum of products, then of squares,
        then its gain, the neurons layer by layer."""
        values = array("f", bytes(12 * self.neuron_count))
        self._asked("device_network_boundary", whole(network), *lend(values))
        return values

    def set_calibration(self, values: Floats, network: int = 0) -> None:
        """Replace what a network keeps for the calibrated boundary, laid out as `calibration` gives it."""
        self._asked("device_network_replace_boundary", whole(network), *lend(as_view(values)))

    def block_memory(self) -> tuple[int, ...]:
        """Where the block buffer lies: its address, how many FP32 values it holds, and the stream, or on Metal the
        command queue, that orders the work on it. Each network's values lie `block_stride` after the network's
        before it. The address holds until the next call that runs blocks."""
        place = array("Q", bytes(24))
        self._asked("device_network_block_memory", *lend(place))
        return tuple(place)

    def keeps_frames(self) -> bool:
        """Whether `keep_frames` can hold values on this backend's device."""
        return hasattr(self._library, "elisa_gpu_keep")

    def keep_frames(self, values: Floats) -> DeviceFrames:
        """`values` in device memory that `run` reads as its frames or signals, uploaded once."""
        number, message = array("Q", (0,)), array("B", bytes(1024))
        _done(quick("device_frames_keep")(whole(_device(self._device)), *lend(as_view(values)), *lend(number), *lend(message)), message)
        return DeviceFrames(number[0], len(values))

    def keep_examples(self, inputs: Floats, targets: Floats) -> tuple[DeviceFrames, DeviceFrames] | None:
        """Examples in device memory, where the device gathers sequences from them itself, or None."""
        numbers = array("Q", (0, 0))
        self._asked("device_network_keep_examples", *lend(as_view(inputs)), *lend(as_view(targets)), *lend(numbers))
        return (DeviceFrames(numbers[0], len(inputs)), DeviceFrames(numbers[1], len(targets))) if numbers[0] else None

    def taken_by(self, network: int) -> tuple[int, int]:
        """The steps and the Adam steps that a network has taken."""
        return taken_by(self.counts, network)

    def keeps(self, moment: str) -> bool:
        """Whether the layers keep `moment`, "velocity" or "second_moment"."""
        return self.counts[MOMENTS] > (moment == "second_moment")

    def remember(self, moments: int) -> None:
        """Keep at least so many moments from now on. Those that are new start at zero."""
        former = array("Q", (0,))
        with self._lock:
            _done(quick("device_network_remember")(whole(self._copy_number), whole(moments), *lend(former), *lend(self._message)),
                  self._message)
            if former[0]:
                # Whoever still reads the former cells has their memory, which goes with the last such view.
                number, self._room.number = self._room.number, former[0]
                self._room = _Room(number)
                self._holds_blocks = not hasattr(self._library, "elisa_gpu_load_blocks")
                self._locate()

    def set_eta_scale(self, position: int, scale: float) -> None:
        """Give layer `position` a new learning-rate scale for the chunks that follow."""
        with self._lock:
            _done(quick("device_network_scale")(whole(self._copy_number), whole(position), c_double(scale), *lend(self._message)),
                  self._message)
        width = len(self._layout) // self._layer_count
        self._layout[(position + 1) * width - _ETA_SCALE_FIELD] = _float_bits(scale)

    def run(self, frames: Floats | DeviceFrames, signals: Floats | DeviceFrames, trajectory: array[float],
            record_layer: int, supervised: bool, parameters: Sequence[float], weight_decay: float,
            alignment: AlignmentRule, descent: DescentRule, time_rate: float = 0.0, timed: bool = False) -> Losses | None:
        """Run one chunk per network and count its steps. Returns one loss per network, or one float for a single network.

        `parameters` holds dt, tau_m, tau_r, eta and eta_backward, `alignment` the Phaseless Alignment Learning settings,
        and `descent` the momentum, whether steps look ahead by Nesterov's rule, and Adam's settings. `time_rate` moves the
        time constants of the layers that learn them, and `timed` takes each phase apart and times it. Frames and signals are
        both host buffers, or both `DeviceFrames`.
        """
        kept = isinstance(frames, DeviceFrames)
        if kept != isinstance(signals, DeviceFrames):
            raise TypeError("frames and signals must both be kept on the device, or neither")
        momentum, nesterov, adam = descent
        rule = Rule(*parameters[:4], weight_decay, momentum, adam["second_decay"], adam["epsilon"], parameters[4],
                    alignment["deviation"], alignment["rate"], alignment["decay"], time_rate, nesterov, adam["stepping"], 1,
                    alignment["seed"])
        chunk = _Chunk(supervised, record_layer + 1 if len(trajectory) else 0, timed)
        losses = array("f", bytes(4 * self._networks))
        given = ((whole(frames._number), whole(signals._number)) if kept  # type: ignore[union-attr]  # both are
                 else (*lend(as_view(frames)), *lend(as_view(signals))))  # type: ignore[arg-type]  # both are the host's
        with self._lock:
            _done(quick("device_network_run_kept" if kept else "device_network_run")(
                whole(self._copy_number), byref(rule), byref(chunk), *given, *lend(losses), *lend(trajectory),
                *lend(self._message)), self._message)
        if not supervised:
            return None
        return tuple(losses) if self._networks > 1 else losses[0]

    def answers(self, frames: Floats, onward: bool, repeat: int, **time: Unpack[Dynamics]) -> memoryview[float]:
        """The last layer's rates at every step, network by network, with frames that last `repeat` steps, from rest or `onward`
        from here. Nothing changes."""
        batch, widths, *_ = self.shape
        rates = array("f", bytes(4 * (len(frames) // widths[0] * repeat * widths[-1])))
        self._asked("device_network_answer", byref(Rule(time["dt"], time["tau_m"], time["tau_r"])), byref(Trial(onward, 0, repeat)),
                    *lend(as_view(frames)), *lend(rates))
        return memoryview(rates).cast("B").cast("f", (self._networks, len(rates) // (self._networks * batch * widths[-1]), batch,
                                                      widths[-1])).toreadonly()

    def judged(self, frames: Floats, targets: Floats, onward: bool, repeat: int, **time: Unpack[Dynamics]) -> array[float]:
        """Each network's mean squared error, as `answers` runs the networks. Nothing changes."""
        losses = array("d", bytes(8 * self._networks))
        self._asked("device_network_judge", byref(Rule(time["dt"], time["tau_m"], time["tau_r"])), byref(Trial(onward, 0, repeat)),
                    *lend(as_view(frames)), *lend(as_view(targets)), *lend(losses))
        return losses

    def answer_in_blocks(self, frames: Floats, steps: int, layer: int, length: int, integration: Sequence[float],
                         passes: PassPlan) -> array[float]:
        """A layer's rates at every step, for networks that learn nothing, in blocks of up to `length` steps whose layers do not
        hear from the ones above."""
        batch, widths, *_ = self.shape
        rates = array("f", bytes(4 * steps * batch * widths[layer + 1] * self._networks))
        chunk = _Chunk(recorded=layer + 1, block=length, device=passes)
        self._asked("device_network_run", byref(Rule(*integration)), byref(chunk), *lend(as_view(frames)), *_NOTHING,
                    *lend(array("f", bytes(4 * self._networks))), *lend(rates))
        self.settled_passes = self._report().passes
        return rates

    def reset(self) -> None:
        """Start a new trajectory on every network, keeping the weights and biases."""
        with self._lock:
            _done(quick("device_network_rest")(whole(self._copy_number), *lend(self._message)), self._message)

    def snapshot(self) -> Iterator[LayerParts]:
        """What a checkpoint keeps of every layer of every network, None where a layer has no such part."""
        with self._lock:
            _done(quick("device_network_bring_back")(whole(self._copy_number), *lend(self._message)), self._message)
            _, cells = self._current()
        layout = _layout(*self.shape, self.counts[MOMENTS])
        for first in range(0, len(cells), layout.cells):
            own = cells[first:first + layout.cells]
            for parts in layout.parts:
                found = {name: own[place] for name, place in parts}
                yield [found.get(name) for name in _PARTS]  # type: ignore[misc]  # in the order of LayerParts
