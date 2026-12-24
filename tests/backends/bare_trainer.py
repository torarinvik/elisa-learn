"""A copy's trainer, driven by the backend's own C functions, which the library otherwise calls."""

from __future__ import annotations

from array import array
from ctypes import (CDLL, Structure, byref, c_char_p, c_float, c_int, c_size_t, c_uint, c_uint64, c_ulonglong, c_void_p,
                    create_string_buffer)
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from backends.block_device import BLOCK_DEVICE, HOST
from elisa_learn._gpu_training import _blocks
from elisa_learn._library_binding import explained
from elisa_learn._library_calls import choice, lend, quick, whole
from elisa_learn._live import as_view

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from elisa_learn._gpu_training._gpu import GPUTraining
    from elisa_learn._types import Floats, PlanSettings

# The phases a block may run, as the backend numbers them.
TAPE, REVERSE, CALIBRATE, WHITEN, GRADIENT, STEP = 1, 2, 4, 8, 16, 32
# A recorded layer past every network's last: the kernels record nothing.
NOTHING_RECORDED = 2**32 - 1
# The most diagonal blocks of a factor, NewtonBlocks::MOST, and what a layer's solver reports take, NewtonStatuses::A_LAYER.
_REPORTS_A_LAYER = 4 * 16
# The C parameters of a view: where its values start, and how many there are.
_VIEW = [c_void_p, c_size_t]


class BlockPlan(Structure):
    """What a call asks of a chunk's blocks, as the backend's `BlockHost::Plan` lays it out."""

    _fields_ = [("length", c_uint), ("phases", c_uint), ("boundary", c_uint), ("probing", c_uint), ("seed", c_uint),
                ("continues", c_uint), ("feeds_back", c_uint), ("supervised", c_uint), ("record_layer", c_uint), ("passes", c_uint),
                ("forgetting", c_float), ("strength", c_float), ("cut", c_float), ("band", c_float), ("products", c_uint),
                ("input_halves", c_uint), ("first_sample", c_uint), ("whole_batch", c_uint), ("rates", c_uint)]


class _Lent(Structure):
    """`ElisaLearnLentTrainer`."""

    _fields_ = [(name, c_uint64) for name in ("library", "trainer", "state")]


class _Work(Structure):
    """`ElisaLearnOutsideWork`."""

    _fields_ = [("steps", c_uint64), ("adam_steps", c_uint64), ("failed", c_uint), ("reserved", c_uint)]


@lru_cache(maxsize=1)
def backend() -> CDLL:
    """The backend's library with the C signatures of what the tests call."""
    native, texts = CDLL(str(HOST)), [*_VIEW]
    arguments: dict[str, tuple[list[Any], Any]] = {
        "held_bytes": ([c_void_p], c_ulonglong),
        "destroy": ([c_void_p], None),
        "read": ([c_void_p, *_VIEW, *texts], c_int),
        "zero": ([c_void_p, *_VIEW, *texts], c_int),
        **{name: ([c_void_p, *_VIEW, c_uint, *texts], c_int)
           for name in ("write", "read_blocks", "write_blocks", "read_curvature", "write_curvature")},
        # The move, the layers and the networks, then the move's number and the rows of a factor's diagonal blocks.
        "newton": ([c_void_p, c_uint, c_uint, c_uint, c_float, c_uint, *texts], c_int),
        # The layers and the networks, then the network, its damping and its factors' correction.
        "invert_curvature": ([c_void_p, c_uint, c_uint, c_uint, c_float, c_float, c_uint, *texts], c_int),
        # The layers and the networks. The plan is followed by the losses, the recorded rates and the passes taken.
        "run_blocks": ([c_void_p, c_void_p, c_uint, c_uint, c_void_p, c_void_p, c_uint, c_uint, *[c_float] * 5, *[c_void_p] * 4,
                        *texts], c_int)}
    if BLOCK_DEVICE == "metal":
        arguments.update(compile=([c_char_p, *texts], c_void_p), create_compiled=([c_void_p, *_VIEW, *texts], c_void_p),
                         release_compiled=([c_void_p], None))
    for name, (parameters, answer) in arguments.items():
        function = getattr(native, f"elisa_gpu_{name}")
        function.argtypes, function.restype = parameters, answer
    return native


def block_plan(settings: PlanSettings, phases: int, continues: bool = False) -> BlockPlan:
    """A plan for blocks whose targets are the signals."""
    return BlockPlan(phases=phases, continues=continues, feeds_back=settings["boundary"], supervised=1,
                     record_layer=NOTHING_RECORDED, passes=_blocks._PASSES, input_halves=_blocks._INPUT_HALVES, **settings)


def credit_phases(settings: PlanSettings) -> int:
    """The phases that leave a block's gradient: tape, reverse, fit the gains, whiten, sum."""
    calibrate = CALIBRATE if settings["boundary"] else 0
    whiten = WHITEN if settings["strength"] or settings["band"] else 0
    return TAPE | REVERSE | calibrate | whiten | GRADIENT


class BareTrainer:
    """The trainer that a copy has on the device, until the networks keep more moments."""

    def __init__(self, gpu: GPUTraining | None) -> None:
        assert gpu is not None
        self._copy_number, self.networks, self._message = gpu._copy_number, gpu.networks, create_string_buffer(1024)
        words = quick("device_network_lent_words")
        words.restype = c_uint64  # type: ignore[attr-defined]  # a function of ctypes
        self.layers, lent = len(gpu.shape[1]) - 1, _Lent()
        self.layout = (c_uint * words(whole(self._copy_number)))()
        self.ranges = (c_uint * (2 * self.layers * self.networks))()
        self._library_done(quick("device_network_lend")(
            whole(self._copy_number), choice(True), byref(lent), byref(self.layout), c_size_t(len(self.layout)), byref(self.ranges),
            c_size_t(len(self.ranges)), self._message, c_size_t(len(self._message))))
        self.library, self.handle, self.state_count = lent.library, lent.trainer, lent.state
        # How many numbers a network keeps in the block buffer from call to call: its gradient, then three sums per neuron.
        self.kept_count = sum(gpu.block_sizes[:2])

    def _library_done(self, status: int) -> None:
        if status:
            raise RuntimeError(self._message.value.decode(errors="replace") or explained(status))

    def _done(self, succeeded: int) -> None:
        if not succeeded:
            raise RuntimeError(self._message.value.decode(errors="replace"))

    def worked(self) -> None:
        """Say that the networks on the device are ahead of the library's."""
        self._library_done(quick("device_network_return")(whole(self._copy_number), byref(_Work())))

    def copied(self, entry: Callable[..., int], values: Floats, first: int | None = None) -> None:
        """Copy between `values` and the device through `entry`, from device value `first` on where it takes one."""
        where = () if first is None else (first,)
        self._done(entry(self.handle, lend(as_view(values))[0], len(values), *where, self._message, len(self._message)))

    def raw_state(self) -> array[float]:
        """The packed state of all networks."""
        values = array("f", bytes(4 * self.state_count))
        self.copied(backend().elisa_gpu_read, values)
        return values

    def set_raw_state(self, values: Floats) -> None:
        self.copied(backend().elisa_gpu_write, values, 0)
        self.worked()

    def kept_values(self) -> array[float]:
        """What every network keeps in the block buffer from call to call: its gradient, then its sums and gains."""
        values = array("f", bytes(4 * self.networks * self.kept_count))
        self.copied(backend().elisa_gpu_read_blocks, values, 0)
        return values

    def read_curvature(self, values: Floats, first: int) -> None:
        """Fill `values` from the device's Gauss-Newton matrices, from value `first` on."""
        self.copied(backend().elisa_gpu_read_curvature, values, first)

    def write_curvature(self, values: Floats, first: int) -> None:
        """Replace the device's Gauss-Newton matrices from value `first` on by `values`."""
        self.copied(backend().elisa_gpu_write_curvature, values, first)

    def newton(self, move: int, amount: float = 0.0, block: int = 0) -> None:
        """One move of the Gauss-Newton step on every network's gradient, as the backend numbers the moves."""
        self._done(backend().elisa_gpu_newton(self.handle, move, self.layers, self.networks, amount, block, self._message,
                                              len(self._message)))

    def invert_curvature(self, network: int, damping: float, correction: float, block: int = 0) -> bool:
        """Invert a network's damped factors on the device. Returns whether they were positive definite, if only after the device
        had raised their diagonal values by the most that it does."""
        outcome = backend().elisa_gpu_invert_curvature(self.handle, self.layers, self.networks, network, damping, correction, block,
                                                       self._message, len(self._message))
        self._done(outcome)
        return outcome == 1

    def run_blocks(self, frames: Floats, signals: Floats, batch: int, steps: int, parameters: Sequence[float],
                   plan: BlockPlan) -> int:
        """Run the phases that `plan` asks of every block of one chunk per network, and return the passes that the backend took.
        `parameters` holds dt, tau_m, tau_r, eta and the factor weight decay leaves on the weights at each block's step."""
        losses, taken = array("f", bytes(4 * self.networks)), c_uint()
        inputs, wanted = (lend(as_view(values))[0] for values in (frames, signals))
        self._done(backend().elisa_gpu_run_blocks(
            self.handle, self.layout, self.layers, self.networks, inputs, wanted, batch, steps, *parameters, byref(plan),
            lend(losses)[0], None, byref(taken), self._message, len(self._message)))
        self.worked()
        return taken.value


def damp(gpu: GPUTraining | None, network: int, damping: float) -> None:
    """Give a network a damping that no rule would, and have its factors inverted anew."""
    assert gpu is not None
    counts, dampings = array("Q", bytes(64)), array("d", bytes(8 * gpu.networks))
    copy = whole(gpu._copy_number)
    assert not quick("device_network_progress")(copy, *lend(counts), *lend(dampings))
    counts[5], dampings[network] = 0, damping
    assert not quick("device_network_go_on")(copy, *lend(counts), *lend(dampings))


def factor_count(gpu: GPUTraining) -> int:
    """How many values the factors of one network take."""
    widths = gpu.shape[1]
    return sum(outputs ** 2 + (inputs + 1) ** 2 for inputs, outputs in zip(widths, widths[1:]))


def covers(gpu: GPUTraining) -> list[float]:
    """The share of itself by which every diagonal value of a damped factor of n rows was raised, times n, when the device
    last inverted each network's factors: zero where the solver took them as they were, and the last share tried where the
    processor inverted them. It lies just before the solver's reports."""
    trainer, widths, found = BareTrainer(gpu), gpu.shape[1], []
    layers = list(zip(widths, widths[1:]))
    stride = 2 * factor_count(gpu) + 1 + sum(2 * (inputs + 1) * outputs + 2 + _REPORTS_A_LAYER for inputs, outputs in layers)
    for network in range(gpu.networks):
        cover = array("f", [0.0])
        trainer.read_curvature(cover, (network + 1) * stride - _REPORTS_A_LAYER * len(layers) - 1)
        found.append(cover[0])
    return found
