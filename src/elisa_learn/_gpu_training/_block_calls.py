"""The calls in which the library teaches networks on a GPU in blocks."""

from __future__ import annotations

from array import array
from ctypes import CFUNCTYPE, POINTER, Structure, addressof, byref, c_double, c_int32, c_uint32, c_uint64, c_void_p
from time import perf_counter
from typing import TYPE_CHECKING, Any, Final, NamedTuple, TypeVar

from .._library_binding import flag
from .._library_calls import lend, quick, whole
from .._live import as_view
from ..networks._native_fit import _interruptible
from ._pause import _KINDS, paused

if TYPE_CHECKING:
    from collections.abc import Callable
    from ctypes import _Pointer

    from .._library_binding import Cancellation
    from .._types import BeforeStep, Floats
    from ..networks._block_learner import BlockDetails, BlockPlan
    from ..networks._dense_network import Rule
    from ._gpu import DeviceFrames, GPUTraining

Made = TypeVar("Made")
_CANCELLED, _DIVERGED, _UNSOLVED = 5, 12, 20
# The seconds that a call may keep Ctrl-C waiting.
_BRIEF: Final = 0.1
_PAUSED: Final = CFUNCTYPE(c_int32, c_void_p, c_uint32, c_uint64, c_uint64, POINTER(c_double), c_uint64)


class _Watcher(Structure):
    """`ElisaLearnBlockWatcher`."""

    _fields_ = [("context", c_void_p), ("paused", _PAUSED), ("watches", c_uint32)]


class Picked(NamedTuple):
    """Sequences to gather from examples: those that the device has, or None, and the number of each sample's example."""

    kept: tuple[DeviceFrames, DeviceFrames] | None
    numbers: array[int]


class Lessons(NamedTuple):
    """Every network's inputs and targets, network by network, or those of the examples to pick from.

    `rates` holds one learning rate for all of them, or, where `each`, one for each sequence that starts from rest.
    """

    inputs: Floats
    targets: Floats
    steps: int
    rates: array[float]
    each: bool = False
    picked: Picked | None = None


def taught(gpu: GPUTraining, rule: Rule, plan: BlockPlan, details: BlockDetails, lessons: Lessons,
           before_step: BeforeStep | None = None) -> array[float]:
    """Take the lessons, and return what every network lost on the first of the rates, then on the second."""
    losses = array("d", bytes(8 * gpu.networks * len(lessons.rates)))
    # The library keeps a signal waiting only as long as the device does, unless a curvature divides every block.
    once = before_step is not None or not plan.curvature or lessons.steps <= plan.length
    batch, errors = gpu.shape[0], []

    def looked(_context: int | None, kind: int, block: int, steps: int, found: _Pointer[c_double], count: int) -> int:
        gpu._lock.release()
        try:
            kept = (c_double * count).from_address(addressof(found.contents))
            kept[:] = paused(before_step, gpu, _KINDS[kind], block, steps, batch, kept)
        except BaseException as error:  # noqa: BLE001 - raised again once the library has returned
            errors.append(error)
            return 1
        finally:
            gpu._lock.acquire()
        return 0

    watcher = _Watcher(None, _PAUSED(looked), before_step is not None)

    def taken(cancelled: Cancellation | None) -> int:
        place, *extra = _given(lessons)
        name = ("device_network_train_examples" if extra else "device_network_train_each" if lessons.each else "device_network_train")
        with gpu._lock:
            return quick(name)(
                whole(gpu._copy_number), byref(rule), byref(plan), byref(details), *lend(lessons.rates), *place, *extra,
                *lend(losses), byref(watcher), *lend(gpu._message), flag(cancelled))

    status = watched(gpu, lessons.steps, once, taken)
    gpu.settled_passes, gpu._holds_blocks = gpu._report().passes, gpu._holds_blocks or status == 0
    if errors:
        raise errors[0]
    if status == _UNSOLVED:
        raise ArithmeticError("Cannot invert the damped curvature of a network")
    # A loss that is no longer finite says so itself.
    if status not in (0, _DIVERGED, _CANCELLED):
        gpu.refused(status)
    return losses


def _given(lessons: Lessons) -> tuple[Any, ...]:
    """The lessons as the library takes them, first the frames together and then what tells how to pick from them."""
    frames = *lend(as_view(lessons.inputs)), *lend(as_view(lessons.targets))
    if lessons.picked is None:
        return (frames,)
    if lessons.picked.kept is None:
        return frames, whole(0), whole(0), *lend(lessons.picked.numbers)
    inputs, targets = lessons.picked.kept
    return frames, whole(inputs._number), whole(targets._number), *lend(lessons.picked.numbers)


def watched(gpu: GPUTraining, steps: int, once: bool, taken: Callable[[Cancellation | None], Made]) -> Made:
    """What `taken` returns, which trains for `steps` steps, all in one piece where `once`.

    Ctrl-C ends a long call between its pieces. Python acts on it soon enough after a brief one.
    """
    started, brief = perf_counter(), once or steps * gpu.step_seconds < _BRIEF
    made = taken(None) if brief else _interruptible(taken, None)
    gpu.step_seconds = (perf_counter() - started) / steps
    return made
