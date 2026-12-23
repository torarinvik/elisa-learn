"""A pass of training over whole sequences on a GPU, which the backend takes in one call, chunk by chunk."""

from __future__ import annotations

import os
from array import array
from ctypes import (
    Structure,
    addressof,
    byref,
    c_double,
    c_float,
    c_uint,
    c_uint64,
    c_ulonglong,
    create_string_buffer,
)
from time import perf_counter
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar

from .._credit._buffers import Workspace
from .._library_binding import Cancellation, flag
from ..networks._native_fit import _interruptible
from ._gpu import _UINT_MAX
from ._native import _View, _view

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from .._network import MultilayerGLE
    from .._population import GLEPopulation
    from ._gpu import GPUTraining

_FAILED, _TAKEN = 0, 1
# The seconds that a pass may keep Ctrl-C waiting.
_BRIEF = 0.1
Losses = TypeVar("Losses")


class Course(NamedTuple):
    """What a pass trains on, a pair of flat inputs and targets for each network, and how it goes through them.

    Every one of the `steps // repeat` frames lasts `repeat` steps, a chunk has at most `length` steps, and `order`
    numbers the groups of `hold` frames in the order they come in, or is None where they stay in their own.
    """

    lessons: Sequence[tuple[Any, Any]]
    batch: int
    widths: tuple[int, int]
    steps: int
    length: int
    repeat: int
    hold: int
    order: array[int] | None


class _Lesson(Structure):
    """One network's sequence, as the backend's `Passes::Lesson` lays it out."""
    _fields_ = [("inputs", _View), ("targets", _View)]


class _Rule(Structure):
    """How the weights move, as the backend's `Passes::Rule` lays it out."""
    _fields_ = [("dt", c_float), ("tau_m", c_float), ("tau_r", c_float), ("eta", c_float), ("eta_backward", c_float),
                ("weight_keep", c_float), ("deviation", c_float), ("rate", c_float), ("decay", c_float),
                ("seed", c_uint), ("first_step", c_uint), ("adam_steps", c_uint64)]


class _Course(Structure):
    """Which steps a chunk takes, as the backend's `Passes::Course` lays it out."""
    _fields_ = [("length", c_uint64), ("repeat", c_uint64), ("hold", c_uint64), ("order", _View), ("lessons", _View)]


class _Room(Structure):
    """Where chunks are gathered, as the backend's `Passes::Room` lays it out."""
    _fields_ = [("inputs", _View), ("targets", _View), ("losses", _View)]


class _Account(Structure):
    """What a pass hands back, as the backend's `Passes::Account` lays it out."""
    _fields_ = [("losses", _View), ("steps", c_uint64), ("seconds", c_double), ("memory", c_ulonglong)]


def whole_pass(model: MultilayerGLE | GLEPopulation, course: Course, parameters: Sequence[float],
               alignment: dict[str, Any], descent: tuple[float, bool, dict[str, Any]],
               time_rate: float = 0.0) -> tuple[float, ...] | None:
    """Train every network of `model` on its sequence, count the steps, and return each one's mean loss.

    None says that `train` has to take the chunks, one by one: where the backend was built without passes, where its
    phases are profiled, and where the weights stay still, as such chunks run forward in blocks.
    """
    gpu = model._gpu
    if not hasattr(gpu._library, "elisa_gpu_train_pass") or os.environ.get("ELISA_GPU_PROFILE") == "1":
        return None
    if time_rate == 0.0 and gpu._leaves_weights_still(parameters, alignment, descent):
        return None

    def taken(cancelled: Cancellation | None) -> tuple[float, ...] | None:
        steps, losses = train_pass(gpu, course, parameters, alignment, descent, time_rate, cancelled)
        model._steps += steps
        model._adam_steps += steps if descent[2]["stepping"] else 0
        return losses

    return watched(gpu, course.steps, course.length >= course.steps, taken)


def watched(gpu: GPUTraining, steps: int, whole: bool, taken: Callable[[Cancellation | None], Losses]) -> Losses:
    """What `taken` returns, which trains for `steps` steps, all in one piece where `whole`.

    Ctrl-C ends a long call between its pieces. Python acts on it soon enough after a brief one.
    """
    started, brief = perf_counter(), whole or steps * gpu.step_seconds < _BRIEF
    losses = taken(None) if brief else _interruptible(taken, None)
    gpu.step_seconds = (perf_counter() - started) / steps
    return losses


def train_pass(gpu: GPUTraining, course: Course, parameters: Sequence[float], alignment: dict[str, Any],
               descent: tuple[float, bool, dict[str, Any]], time_rate: float,
               cancelled: Cancellation | None) -> tuple[int, tuple[float, ...] | None]:
    """Train every network on its sequence. Returns how many steps the pass took and each network's mean loss, or
    None in place of the losses where it was cancelled before its end. The settings are as `GPUTraining.run` takes
    them.
    """
    networks, longest, (inputs, outputs) = gpu.networks, min(course.length, course.steps), course.widths
    chunk = networks * longest * course.batch
    if chunk * (inputs + outputs) + networks * (gpu._signal_stride + longest + 1) > _UINT_MAX:
        raise ValueError("chunk exceeds the GPU backend's 32-bit indexing limit")
    lent = networks == 1 and course.repeat == 1 and course.order is None
    if gpu.room is None:
        gpu.room = Workspace()
    gathered = [gpu.room.take(name, 0 if lent else chunk * width) for name, width in zip(("inputs", "targets"), course.widths)]
    found, losses = gpu.room.take("losses", networks), array("d", bytes(8 * networks))
    lessons, owners = (_Lesson * networks)(), []
    for lesson, given in zip(lessons, course.lessons):
        (lesson.inputs, first), (lesson.targets, second) = map(_view, given)
        owners += first, second
    order = _lent(course.order or array("Q"), c_uint64)
    room = _Room(*(_lent(values, c_float) for values in (*gathered, found)))
    account = _Account(_lent(losses, c_double))
    plan = _Course(course.length, course.repeat, course.hold, order, _View(addressof(lessons), networks))
    rule = _Rule(*parameters, *(alignment[name] for name in ("deviation", "rate", "decay", "seed", "first_step")),
                 descent[2]["first_step"])
    error = create_string_buffer(1024)
    with gpu._lock:
        gpu._check_state()
        gpu._set_descent(*descent)
        gpu._set_time_rate(time_rate)
        status = gpu._library.elisa_gpu_train_pass(gpu._handle, gpu._layout, gpu._layer_count, course.batch, byref(rule),
                                                   byref(plan), byref(room), flag(cancelled), byref(account), error,
                                                   len(error))
        if status == _FAILED:
            gpu._failed = True
            raise RuntimeError(error.value.decode(errors="replace"))
        gpu.seconds, gpu.phase_seconds = account.seconds, None
    return account.steps, tuple(losses) if status == _TAKEN else None


def _lent(values: array[Any] | memoryview, kind: Any) -> _View:
    """A view of a buffer that its owner keeps alive, for the backend to read or fill."""
    return _View(addressof(kind.from_buffer(values)), len(values)) if len(values) else _View(None, 0)
