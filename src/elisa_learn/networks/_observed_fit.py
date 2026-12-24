"""What the library does between the passes of a fit: score the networks, keep files and call back into Python."""

from __future__ import annotations

import os
from array import array
from contextlib import contextmanager
from ctypes import (
    CFUNCTYPE,
    POINTER,
    Structure,
    c_char_p,
    c_double,
    c_int32,
    c_int64,
    c_uint32,
    c_uint64,
    c_void_p,
)
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from ctypes import _Pointer, Array
    from threading import Lock

    from typing_extensions import Unpack

    from .._held_out_score import HeldOutScore

# When the library calls back, as it numbers the stages: before a pass, for its scores, and after it.
BEGINS: Final = 1
SCORES: Final = 2
FINISHED: Final = 4
# What a callback may answer.
ONWARD: Final = 0
ENDED: Final = 1
GIVEN_UP: Final = 2

_WATCH: Final = CFUNCTYPE(c_int32, c_void_p, c_uint64, c_uint32, POINTER(c_double), c_uint64)


class Observer(Structure):
    """`ElisaLearnFitObserver`."""

    _fields_ = [("context", c_void_p), ("watch", _WATCH), ("network_path", c_char_p), ("fit_path", c_char_p),
                ("floor", c_double), ("kept", c_uint64), ("hold", c_uint64), ("stages", c_uint32), ("measure", c_uint32),
                ("resumed", c_uint32), ("text", c_uint32)]


@dataclass
class FitArrays:
    """What a fit fills in as it goes. `everyone` networks have one loss and one score for each pass."""

    everyone: int
    losses: array[float]
    validation: array[float]
    scores: array[float]
    seconds: array[float]
    # The networks after the best pass, both empty for a fit that does not end with them.
    best_counts: array[int]
    best_cells: array[float]
    # How many passes have been taken, and how many it took to reach the best one.
    passes: Array[c_uint64] = field(default_factory=c_uint64 * 2)

    def of_pass(self, name: str, number: int) -> array[float]:
        """What the array `name` holds for one pass."""
        return getattr(self, name)[number * self.everyone:(number + 1) * self.everyone]


if TYPE_CHECKING:
    # The pass, the stage, and the values that `Observation.watch` reads and fills in.
    Question = tuple[int, int, _Pointer[c_double]]


@dataclass
class Observation:
    """What comes between the passes of a fit.

    `watch(pass, stage, values)` is called for the stages in `stages`, a sum of BEGINS, SCORES and FINISHED. The
    values are the pass's learning rate or the scores to fill in. It answers ONWARD, ENDED or GIVEN_UP, and must
    not raise. `score` has the library score the networks. The network is kept at `checkpoint`, as the text that
    `text` says: 1 for that of a network, 2 for that of a population. The whole fit is kept at `resume`, where it goes on from what is there. `arrays` is there once the fit has begun.
    """

    watch: Callable[[Unpack[Question]], int] | None = None
    stages: int = 0
    score: HeldOutScore | None = None
    checkpoint: str | os.PathLike[str] | None = None
    resume: str | os.PathLike[str] | None = None
    text: int = 1
    arrays: FitArrays | None = None

    @property
    def scored(self) -> bool:
        """Whether each pass has scores."""
        return self.score is not None or bool(self.stages & SCORES)

    @contextmanager
    def outside(self, lock: Lock | None) -> Iterator[None]:
        """Let what watches the fit use what `lock` guards, which the fit holds at all other times."""
        watch = self.watch
        if lock is None or watch is None:
            yield
            return

        def watched(*question: Unpack[Question]) -> int:
            lock.release()
            try:
                return watch(*question)
            finally:
                lock.acquire()

        self.watch = watched
        try:
            yield
        finally:
            self.watch = watch

    def observer(self) -> Observer:
        """The settings as the library takes them. They hold on to the callback."""
        def called(_: int | None, number: int, stage: int, values: _Pointer[c_double], count: int) -> int:
            return self.watch(number, stage, values)  # type: ignore[misc]  # it has `stages`, for which `watch` answers

        kept, floor, hold, measure = (0, 0.0, 1, 0) if self.score is None else self.score.settings()
        return Observer(watch=_WATCH(called) if self.stages else _WATCH(), network_path=_name(self.checkpoint),
                        fit_path=_name(self.resume), floor=floor, kept=kept, hold=hold, stages=self.stages,
                        measure=measure, resumed=self.resume is not None and os.path.exists(self.resume), text=self.text)

    def examination(self) -> tuple[array[float], Array[c_int64], Array[c_double]]:
        """The frames that the networks are scored on, and the labels and the answers of their rows."""
        if self.score is None:
            return array("f"), (c_int64 * 0)(), (c_double * 0)()
        return self.score.examination()


def _name(path: str | os.PathLike[str] | None) -> bytes | None:
    return None if path is None else os.fsencode(path)
