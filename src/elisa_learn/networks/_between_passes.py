"""What `fit` lets a program do between the passes that the library takes: schedules, scores, lines and callbacks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

from .._held_out_score import HeldOutScore
from .._schedules import foreseeable, self_contained
from .._history import FitHistory
from .._live import as_view
from ._observed_fit import (
    BEGINS,
    ENDED,
    FINISHED,
    GIVEN_UP,
    ONWARD,
    SCORES,
    Observation,
)

if TYPE_CHECKING:
    import os
    from collections.abc import Callable, Sequence
    from ctypes import _Pointer, c_double

    from .._types import Checkpoint, Floats
    from ._learner_fit import LearnerFit
    from ._native_fit import LibraryFit
    from ._observed_fit import FitArrays

    Answer = TypeVar("Answer")


def held_out(packed: Callable[[], tuple[Floats, Floats]]) -> tuple[tuple[Floats, Floats], Callable[[], None]]:
    """The held-out inputs and targets that `packed` gives, and a function that reads them again into the same memory."""
    kept = packed()

    def read_again() -> None:
        for room, now in zip(kept, packed()):
            if len(room) != len(now):
                raise ValueError("validation data must keep their number of frames while a fit goes on")
            if not (view := as_view(room)).readonly:
                view[:] = as_view(now)

    return kept, read_again


@dataclass
class BetweenPasses:
    """The parts of a fit that are the caller's own.

    `scores(score)` gives one number per network, `mean` the number that a schedule hears for a pass's losses, and
    `line` and `report` write a pass out where the fit is `verbose`. The networks are brought up to date before
    any code of the caller's runs, and whatever it changes in them is what the next pass starts from.
    """

    epochs: int
    schedule: Callable[[int], float] | None
    callback: Callable[[int, Any], object] | None
    score: Callable[[Any], Any] | HeldOutScore | None
    checkpoint: str | os.PathLike[str] | None
    resume: str | os.PathLike[str] | None
    verbose: bool
    scores: Callable[[Any], Sequence[float]]
    mean: Callable[[Any], float]
    line: Callable[[int, int, FitHistory], str]
    report: Callable[[str], None]
    # Whether the callback gave the networks other parts than the library was told of, so that Python has to go on,
    # and whether it also asked for the end.
    handed_over: bool = False
    ended: bool = False
    # Reads the held-out frames again, which the caller's code may have changed.
    read_again: Callable[[], None] | None = None

    def __post_init__(self) -> None:
        self._asks = self.schedule is not None and not foreseeable(self.schedule)
        self._foreign = self.schedule is not None and self._asks and not self_contained(self.schedule)
        self._observe = getattr(self.schedule, "observe", None)
        self._begun = False

    @property
    def idle(self) -> bool:
        """Whether nothing comes between the passes."""
        return not self._stages and self.score is None and self.checkpoint is None and self.resume is None

    @property
    def _stages(self) -> int:
        after = self.callback is not None or self._observe is not None or self.verbose
        return (BEGINS * self._asks + FINISHED * after
                + SCORES * (self.score is not None and not isinstance(self.score, HeldOutScore)))

    def observation(self, fit: LibraryFit) -> Observation | None:
        """What the library is to do and to ask between the passes of `fit`."""
        if self.idle:
            return None
        self._fit: LibraryFit | LearnerFit = fit
        self._observation = Observation(self.watched, self._stages,
                                        self.score if isinstance(self.score, HeldOutScore) else None,
                                        self.checkpoint, self.resume, fit.text)
        return self._observation

    def follow(self, fit: LearnerFit, arrays: FitArrays) -> None:
        """Do the same between the passes of networks that train by a method of their own."""
        self._fit, self._observation, self._begun = fit, Observation(arrays=arrays), True

    def best_states(self, history: FitHistory) -> list[Checkpoint] | None:
        """A checkpoint of each network as it was after the best pass, where the fit kept them."""
        return self._fit.best_states(history.best_epoch, self._arrays)  # type: ignore[union-attr]  # the other keeps them itself

    @property
    def _arrays(self) -> FitArrays:
        """What the library has written of the fit, once it has begun."""
        arrays = self._observation.arrays
        assert arrays is not None
        return arrays

    def watched(self, number: int, stage: int, values: _Pointer[c_double]) -> int:
        """Answer what the library asks at a stage."""
        if stage == BEGINS:
            values[0] = self._fit.checked_rate(self._rate(number))  # type: ignore[union-attr]  # the other asks for no rate here
        elif stage == SCORES:
            for place, score in enumerate(self._theirs(self.scores, self.score)):
                values[place] = score
        else:
            return self._finished(number)
        return ONWARD

    def _theirs(self, work: Callable[..., Answer], *arguments: object) -> Answer:
        """Call code of the caller's with the networks up to date, and take over what it changes in them."""
        self._fit.give_back()
        answer = work(*arguments)
        if not self._fit.kept_structure():
            raise RuntimeError("a score or a schedule changed what the network's layers consist of")
        self._lend()
        return answer

    def _lend(self) -> None:
        """Give the library the networks and the held-out frames as the caller's code left them."""
        self._fit.lend()
        if self.read_again is not None:
            self.read_again()

    def _rate(self, number: int) -> float:
        schedule = self.schedule
        assert schedule is not None  # the library asks for a rate where there is a schedule
        if not self._begun:
            self._begun = True
            # A fit that goes on tells the schedule what it would have heard.
            for earlier in range(number):
                schedule(earlier)
                self._heard(earlier)
        return self._theirs(schedule, number) if self._foreign else schedule(number)

    def _heard(self, number: int) -> None:
        if self._observe is not None:
            held_out = self._entry("validation", number)
            self._observe(self.mean(self._entry("losses", number) if held_out is None else held_out))

    def _entry(self, name: str, number: int) -> Any:  # noqa: ANN401 - a float for a network and a tuple for a population
        """A pass's losses or scores as the history holds them, or None where there are none."""
        entries = self._fit.entries(self._arrays.of_pass(name, number), self._arrays.everyone)
        return entries[0] if len(entries) else None

    def _finished(self, number: int) -> int:
        if self._foreign and self._observe is not None:
            self._theirs(self._heard, number)
        else:
            self._heard(number)
        if self.verbose:
            self.report(self.line(number, self.epochs, self._latest(number)))
        if self.callback is None:
            return ONWARD
        self._fit.give_back()
        self.ended = self.callback(number, self._entry("losses", number)) is False
        if not self._fit.kept_structure():
            if self.resume is not None:
                raise RuntimeError("a fit with `resume` cannot change what the network's layers consist of")
            self.handed_over = True
            return GIVEN_UP
        self._lend()
        return ENDED if self.ended else ONWARD

    def _latest(self, number: int) -> FitHistory:
        """A history that ends with this pass, for the line about it."""
        history = FitHistory()
        history.append(self._entry("losses", number))
        history.validation, history.scores = ([] if entry is None else [entry] for entry in (
            self._entry("validation", number), self._entry("scores", number)))
        history.seconds.append(self._arrays.seconds[number])
        return history
