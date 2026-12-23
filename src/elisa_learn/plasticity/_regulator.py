"""How freely to learn, from how learning goes."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING

from .._credit._buffers import flat
from .._handles import Handle, done
from .._library_calls import choice, lend, measuring, quick, real, whole
from ..exploration._progress import SETTLE, LearningProgress

if TYPE_CHECKING:
    from collections.abc import Hashable, Sequence

    from typing_extensions import Buffer

    from .._types import Numbers
    from ..exploration._progress import Verdict


class PlasticityRegulator:
    """Learn freely what is getting better, preserve what is known, and be wary of the rest.

    observe() takes the errors of a context, such as a task, and returns the
    share of a step to take there: all of it while errors fall or too little
    was seen to tell, `preserve` once they are as low as `low`, and `doubt`
    where they are higher but stay, as with noise or for want of capacity. The
    share goes a part `speed` of the way there each time.
    """

    def __init__(self, *, low: float, preserve: float = 0.05, doubt: float = 0.3, speed: float = 0.2,
                 progress: LearningProgress | None = None) -> None:
        try:
            self._handle = Handle("regulator", real(low), real(preserve), real(doubt), real(speed), whole(SETTLE))
        except ValueError as error:
            raise ValueError("preserve and doubt must be in [0, 1] and speed in (0, 1]") from error
        self.progress: LearningProgress = LearningProgress() if progress is None else progress
        self._low = low

    def observe(self, errors: float | Numbers, key: Hashable = None) -> float:
        """Take in the errors of one lesson, made before learning from it, and return the share of a step to take."""
        values = array("f", [errors]) if isinstance(errors, (int, float)) else flat(errors)
        share, progress = array("d", (0.0,)), self.progress
        done(quick("regulator_lesson")(self._handle.number, progress._handle.number, progress._context(key),
                                       *lend(values), *lend(share)))
        return share[0]

    def observe_into(self, errors: Numbers, shares: Buffer, key: Hashable = None) -> None:
        """Record the learning share after each error in a contiguous double buffer."""
        values, output = flat(errors, "errors"), memoryview(shares)
        if output.format != "d" or output.readonly or not output.c_contiguous or output.ndim != 1:
            raise ValueError("provide a writable contiguous double buffer")
        if len(output) != len(values):
            raise ValueError("provide one share per error")
        progress = self.progress
        done(quick("regulator_observe")(self._handle.number, progress._handle.number, progress._context(key),
                                        *lend(values), *lend(output)))

    def verdict(self, key: Hashable = None) -> Verdict:
        """ "learn", "preserve" or "doubt", as LearningProgress.verdict() says."""
        return self.progress.verdict(key, low=self._low)

    def share(self, key: Hashable = None) -> float:
        """The share of a step to take in a context now."""
        progress = self.progress
        return measuring("regulator_share")(self._handle.number, progress._handle.number, progress._context(key))


class ShareDecision:
    """A share that was chosen, in `settings`, which waits for its score."""

    __slots__ = ("settings", "_chooser", "_option", "_situation")

    def __init__(self, chooser: Handle, option: int, chosen: array[float]) -> None:
        self.settings: float = chosen[0]
        self._chooser: Handle | None = chooser
        self._option, self._situation = option, chosen[1:]

    def report(self, score: float) -> None:
        """Say once how well this choice turned out."""
        chooser, self._chooser = self._chooser, None
        if chooser is None:
            raise RuntimeError("this decision has already received feedback")
        done(quick("share_chooser_report")(chooser.number, choice(self._option), *lend(self._situation), real(score)))


class LearnedPlasticity:
    """Find out which share of a step to take, for each way that learning can go.

    choose() looks at a context's errors, progress and noise and picks one
    of `shares`. report() then says how well that turned out, by any score
    that does not depend on the share, such as how far errors fell on what
    is being learned less how far they rose on what was known.
    """

    def __init__(self, shares: Sequence[float] = (0.0, 0.1, 0.3, 1.0), *, progress: LearningProgress | None = None,
                 confidence: float = 1.0, seed: int = 0) -> None:
        self.progress: LearningProgress = LearningProgress() if progress is None else progress
        self._handle = Handle("share_chooser", *lend(array("d", shares)), real(confidence), whole(seed))
        self._decision: ShareDecision | None = None

    def decide(self, key: Hashable = None, *, changed: bool = False) -> ShareDecision:
        """Return a share that takes its own score, however late that comes."""
        option, chosen, progress = array("I", [0]), array("d", bytes(40)), self.progress
        done(quick("share_chooser_choose")(self._handle.number, progress._handle.number, progress._context(key),
                                           choice(changed), *lend(option), *lend(chosen)))
        return ShareDecision(self._handle, option[0], chosen)

    def choose(self, key: Hashable = None, *, changed: bool = False) -> float:
        """Choose a share for the next report, given the latest progress and any change."""
        self._decision = self.decide(key, changed=changed)
        return self._decision.settings

    def report(self, score: float) -> None:
        """Say how well the latest choice turned out."""
        if self._decision is None:
            raise RuntimeError("choose() before reporting a score")
        decision, self._decision = self._decision, None
        decision.report(score)
