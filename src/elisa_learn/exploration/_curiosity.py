"""Rewards an agent gives itself."""

from __future__ import annotations

from array import array
from math import nan
from typing import TYPE_CHECKING, TypedDict

from .._layers import _cpu_backend
from ._progress import LearningProgress

if TYPE_CHECKING:
    from collections.abc import Hashable, Sequence

    from .._types import Floats, Lent, LentRecord, Values

_UNSEEN = nan, nan
# What is known of a context before its first visit.
_NEW = 0.0, 0.0, 0.0, 0.0


class _Tracker(TypedDict):
    """How the errors of one context have gone, as the library reads and extends it."""
    track: Lent
    quick: float
    slow: float
    confidence: float


def _tracker(progress: LearningProgress, context: Hashable) -> _Tracker:
    track = progress._tracks.get(context)
    if track is None:
        track = array("d", [0.]) * 5
    quick, slow = progress._rates
    return {"track": track, "quick": quick, "slow": slow, "confidence": progress._confidence}


class IntrinsicReward:
    """What exploring was worth, apart from any reward of the task's.

    The keywords weigh its sources; a source without a weight is off.

    - learning: how fast predictions in this context are getting better.
    - competence: how fast success in it is becoming more common.
    - information: how much less undecided a belief became.
    - novelty: how seldom the context was visited.
    - controllability: how much better an outcome is predicted by knowing the
      action taken.
    - transfer: how fast other contexts improve while this one is practised.

    reward() returns their weighted sum, `latest` holds each source's share
    of it, and `totals` each one's sum so far. Feed it to a learner as a
    stream of its own, with a critic of its own:

        ActorCritic(..., critics={"curiosity": Critic(0.9, weight=0.5, stream="curiosity")})
        learner.report_reward(reward, next_inputs, streams={"curiosity": curious.reward(room, error=error)})
    """

    SOURCES = ("learning", "competence", "information", "novelty", "controllability", "transfer")

    _EMPTY = dict.fromkeys(SOURCES, 0.)

    def __init__(self, *, progress: LearningProgress | None = None, **weights: float) -> None:
        unknown = [name for name in weights if name not in self.SOURCES]
        if unknown or not weights:
            raise ValueError(f"weigh some of the sources {', '.join(self.SOURCES)}")
        self.weights = weights
        self.progress: LearningProgress = LearningProgress() if progress is None else progress
        self._failures = LearningProgress()
        # For each context how often it was visited, and by how much knowing the action helped there: how often that was
        # seen, on average, and its variance.
        self._contexts: dict[Hashable, array[float]] = {}
        self.latest: dict[str, float] = {}
        self.totals: dict[str, float] = dict.fromkeys(weights, 0.0)

    def reward(self, context: Hashable = None, *, error: float | None = None, success: float | None = None,
               entropy: tuple[float, float] | None = None, blind_error: float | None = None) -> float:
        """The reward for what was just done in `context`.

        error is how wrong its prediction was, success from zero to one how
        well what was tried went, entropy a pair of how undecided a belief was
        before and after, and blind_error how wrong the prediction was that
        did not know the action.
        """
        known = self._contexts.get(context)
        if known is None:
            known = self._contexts[context] = array("d", _NEW)
        prediction, failures = _tracker(self.progress, context), _tracker(self._failures, context)
        if error is not None:
            self.progress._tracks[context] = prediction["track"]
        if success is not None:
            self._failures._tracks[context] = failures["track"]
        before, after = _UNSEEN if entropy is None else entropy
        weights: LentRecord = self.weights if len(self.weights) == len(self.SOURCES) else self._EMPTY | self.weights
        step: LentRecord = {"error_seen": nan if error is None else error, "success": nan if success is None else success,
                "before": before, "after": after, "blind_error": nan if blind_error is None else blind_error,
                "transfer": self._transfer(context) if weights["transfer"] else 0.0}
        found: LentRecord = _cpu_backend().intrinsic_reward(prediction, failures, known, step, weights)
        self.latest = found if tuple(self.weights) == self.SOURCES else {name: found[name] for name in self.weights}
        for name, value in self.latest.items():
            self.totals[name] += value
        return sum(self.latest.values())

    def reward_into(self, output: Floats, context: Hashable = None, *, errors: Sequence[float] = (),
                    successes: Sequence[float] = (), entropy: tuple[Values, Values] | None = None,
                    blind_errors: Sequence[float] = ()) -> None:
        """Write one intrinsic reward per observation in a single context into a double buffer.

        Supply a double buffer per observed stream and a pair of buffers for
        entropy before and after. Leave absent streams empty.
        """
        errors_seen, successes_seen = len(errors), len(successes)
        before, after = ((), ()) if entropy is None else entropy
        observed: LentRecord = {"errors": errors, "successes": successes, "before": before, "after": after, "blind": blind_errors}
        prediction, failures = _tracker(self.progress, context), _tracker(self._failures, context)
        known = self._contexts.get(context)
        visits, seen, mean, spread = _NEW if known is None else known
        # The kernel overwrites latest at every step. An empty batch leaves Python state untouched.
        complete = len(self.weights) == len(self.SOURCES)
        initial: LentRecord = {"control": {"count": int(seen), "mean": mean, "spread": spread},
                   "latest": self._EMPTY, "totals": self.totals if complete else self._EMPTY | self.totals}
        weights: LentRecord = self.weights if complete else self._EMPTY | self.weights
        transfer = self._transfer(context) if weights["transfer"] else 0.
        result: LentRecord = _cpu_backend().intrinsic_rewards(observed, prediction, failures, int(visits), transfer,
                                                  weights, initial, output)
        if result is None:
            raise ValueError("provide one value per step in each intrinsic reward stream")
        if not len(output):
            return
        if errors_seen:
            self.progress._tracks[context] = prediction["track"]
        if successes_seen:
            self._failures._tracks[context] = failures["track"]
        if known is None:
            known = self._contexts[context] = array("d", _NEW)
        known[0] = visits + len(output)
        if errors_seen and len(blind_errors):
            known[1], known[2], known[3] = result["control"].values()
        latest, totals = result["latest"], result["totals"]
        if tuple(self.weights) == self.SOURCES:
            self.latest = latest
            self.totals.update(totals)
            return
        self.latest = {name: latest[name] for name in self.weights}
        for name in self.weights:
            self.totals[name] = totals[name]

    def _transfer(self, context: Hashable) -> float:
        """How fast the other contexts improve."""
        progress, others = self.progress, array("d")
        for other, track in progress._tracks.items():
            if other != context:
                others.extend(track)
        return _cpu_backend().progress_made_together(others, *progress._rates, progress._confidence) if others else 0.0
