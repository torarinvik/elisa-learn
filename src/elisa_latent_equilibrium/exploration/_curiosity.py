"""Rewards an agent gives itself."""

from __future__ import annotations

from array import array
from math import sqrt

from .._layers import _cpu_backend
from ._progress import LearningProgress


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

    def __init__(self, *, progress: LearningProgress | None = None, **weights: float):
        unknown = [name for name in weights if name not in self.SOURCES]
        if unknown or not weights:
            raise ValueError(f"weigh some of the sources {', '.join(self.SOURCES)}")
        self.weights = weights
        self.progress = LearningProgress() if progress is None else progress
        self._failures = LearningProgress()
        self._visits: dict = {}
        self._control: dict = {}
        self.latest: dict = {}
        self.totals = dict.fromkeys(weights, 0.0)

    def reward(self, context=None, *, error=None, success=None, entropy=None, blind_error=None) -> float:
        """The reward for what was just done in `context`.

        error is how wrong its prediction was, success from zero to one how
        well what was tried went, entropy a pair of how undecided a belief was
        before and after, and blind_error how wrong the prediction was that
        did not know the action.
        """
        self._visits[context] = self._visits.get(context, 0) + 1
        if error is not None:
            self.progress.observe(float(error), context)
        if success is not None:
            self._failures.observe(1.0 - float(success), context)
        if error is not None and blind_error is not None:
            self._follow_control(context, float(blind_error) - float(error))
        found = {
            "learning": lambda: self.progress.progress(context),
            "competence": lambda: self._failures.progress(context),
            "information": lambda: 0.0 if entropy is None else entropy[0] - entropy[1],
            "novelty": lambda: 1.0 / sqrt(self._visits[context]),
            "controllability": lambda: self._controllability(context),
            "transfer": lambda: sum(self.progress.progress(other) for other in self.progress if other != context),
        }
        self.latest = {name: weight * found[name]() for name, weight in self.weights.items()}
        for name, value in self.latest.items():
            self.totals[name] += value
        return sum(self.latest.values())

    def reward_into(self, output, context=None, *, errors=(), successes=(), entropy=None, blind_errors=()):
        """Write one intrinsic reward per observation in a single context into a double buffer.

        Supply a double buffer per observed stream and a pair of buffers for
        entropy before and after. Leave absent streams empty.
        """
        def tracker(progress):
            track = progress._tracks.get(context)
            if track is None:
                track = array("d", [0.]) * 5
            quick, slow = progress._rates
            return dict(track=track, quick=quick, slow=slow, confidence=progress._confidence)

        def parts(values):
            return {name: values.get(name, 0.) for name in self.SOURCES}

        has_errors, has_successes, has_blind = len(errors), len(successes), len(blind_errors)
        before, after = ((), ()) if entropy is None else entropy
        observed = dict(errors=errors, successes=successes, before=before, after=after, blind=blind_errors)
        prediction, failures = tracker(self.progress), tracker(self._failures)
        count, mean, spread = self._control.get(context, (0, 0., 0.))
        initial = dict(control=dict(count=count, mean=mean, spread=spread),
                       latest=parts(self.latest), totals=parts(self.totals))
        visits = self._visits.get(context, 0)
        transfer = 0.
        if self.weights.get("transfer"):
            transfer = sum(self.progress.progress(other) for other in self.progress if other != context)
        result = _cpu_backend().intrinsic_rewards(observed, prediction, failures, visits, transfer,
                                                  parts(self.weights), initial, output)
        if result is None:
            raise ValueError("provide one value per step in each intrinsic reward stream")
        if not len(output):
            return
        if has_errors:
            self.progress._tracks[context] = prediction["track"]
            if has_blind:
                control = result["control"]
                self._control[context] = control["count"], control["mean"], control["spread"]
        if has_successes:
            self._failures._tracks[context] = failures["track"]
        self._visits[context] = visits + len(output)
        self.latest = {name: result["latest"][name] for name in self.weights}
        self.totals.update((name, result["totals"][name]) for name in self.weights)

    def _follow_control(self, context, gain):
        count, mean, spread = self._control.get(context, (0, 0.0, 0.0))
        share = max(0.02, 1.0 / (count + 1))
        away = gain - mean
        self._control[context] = count + 1, mean + share * away, (1.0 - share) * (spread + share * away * away)

    def _controllability(self, context):
        """The least that knowing the action can be said to help, given how much that varies."""
        count, mean, spread = self._control.get(context, (0, 0.0, 0.0))
        return max(0.0, mean - 2.5 * sqrt(spread * max(0.02, 1.0 / count))) if count > 1 else 0.0
