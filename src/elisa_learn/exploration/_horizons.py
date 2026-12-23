"""Choosing how far ahead to look."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._bandits import Bandit, ThompsonSampling, Tuner

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .._reward._actor_critic import ActorCritic
    from ._bandits import Decision


class HorizonChooser:
    """Learn which of a learner's critics should teach its policy now.

    The critics look ahead by different discounts. Whichever teaches, every
    choice is scored by the same return, discounted by `gamma`, so learning
    to look less far ahead can never pass for doing better. Call begin() at
    the start of an episode, reward() for each reward, and end() at its end.
    """

    def __init__(self, learner: ActorCritic, names: Iterable[str] | None = None, *, gamma: float = 0.99,
                 bandit: Bandit | None = None) -> None:
        self._learner, self._gamma = learner, gamma
        self.names: tuple[str, ...] = tuple(learner.critic_mix if names is None else names)
        unknown = [name for name in self.names if name not in learner.critic_mix]
        if not self.names or unknown:
            raise ValueError("names must be some of the learner's critics")
        bandit = ThompsonSampling(len(self.names), discount=0.98) if bandit is None else bandit
        self.tuner: Tuner[str, dict[str, float]] = Tuner(
            {name: {other: float(other == name) for other in self.names} for name in self.names}, bandit)
        self._decision: Decision[str, dict[str, float]] | None = None

    def begin(self) -> str:
        """Choose a critic for the next episode and return its name."""
        if self._decision is not None:
            raise RuntimeError("end() the current episode before beginning another")
        decision = self.tuner.decide()
        self._learner.set_critic_mix(decision.settings)
        self._decision = decision
        self._total, self._scale = 0.0, 1.0
        return decision.name

    def reward(self, reward: float, *, elapsed: float = 1.0) -> None:
        if self._decision is None:
            raise RuntimeError("begin() an episode before its rewards")
        self._total += self._scale * reward
        self._scale *= self._gamma ** elapsed

    def end(self) -> float:
        """Score the choice by the episode's return, and return that."""
        if self._decision is None:
            raise RuntimeError("begin() an episode before ending it")
        decision, self._decision = self._decision, None
        total = self._total
        decision.report(total)
        return total
