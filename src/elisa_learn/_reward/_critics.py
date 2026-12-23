"""Critics that read the same features and each predict their own rewards, as far ahead as each one's discount says."""

from __future__ import annotations

from array import array
from math import isfinite
from typing import TYPE_CHECKING, NamedTuple, TypeVar

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping


def unit_interval(value: float, name: str) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return value


def learning_rate(value: float, name: str) -> float:
    value = float(value)
    if not isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


if TYPE_CHECKING:
    Paid = TypeVar("Paid")


class Critic(NamedTuple):
    """One more critic beside a learner's own.

    gamma says how far ahead it looks, and weight how much its TD error
    counts in what teaches the policy; a critic of weight zero only
    watches. stream names the rewards it adds up: "reward" is the task's,
    and any other name is a stream of its own, such as curiosity. The
    learning rate and trace decay are the learner's own critic's where None.
    """

    gamma: float
    weight: float = 0.0
    stream: str = "reward"
    learning_rate: float | None = None
    lambda_critic: float | None = None


class CriticSet:
    """The names and streams of a learner's critics, in the order the library keeps them: its own, "reward", comes first."""

    OWN = "reward"

    def __init__(self, own: Critic, others: Mapping[str, Critic] | None) -> None:
        critics = {self.OWN: own}
        if others:
            if self.OWN in others:
                raise ValueError(f"the learner's own critic is named {self.OWN!r}")
            critics.update((name, Critic(*critic)) for name, critic in others.items())
        self.names = tuple(critics)
        self.streams = tuple(critic.stream for critic in critics.values())
        self._known_streams = frozenset(self.streams)
        # Each critic's discount, trace decay, learning rate and weight, as the library starts from them.
        self.settings = array("d")
        for critic in critics.values():
            decay = own.lambda_critic if critic.lambda_critic is None else critic.lambda_critic
            rate = own.learning_rate if critic.learning_rate is None else critic.learning_rate
            assert decay is not None and rate is not None  # as the learner's own critic has both
            self.settings.extend((unit_interval(critic.gamma, "gamma"), unit_interval(decay, "lambda_critic"),
                                  learning_rate(rate, "critic_learning_rate"), self._weight(critic.weight)))

    def __len__(self) -> int:
        return len(self.names)

    @staticmethod
    def _weight(value: float) -> float:
        value = float(value)
        if not isfinite(value):
            raise ValueError("a critic's weight must be finite")
        return value

    def position(self, name: str) -> int:
        try:
            return self.names.index(name)
        except ValueError:
            raise ValueError(f"unknown critic {name!r}; choose one of {', '.join(self.names)}") from None

    def set_weights(self, kept: memoryview[float], weights: Mapping[str, float]) -> None:
        """Change the named critics' weights where the library keeps them all, unless one is refused."""
        changed: list[float] = kept.tolist()  # type: ignore[assignment]  # typeshed knows views of integers alone
        for name, weight in weights.items():
            changed[self.position(name)] = self._weight(weight)
        kept[:] = array("d", changed)

    def _given(self, reward: Paid, streams: Mapping[str, Paid] | None) -> dict[str, Paid]:
        """What each stream paid, the task's among them."""
        if streams and (self.OWN in streams or not self._known_streams >= streams.keys()):
            raise ValueError("streams must name the reward streams of the learner's other critics")
        return {**(streams or {}), self.OWN: reward}

    def rewards(self, reward: float, streams: Mapping[str, float] | None) -> array[float]:
        """Each critic's reward, from the task's and the named streams'. A stream not given pays nothing."""
        if len(self.names) == 1 and not streams:
            paid = array("d", (reward,))
        else:
            given = self._given(reward, streams)
            paid = array("d", [given.get(stream, 0.0) for stream in self.streams])
        # Refused here, before a network that Python runs has seen what followed.
        if not all(map(isfinite, paid)):
            raise ValueError("reward must be finite")
        return paid

    def packed_rewards(self, rewards: Iterable[float], streams: Mapping[str, Iterable[float]] | None,
                       rows: int) -> array[float]:
        """The rewards of `rows` environments, each row's critics together."""
        packed = array("d", bytes(8 * rows * len(self)))
        for stream, column in self._given(rewards, streams).items():
            column = array("d", column)
            if len(column) != rows:
                raise ValueError("each stream must hold one reward per environment")
            for position, name in enumerate(self.streams):
                if name == stream:
                    packed[position::len(self)] = column
        return packed


def elapsed_time(value: float) -> float:
    value = float(value)
    if not isfinite(value) or value < 0.0:
        raise ValueError("elapsed must be finite and nonnegative")
    return value
