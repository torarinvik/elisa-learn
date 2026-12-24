"""Critics that read the same features and each predict their own rewards, as far ahead as each one's discount says."""

from __future__ import annotations

from array import array
from itertools import accumulate
from math import isfinite
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar

from .._callers import Closed
from .._handles import Handle
from .._library_calls import lend, quick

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


class CriticSet(Closed):
    """A learner's critics, which the library keeps, in the order of their numbers there: its own, "reward", comes first."""

    names: tuple[str, ...]
    streams: tuple[str, ...]
    settings: memoryview[float]
    OWN = "reward"

    def __init__(self, own: Critic, others: Mapping[str, Critic] | None) -> None:
        critics = {self.OWN: own}
        if others:
            if self.OWN in others:
                raise ValueError(f"the learner's own critic is named {self.OWN!r}")
            critics.update((name, Critic(*critic)) for name, critic in others.items())
        settings = array("d")
        for critic in critics.values():
            decay = own.lambda_critic if critic.lambda_critic is None else critic.lambda_critic
            rate = own.learning_rate if critic.learning_rate is None else critic.learning_rate
            assert decay is not None and rate is not None  # as the learner's own critic has both
            settings.extend((unit_interval(critic.gamma, "gamma"), unit_interval(decay, "lambda_critic"),
                             learning_rate(rate, "critic_learning_rate"), self._weight(critic.weight)))
        self._hold(tuple(critics), tuple(critic.stream for critic in critics.values()), settings)

    def _hold(self, names: tuple[str, ...], streams: tuple[str, ...], settings: array[float]) -> None:
        self.names, self.streams = names, streams
        self._critics = Handle("critics", *_texts(names), *_texts(streams), *lend(settings))
        # Each critic's discount, trace decay, learning rate and weight, as a learner starts from them, and its stream's number.
        self.settings, numbers = self._critics.lent("dI")
        self._numbers: dict[str, int] = dict(zip(streams, numbers))

    def __getstate__(self) -> dict[str, Any]:
        return {"names": self.names, "streams": self.streams, "settings": array("d", self.settings)}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._hold(state["names"], state["streams"], state["settings"])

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

    def reweighed(self, kept: memoryview[float], weights: Mapping[str, float]) -> array[float]:
        """The weights of all critics, the named ones changed."""
        changed = array("d", kept)
        for name, weight in weights.items():
            changed[self.position(name)] = self._weight(weight)
        return changed

    def _given(self, reward: Paid, streams: Mapping[str, Paid] | None) -> dict[str, Paid]:
        """What each stream paid, the task's among them."""
        if streams and (self.OWN in streams or not self._numbers.keys() >= streams.keys()):
            raise ValueError("streams must name the reward streams of the learner's other critics")
        return {**(streams or {}), self.OWN: reward}

    def _shared(self, paid: array[float], rows: int) -> array[float]:
        """Every critic's rewards, from those of each stream."""
        rewards = array("d", bytes(8 * rows * len(self)))
        if quick("critics_share_out")(self._critics.number, *lend(paid), *lend(rewards)):
            raise ValueError("reward must be finite")
        return rewards

    def rewards(self, reward: float, streams: Mapping[str, float] | None) -> array[float]:
        """Each critic's reward, from the task's and the named streams'. A stream not given pays nothing."""
        if not streams and len(self.names) == 1 and isfinite(reward):
            return array("d", (reward,))
        return self._shared(self._paid(reward, streams), 1)

    def _paid(self, reward: float, streams: Mapping[str, float] | None) -> array[float]:
        """What each stream paid, by its number."""
        paid = array("d", bytes(8 * len(self._numbers)))
        for stream, value in self._given(reward, streams).items():
            paid[self._numbers[stream]] = value
        return paid

    def packed_rewards(self, rewards: Iterable[float], streams: Mapping[str, Iterable[float]] | None,
                       rows: int) -> array[float]:
        """The rewards of `rows` environments, each row's critics together."""
        paid, count = array("d", bytes(8 * rows * len(self._numbers))), len(self._numbers)
        for stream, column in self._given(rewards, streams).items():
            column = array("d", column)
            if len(column) != rows:
                raise ValueError("each stream must hold one reward per environment")
            paid[self._numbers[stream]::count] = column
        return self._shared(paid, rows)


def _texts(texts: tuple[str, ...]) -> tuple[Any, ...]:
    """Texts for the library: their letters one after the other, and where each ends."""
    letters = [text.encode() for text in texts]
    return *lend(array("B", b"".join(letters))), *lend(array("Q", accumulate(map(len, letters))))


def elapsed_time(value: float) -> float:
    value = float(value)
    if not isfinite(value) or value < 0.0:
        raise ValueError("elapsed must be finite and nonnegative")
    return value
