"""Critics that read the same features and each predict their own rewards, as far ahead as each one's discount says."""

from __future__ import annotations

from array import array
from collections.abc import Mapping
from math import isfinite
from typing import NamedTuple


def unit_interval(value, name):
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return value


def learning_rate(value, name):
    value = float(value)
    if not isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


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
    """A learner's critics in the order the native buffers keep them: its own, named "reward", and then the others."""

    OWN = "reward"

    def __init__(self, own: Critic, others: Mapping[str, Critic] | None):
        others = {} if others is None else {name: Critic(*critic) for name, critic in others.items()}
        if self.OWN in others:
            raise ValueError(f"the learner's own critic is named {self.OWN!r}")
        critics = {self.OWN: own, **others}
        self.names = tuple(critics)
        self.streams = tuple(critic.stream for critic in critics.values())
        self._known_streams = frozenset(self.streams)
        self.settings = {
            "gamma": array("d", (unit_interval(critic.gamma, "gamma") for critic in critics.values())),
            "critic_lambda": array("d", (unit_interval(own.lambda_critic if critic.lambda_critic is None
                                                       else critic.lambda_critic, "lambda_critic")
                                         for critic in critics.values())),
            "critic_rate": array("d", (learning_rate(own.learning_rate if critic.learning_rate is None
                                                     else critic.learning_rate, "critic_learning_rate")
                                       for critic in critics.values())),
            "critic_weight": array("d", (self._weight(critic.weight) for critic in critics.values()))}

    def __len__(self):
        return len(self.names)

    @property
    def is_single(self):
        return len(self.names) == 1

    @staticmethod
    def _weight(value):
        value = float(value)
        if not isfinite(value):
            raise ValueError("a critic's weight must be finite")
        return value

    def position(self, name):
        try:
            return self.names.index(name)
        except ValueError:
            raise ValueError(f"unknown critic {name!r}; choose one of {', '.join(self.names)}") from None

    def weights(self):
        return dict(zip(self.names, self.settings["critic_weight"]))

    def set_weights(self, weights):
        changed = [(self.position(name), self._weight(weight)) for name, weight in weights.items()]
        for position, weight in changed:
            self.settings["critic_weight"][position] = weight

    def rewards(self, reward, streams):
        """Each critic's reward, from the task's and the named streams'. A stream not given pays nothing."""
        values = {name: float(value) for name, value in (streams or {}).items()}
        if self.OWN in values or not self._known_streams >= values.keys():
            raise ValueError("streams must name the reward streams of the learner's other critics")
        values[self.OWN] = float(reward)
        rewards = array("d", (values.get(stream, 0.0) for stream in self.streams))
        if not all(map(isfinite, rewards)):
            raise ValueError("reward must be finite")
        return rewards

    def packed_rewards(self, rewards, streams, rows):
        """The rewards of `rows` environments, each row's critics together."""
        values = dict(streams or {})
        if self.OWN in values or not self._known_streams >= values.keys():
            raise ValueError("streams must name the reward streams of the learner's other critics")
        values[self.OWN] = rewards
        packed = array("d", bytes(8 * rows * len(self)))
        columns = {name: array("d", column) for name, column in values.items()}
        if any(len(column) != rows for column in columns.values()):
            raise ValueError("each stream must hold one reward per environment")
        for position, stream in enumerate(self.streams):
            if stream in columns:
                packed[position::len(self)] = columns[stream]
        return packed


def elapsed_time(value):
    value = float(value)
    if not isfinite(value) or value < 0.0:
        raise ValueError("elapsed must be finite and nonnegative")
    return value
