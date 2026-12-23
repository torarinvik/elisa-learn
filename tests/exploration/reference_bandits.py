"""The rules of the native bandits, written out in Python to compare them with."""

from __future__ import annotations

from array import array
from collections.abc import Callable, Sequence
from functools import partial
from math import inf, log, sqrt
from random import Random


class Reference:
    """Chooses and learns as UCB, ThompsonSampling and LinearBandit do, from the same random numbers.

    `kind` is "ucb", "thompson" or "linear".
    """

    def __init__(self, kind: str, arms: int, *, features: int = 0, confidence: float = 2.0, noise: float = 1.0,
                 prior: float = 1.0, drift: float = 0.0, discount: float = 1.0, cost_limit: float | None = None,
                 seed: int = 0) -> None:
        self.kind, self.arms, self.confidence, self.drift = kind, arms, confidence, drift
        self.discount, self.cost_limit = discount, cost_limit
        self.counts, self.sums, self.squares, self.costs = ([0.0] * arms for _ in range(4))
        random = Random(seed)
        self.pick: Callable[[list[int]], int] = random.choice
        self.normal: Callable[[], float] = partial(random.gauss, 0.0, 1.0)
        self.noise = noise
        self.lines = [{"mean": array("d", bytes(8 * features)),
                       "covariance": array("d", (prior * (row == column) for row in range(features)
                                                 for column in range(features)))} for _ in range(arms)]

    def choose(self, context: Sequence[float] = (), allowed: Sequence[int] | None = None) -> int:
        options = self.affordable(list(range(self.arms) if allowed is None else allowed))
        untried = [arm for arm in options if not self.counts[arm]]
        if untried and self.kind != "linear":
            return self.pick(untried)
        scores = [self.score(arm, context) for arm in options]
        return self.pick([arm for arm, score in zip(options, scores) if score == max(scores)])

    def learn(self, arm: int, reward: float, *, cost: float = 0.0, context: Sequence[float] = ()) -> None:
        for values in (self.counts, self.sums, self.squares, self.costs):
            values[:] = [value * self.discount for value in values]
        self.counts[arm] += 1.0
        self.sums[arm] += reward
        self.squares[arm] += reward * reward
        self.costs[arm] += cost
        if self.kind == "linear":
            row, line = array("d", context), self.lines[arm]
            for other in self.lines:
                for place in range(0, len(row) ** 2, len(row) + 1):
                    other["covariance"][place] += self.drift
            self.correct(line["mean"], line["covariance"], row, reward - sum(map(float.__mul__, line["mean"], row)))

    def correct(self, mean: array[float], covariance: array[float], row: array[float], missed: float) -> None:
        """Kalman's correction by one reading."""
        size = len(row)
        moved = [sum(covariance[place * size + other] * row[other] for other in range(size)) for place in range(size)]
        spread = sum(map(float.__mul__, moved, row)) + self.noise
        for place in range(size):
            mean[place] += moved[place] * missed / spread
        covariance[:] = array("d", (covariance[place * size + other] - moved[place] * moved[other] / spread
                                    for place in range(size) for other in range(size)))

    def affordable(self, options: list[int]) -> list[int]:
        limit = self.cost_limit
        if limit is None:
            return options
        growth = log(max(2.0, sum(self.counts)))
        least = {arm: self.costs[arm] / count - abs(limit) * sqrt(0.5 * growth / count) if count else -inf
                 for arm, count in enumerate(self.counts)}
        return [arm for arm in options if least[arm] <= limit] or [min(options, key=least.__getitem__)]

    def score(self, arm: int, context: Sequence[float]) -> float:
        if self.kind == "linear":
            line, size = self.lines[arm], len(context)
            doubt = sum(own * other * line["covariance"][row * size + column]
                        for row, own in enumerate(context) for column, other in enumerate(context))
            return sum(map(float.__mul__, line["mean"], context)) + self.confidence * sqrt(max(doubt, 0.0))
        total = sum(self.counts)
        spread = sum(square - added * added / count for square, added, count
                     in zip(self.squares, self.sums, self.counts) if count)
        noise = sqrt(max(spread, 0.0) / max(1.0, total - sum(1 for count in self.counts if count))) or 1e-3
        mean = self.sums[arm] / self.counts[arm]
        if self.kind == "ucb":
            return mean + self.confidence * noise * sqrt(log(max(2.0, total)) / self.counts[arm])
        return mean + self.normal() * (noise / sqrt(self.counts[arm]))
