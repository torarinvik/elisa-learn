"""Choosing among a few options by how they have turned out."""

from __future__ import annotations

from array import array
from collections.abc import Mapping
from math import inf, log, sqrt
from random import Random

from .._layers import _cpu_backend


class Bandit:
    """Chooses one of `arms` options again and again, and learns from what each brought.

    discount below one forgets old results, for options that change. With
    cost_limit, only options whose cost may well be within it are chosen, or
    the cheapest where none may.
    """

    def __init__(self, arms: int, *, discount: float = 1.0, cost_limit: float | None = None, seed: int = 0):
        if arms < 1 or not 0.0 < discount <= 1.0:
            raise ValueError("a bandit needs arms, and a discount in (0, 1]")
        self.arms, self._discount, self._cost_limit = int(arms), discount, cost_limit
        self._random = Random(seed)
        self.counts, self._sums = [0.0] * arms, array("d", [0.0]) * arms
        self._squares, self._costs = array("d", [0.0]) * arms, array("d", [0.0]) * arms

    def choose(self, context=None, *, available=None) -> int:
        """The option to take now, among the available ones."""
        allowed = list(range(self.arms) if available is None else available)
        if not allowed:
            raise ValueError("there must be an option to choose")
        allowed = self._affordable(allowed)
        untried = [arm for arm in allowed if not self.counts[arm]]
        if untried:
            return self._random.choice(untried)
        scores = [self._score(arm, context) for arm in allowed]
        best = max(scores)
        return self._random.choice([arm for arm, score in zip(allowed, scores) if score == best])

    def learn(self, arm: int, reward: float, *, cost: float = 0.0, context=None) -> None:
        """Take in what an option brought."""
        if self._discount < 1.0:
            for values in (self.counts, self._sums, self._squares, self._costs):
                for index in range(self.arms):
                    values[index] *= self._discount
        self.counts[arm] += 1.0
        self._sums[arm] += reward
        self._squares[arm] += reward * reward
        self._costs[arm] += cost

    def _run_into(self, kernel, parameter, rewards, draws, choices, costs, available):
        if not hasattr(self, "_batch"):
            self._batch = dict(counts=array("d"), sums=self._sums, squares=self._squares, costs=self._costs)
            self._ties = array("I", [0]) * self.arms
        state = self._batch
        counts = state["counts"]
        del counts[:]
        counts.extend(self.counts)
        trials = dict(rewards=rewards, draws=draws, costs=costs, available=available,
                      discount=self._discount, limit=inf if self._cost_limit is None else self._cost_limit)
        try:
            if not kernel(state, trials, self._ties, choices, parameter):
                raise ValueError("check bandit batch dimensions, finite inputs, available arms and draws in [0, 1)")
        finally:
            self.counts[:] = counts

    def decision_context(self, context):
        """Keep the context for delayed feedback. Override for mutable inputs."""
        return context

    def mean(self, arm: int) -> float:
        """What an option has brought on average, or zero before its first try."""
        return self._sums[arm] / self.counts[arm] if self.counts[arm] else 0.0

    def best(self) -> int:
        """The option that has brought the most on average."""
        return max(range(self.arms), key=lambda arm: self.mean(arm) if self.counts[arm] else -inf)

    def _score(self, arm, context):
        raise NotImplementedError

    def _affordable(self, allowed):
        if self._cost_limit is None:
            return allowed
        total = max(2.0, sum(self.counts))

        def least(arm):
            count = self.counts[arm]
            return self._costs[arm] / count - abs(self._cost_limit) * sqrt(0.5 * log(total) / count) if count else -inf

        within = [arm for arm in allowed if least(arm) <= self._cost_limit]
        return within or [min(allowed, key=least)]

    def _noise(self):
        """How much one option's results vary, over all of them."""
        total = sum(self.counts)
        spread = sum(square - added * added / count for square, added, count in
                     zip(self._squares, self._sums, self.counts) if count)
        return sqrt(max(spread, 0.0) / max(1.0, total - sum(1 for count in self.counts if count))) or 1e-3


class UCB(Bandit):
    """Takes each option for as good as it may well be: its average, and more the less it was tried."""

    def __init__(self, arms: int, *, confidence: float = 2.0, **options):
        super().__init__(arms, **options)
        self._confidence = confidence

    def run_into(self, rewards, draws, choices, *, costs=(), available=b"") -> None:
        """Play rows of rewards in Elisa with a uniform tie draw per step."""
        self._run_into(_cpu_backend().ucb_batch, self._confidence, rewards, draws, choices, costs, available)

    def _score(self, arm, context):
        total = max(2.0, sum(self.counts))
        return self.mean(arm) + self._confidence * self._noise() * sqrt(log(total) / self.counts[arm])


class ThompsonSampling(Bandit):
    """Draws how good each option is from what is known of it, and takes the best draw."""

    def run_into(self, rewards, draws, choices, *, samples, costs=(), available=b"") -> None:
        """Play rows in Elisa with independent standard normal samples per arm and step."""
        self._run_into(_cpu_backend().thompson_batch, samples, rewards, draws, choices, costs, available)

    def _score(self, arm, context):
        return self._random.gauss(self.mean(arm), self._noise() / sqrt(self.counts[arm]))


class LinearBandit(Bandit):
    """Chooses by context: each option's results are expected to follow `features` numbers in a straight line.

    confidence is how many standard deviations of doubt count for an option.
    Where options change, doubt about them grows by `drift` at each result.
    """

    def __init__(self, arms: int, features: int, *, confidence: float = 1.0, noise: float = 1.0, prior: float = 1.0,
                 drift: float = 0.0, **options):
        super().__init__(arms, **options)
        size = features
        self._confidence, self._noise_variance, self._drift = confidence, array("d", [noise]), drift
        self._lines = [dict(mean=array("d", bytes(8 * size)),
                            covariance=array("d", (prior * (row == column) for row in range(size)
                                                   for column in range(size)))) for _ in range(arms)]

    def decision_context(self, context):
        return array("d", context)

    def _check_context(self, context):
        if len(context) != len(self._lines[0]["mean"]):
            raise ValueError("a context has as many numbers as the bandit has features")

    def choose(self, context=None, *, available=None) -> int:
        self._check_context(context)
        allowed = self._affordable(list(range(self.arms) if available is None else available))
        scores = [self._score(arm, context) for arm in allowed]
        best = max(scores)
        return self._random.choice([arm for arm, score in zip(allowed, scores) if score == best])

    def _score(self, arm, context):
        line, size = self._lines[arm], len(context)
        mean = sum(map(float.__mul__, line["mean"], map(float, context)))
        doubt = sum(own * other * line["covariance"][row * size + column]
                    for row, own in enumerate(context) for column, other in enumerate(context))
        return mean + self._confidence * sqrt(max(doubt, 0.0))

    def learn(self, arm: int, reward: float, *, cost: float = 0.0, context=None) -> None:
        row = context if isinstance(context, array) and context.typecode == "d" else array("d", context)
        self._check_context(row)
        line = self._lines[arm]
        super().learn(arm, reward, cost=cost)
        if self._drift:
            for own in self._lines:
                for place in range(len(row)):
                    own["covariance"][place * (len(row) + 1)] += self._drift
        miss = array("d", [reward - sum(map(float.__mul__, line["mean"], row))])
        _cpu_backend().kalman_correct(line, miss, row, self._noise_variance)


class Decision:
    """A tuner's option and the policy that should receive its feedback."""

    __slots__ = ("name", "settings", "_policy", "_arm", "_context")

    def __init__(self, name, settings, policy, arm, context):
        self.name, self.settings = name, settings
        self._policy, self._arm, self._context = policy, arm, context

    def report(self, score: float, *, cost: float = 0.0) -> None:
        """Credit this choice once, even if a different policy is now active."""
        policy = self._policy
        if policy is None:
            raise RuntimeError("this decision has already received feedback")
        self._policy = None
        policy.learn(self._arm, score, cost=cost, context=self._context)


class Tuner:
    """Finds settings that work, such as learning rates, optimizers or time constants.

    options names each choice and holds its settings. choose() picks one, and
    report() says how well it did, by a score that does not depend on the
    settings themselves.
    """

    def __init__(self, options: Mapping, bandit: Bandit | None = None):
        self.options = dict(options)
        self._names = tuple(self.options)
        self.bandit = ThompsonSampling(len(self._names)) if bandit is None else bandit
        if self.bandit.arms != len(self._names):
            raise ValueError("the bandit must have an arm for each option")
        self._chosen = None

    def decide(self, context=None) -> Decision:
        """Choose independently of the latest choose/report pair."""
        policy = self.bandit
        if policy.arms != len(self._names):
            raise ValueError("the bandit must have an arm for each option")
        context = policy.decision_context(context)
        arm = policy.choose(context)
        name = self._names[arm]
        return Decision(name, self.options[name], policy, arm, context)

    def choose(self, context=None):
        """The name and settings to use now."""
        self._chosen = self.decide(context)
        return self._chosen.name, self._chosen.settings

    def report(self, score: float, *, cost: float = 0.0) -> None:
        """Say how well the latest choice did."""
        if self._chosen is None:
            raise RuntimeError("choose() before reporting a score")
        decision, self._chosen = self._chosen, None
        decision.report(score, cost=cost)

    @property
    def best(self):
        """The name of the option that has done best on average."""
        return self._names[self.bandit.best()]
