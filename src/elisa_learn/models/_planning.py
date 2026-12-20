"""Planning over what learned world models believe."""

from __future__ import annotations

from array import array
from math import sqrt
from random import Random
from typing import NamedTuple

from .._credit._buffers import native_rows
from .._layers import _cpu_backend
from ..estimation._estimators import MixtureEstimator


class Plan(NamedTuple):
    """What BeliefPlanner.plan() chose: its actions, how good they look, and what each model expects to see."""

    actions: list
    score: float
    expected: list


class BeliefPlanner:
    """Plan with one or several world models, each trusted by how well it has expected what came.

    A plan's score is the reward it is expected to bring, each step's
    discounted by gamma and by the chance that the episode is over; less
    `caution` times how unsure the models are of what it would lead to; plus
    `curiosity` times how much they disagree about it, which is what doing it
    would teach. score(imagined), if given, replaces the reward: it returns a
    number for every plan from a model's Imagined.

    Plans are drawn at random and then, round by round, like the best so far.
    """

    def __init__(self, models, *, gamma=0.95, caution=0.0, curiosity=0.0, score=None, switch=0.0, seed=0):
        self.models = list(models)
        self.belief = MixtureEstimator(self.models, switch=switch)
        self.gamma, self.caution, self.curiosity, self._score = gamma, caution, curiosity, score
        self._random = Random(seed)
        self._discounts = array("d")
        self._empty = array("d")
        # The scoring rule as last passed to Elisa, rebuilt when a setting or the width changes.
        self._rule = ((), None)

    def predict(self, action=None, dt: float = 1.0) -> None:
        """Tell every model what is being done."""
        self.belief.predict(action, dt)

    def correct(self, observation) -> float:
        """Tell every model what was observed, and trust each by how far it expected that."""
        return self.belief.correct(observation)

    def plan(self, steps, *, candidates=64, rounds=3, keep=0.15) -> Plan:
        """The best plan of so many steps that was found."""
        kind = self.models[0].actions
        spread = ([[1.0 / kind.width] * kind.width for _ in range(steps)] if kind.discrete else
                  [([0.0] * kind.width, [1.0] * kind.width) for _ in range(steps)])
        elite, best = max(1, round(candidates * keep)), None
        for turn in range(rounds):
            plans = [[self._draw(kind, spread[step]) for step in range(steps)] for _ in range(candidates)]
            if best is not None:
                plans[0] = best[1]
            scores = self.scores(plans)
            ranked = sorted(zip(scores, plans), key=lambda pair: -pair[0])
            best = ranked[0]
            spread = [self._like(kind, [plan[step] for _, plan in ranked[:elite]]) for step in range(steps)]
        score, actions = best
        expected = [[tuple(row[0]) for row in model.imagine([actions]).observations.tolist()] for model in self.models]
        return Plan(actions, score, expected)

    def scores(self, plans) -> list[float]:
        """How good each plan looks."""
        totals = array("d", [0.0]) * len(plans)
        self.scores_into(plans, totals)
        return totals.tolist()

    def scores_into(self, plans, totals: array) -> None:
        """Score each plan into a reusable double array, in candidate order."""
        count = len(plans)
        if not count or not isinstance(totals, array) or totals.typecode != "d" or len(totals) != count:
            raise ValueError("provide a double array with one score per plan")
        imagined = [model.imagine(plans) for model in self.models]
        frames = imagined[0].observations.shape
        steps, candidates, width = frames
        if candidates != count:
            raise ValueError("each candidate needs a forecast")
        rows, score, values = frames[:2], self._score, self._empty
        forecasts = []
        for model in imagined:
            observations, variances, rewards, ended = model.observations, model.variances, model.rewards, model.ended
            if (observations.shape != frames or variances.shape != frames
                    or rewards.shape != rows or ended.shape != rows):
                raise ValueError("models must agree on forecast dimensions")
            if score is not None:
                values = array("d", score(model))
                if len(values) != count:
                    raise ValueError("score must return one value per plan")
            forecasts.append(dict(observations=native_rows(observations), variances=native_rows(variances),
                                  rewards=native_rows(rewards), ended=native_rows(ended), values=values))
        if len(self._discounts) != steps:
            self._discounts = array("d", [0.0]) * steps
        settings = (self.gamma, self.caution, self.curiosity, width)
        known, rule = self._rule
        if known != settings:
            rule = dict(gamma=settings[0], caution=settings[1], curiosity=settings[2], width=width)
            self._rule = settings, rule
        if not _cpu_backend().plan_scores(forecasts, self.belief._trust, rule, self._discounts, totals):
            raise ValueError("forecast dimensions do not match the plans")

    def _draw(self, kind, spread):
        if kind.discrete:
            return self._random.choices(range(kind.width), spread)[0]
        return [self._random.gauss(mean, deviation) for mean, deviation in zip(*spread)]

    @staticmethod
    def _like(kind, chosen):
        """How to draw more actions like the chosen ones, without giving up on any."""
        if kind.discrete:
            share = 0.9 / len(chosen)
            return [0.1 / kind.width + share * chosen.count(action) for action in range(kind.width)]
        means = [sum(column) / len(chosen) for column in zip(*chosen)]
        return means, [sqrt(sum((value - mean) ** 2 for value in column) / len(chosen)) + 0.05
                       for column, mean in zip(zip(*chosen), means)]
