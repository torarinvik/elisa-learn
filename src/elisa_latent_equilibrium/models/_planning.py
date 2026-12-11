"""Planning over what learned world models believe."""

from __future__ import annotations

from math import sqrt
from random import Random
from typing import NamedTuple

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
        imagined = [model.imagine(plans) for model in self.models]
        totals = [0.0] * len(plans)
        for model, trust in zip(imagined, self.belief.trust):
            worth = self._reward(model) if self._score is None else list(self._score(model))
            unsure = self._total(model.variances) if self.caution else [0.0] * len(plans)
            for place, (value, doubt) in enumerate(zip(worth, unsure)):
                totals[place] += trust * (value - self.caution * doubt)
        if self.curiosity and len(imagined) > 1:
            for place, gain in enumerate(self._disagreement(imagined)):
                totals[place] += self.curiosity * gain
        return totals

    def _reward(self, imagined):
        rewards, ended = imagined.rewards.tolist(), imagined.ended.tolist()
        totals, alive = [0.0] * len(rewards[0]), [1.0] * len(rewards[0])
        for step, (row, ends) in enumerate(zip(rewards, ended)):
            for place, (reward, end) in enumerate(zip(row, ends)):
                totals[place] += self.gamma ** step * alive[place] * reward
                alive[place] *= 1.0 - end
        return totals

    @staticmethod
    def _total(values):
        totals = [0.0] * values.shape[1]
        for row in values.tolist():
            for place, features in enumerate(row):
                totals[place] += sum(features)
        return totals

    def _disagreement(self, imagined):
        """How far the models' expected observations lie apart, in their own expected spreads."""
        trust = self.belief.trust
        totals = [0.0] * imagined[0].observations.shape[1]
        means = [model.observations.tolist() for model in imagined]
        spreads = [model.variances.tolist() for model in imagined]
        for step in range(len(means[0])):
            for place in range(len(totals)):
                for feature in range(len(means[0][step][place])):
                    guesses = [mean[step][place][feature] for mean in means]
                    middle = sum(map(float.__mul__, guesses, trust))
                    apart = sum(share * (guess - middle) ** 2 for guess, share in zip(guesses, trust))
                    noise = sum(share * spread[step][place][feature] for spread, share in zip(spreads, trust))
                    totals[place] += apart / noise
        return totals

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
