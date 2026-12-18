"""Predictive coding: levels that each predict the one beneath, and know how precisely."""

from __future__ import annotations

from array import array
from collections.abc import Mapping
from math import isfinite, sqrt
from random import Random

from .._credit._buffers import copied, flat, frames_view, zeros
from .._layers import _cpu_backend


class PredictiveHierarchy:
    """See by explaining: each level's activity predicts the level beneath it, down to what is observed.

    widths has the size of every level from the lowest up, or maps its name
    to that, such as {"pixels": 64, "objects": 12, "scene": 4}. see() finds
    the activities whose predictions miss least, and learn() then makes
    those misses smaller. Every unit has a precision of its own, learned
    from how well it is predicted: what misses a precise unit counts for
    more. Values that were not seen are None or NaN, and cost nothing.

    prior says how precisely the topmost activities are known to be zero,
    and `rounds` how often see() goes through the levels.
    """

    def __init__(self, widths, *, prior=1.0, rounds=50, variance=1.0, floor=1e-3, seed=0):
        self.names = tuple(widths) if isinstance(widths, Mapping) else tuple(range(len(widths)))
        self.widths = tuple(map(int, widths.values() if isinstance(widths, Mapping) else widths))
        if len(self.widths) < 2 or min(self.widths) < 1 or rounds < 1:
            raise ValueError("a hierarchy needs at least two levels, and rounds to see in")
        if not all(isfinite(value) and value > 0.0 for value in (prior, variance, floor)):
            raise ValueError("prior, variance and floor must be positive")
        generator = Random(seed)
        self._prior, self._rounds, self._floor = float(prior), int(rounds), float(floor)
        self._levels = []
        for below, above in zip(self.widths, self.widths[1:]):
            weights = array("f", (generator.gauss(0.0, 1.0 / sqrt(above)) for _ in range(below * above)))
            self._levels.append(dict(weights=weights, bias=zeros(below), variance=array("f", [variance]) * below,
                                     values=zeros(0), misses=zeros(0)))
        self._rows, self._top, self._surprise = 0, zeros(0), zeros(0)

    def see(self, observations, *, fresh=True):
        """Find what explains rows of observations, and return the topmost level's activities.

        Looking starts anew, or with fresh=False from where it last came to,
        which is quicker where little has changed.
        """
        values = copied(observations)
        rows, rest = divmod(len(values), self.widths[0])
        if rest or not rows:
            raise ValueError(f"observations must be rows of {self.widths[0]} numbers")
        if fresh or rows != self._rows:
            self._make_room(rows)
        self._levels[0]["values"] = values
        _cpu_backend().see_hierarchy(self._levels, self._search(), self._surprise)
        return self.activity(-1)

    def _make_room(self, rows):
        self._rows = rows
        for level, width in zip(self._levels, self.widths):
            level.update(values=zeros(rows * width), misses=zeros(rows * width))
        self._top = zeros(rows * self.widths[-1])
        self._surprise = zeros(rows * len(self.widths))

    def _search(self):
        return dict(top=self._top, prior=self._prior, rounds=self._rounds)

    def learn(self, eta=0.1, *, spread_rate=0.05):
        """Predict better what was last seen. Weights go a share `eta` of the way, and variances `spread_rate`."""
        if not self._rows:
            raise RuntimeError("call see() first")
        if not 0.0 <= eta <= 1.0 or not 0.0 <= spread_rate <= 1.0:
            raise ValueError("eta and spread_rate must be in [0, 1]")
        _cpu_backend().learn_hierarchy(self._levels, self._search(),
                                       dict(eta=eta, spread_rate=spread_rate, floor=self._floor))

    def _position(self, level):
        return self.names.index(level) if level in self.names else range(len(self.widths))[level]

    def activity(self, level):
        """A level's activities, a row for each row seen; the lowest level's are what was observed."""
        position = self._position(level)
        values = self._top if position == len(self._levels) else self._levels[position]["values"]
        return frames_view(values, (self._rows, self.widths[position]))

    def misses(self, level):
        """How far a level is from what the one above it predicts. Nothing predicts the topmost."""
        position = self._position(level)
        return frames_view(self._levels[position]["misses"], (self._rows, self.widths[position]))

    def precision(self, level):
        """How precisely each unit of a level is predicted, as one over the variance of its misses."""
        return [1.0 / value for value in self._levels[self._position(level)]["variance"]]

    @property
    def surprise(self):
        """How unlikely each row was at each level, a row of negative log likelihoods for every row seen."""
        return frames_view(self._surprise, (self._rows, len(self.widths)))

    def predict(self, activities, level=-1):
        """What the lowest level is predicted to be from activities of another."""
        values = flat(activities, "activities")
        for position in reversed(range(self._position(level))):
            rows, rest = divmod(len(values), self.widths[position + 1])
            if rest or not rows:
                raise ValueError(f"activities must be rows of {self.widths[self._position(level)]} numbers")
            predicted = zeros(rows * self.widths[position])
            _cpu_backend().predict_level(self._levels[position], values, predicted)
            values = predicted
        return frames_view(values, (len(values) // self.widths[0], self.widths[0]))

    def complete(self, observations):
        """The observations, with what was not seen as the rest of it suggests."""
        self.see(observations)
        seen = self._levels[0]["values"]
        expected = self.predict(self.activity(1), 1).cast("B").cast("f")
        values = array("f", (own if own == own else other for own, other in zip(seen, expected)))
        return frames_view(values, (self._rows, self.widths[0]))

    def state_dict(self):
        """What the hierarchy has learned."""
        return {"levels": [{name: level[name][:] for name in ("weights", "bias", "variance")}
                           for level in self._levels]}

    def load_state_dict(self, state):
        """Take over what another hierarchy of the same size has learned."""
        levels = state["levels"]
        if [{name: len(values) for name, values in level.items()} for level in levels] != [
                {name: len(level[name]) for name in ("weights", "bias", "variance")} for level in self._levels]:
            raise ValueError("the state is of a hierarchy of another size")
        for level, values in zip(self._levels, levels):
            level.update({name: array("f", value) for name, value in values.items()})
