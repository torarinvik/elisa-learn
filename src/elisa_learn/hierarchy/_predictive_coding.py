"""Predictive coding: levels that each predict the one beneath, and know how precisely."""

from __future__ import annotations

from array import array
from collections.abc import Mapping
from math import isfinite
from typing import TYPE_CHECKING, Any, TypedDict

from .._callers import Uncopied
from .._credit._buffers import copied, flat, frames_view, zeros
from .._layers import _cpu_backend
from .._random_state import random_state

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .._types import Lent, LentRecord, Numbers, Seed


class LevelState(TypedDict):
    """What a level has learned."""
    weights: array[float]
    bias: array[float]
    variance: array[float]


class HierarchyState(TypedDict):
    """What a hierarchy has learned, from the lowest level up."""
    levels: list[LevelState]


class _Level(TypedDict):
    """How a level is predicted from the one above it, and what is known of both."""
    weights: Lent
    bias: Lent
    variance: Lent
    values: Lent
    misses: Lent


class PredictiveHierarchy(Uncopied):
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

    _own_copy = "copy.deepcopy"

    def __init__(self, widths: Mapping[str, int] | Sequence[int], *, prior: float = 1.0, rounds: int = 50,
                 variance: float = 1.0, floor: float = 1e-3, seed: Seed = 0) -> None:
        self.names: tuple[int | str, ...] = (
            tuple(widths) if isinstance(widths, Mapping) else tuple(range(len(widths))))
        self.widths: tuple[int, ...] = tuple(map(int, widths.values() if isinstance(widths, Mapping) else widths))
        if len(self.widths) < 2 or min(self.widths) < 1 or rounds < 1:
            raise ValueError("a hierarchy needs at least two levels, and rounds to see in")
        if not all(isfinite(value) and value > 0.0 for value in (prior, variance, floor)):
            raise ValueError("prior, variance and floor must be positive")
        self._prior, self._rounds, self._floor = float(prior), int(rounds), float(floor)
        self._levels: list[_Level] = [
            {"weights": zeros(below * above), "bias": zeros(below), "variance": array("f", [variance]) * below,
             "values": zeros(0), "misses": zeros(0)} for below, above in zip(self.widths, self.widths[1:])]
        _cpu_backend().draw_hierarchy(self._levels, random_state(seed))
        self._rows, self._top, self._surprise = 0, zeros(0), zeros(0)

    def see(self, observations: Numbers, *, fresh: bool = True) -> memoryview[float]:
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

    def _make_room(self, rows: int) -> None:
        self._rows = rows
        for level, width in zip(self._levels, self.widths):
            level.update(values=zeros(rows * width), misses=zeros(rows * width))
        self._top = zeros(rows * self.widths[-1])
        self._surprise = zeros(rows * len(self.widths))

    def _search(self) -> LentRecord:
        return dict(top=self._top, prior=self._prior, rounds=self._rounds)

    def learn(self, eta: float = 0.1, *, spread_rate: float = 0.05) -> None:
        """Predict better what was last seen. Weights go a share `eta` of the way, and variances `spread_rate`."""
        if not self._rows:
            raise RuntimeError("call see() first")
        if not 0.0 <= eta <= 1.0 or not 0.0 <= spread_rate <= 1.0:
            raise ValueError("eta and spread_rate must be in [0, 1]")
        _cpu_backend().learn_hierarchy(self._levels, self._search(),
                                       {"eta": eta, "spread_rate": spread_rate, "floor": self._floor})

    def _position(self, level: int | str) -> int:
        return self.names.index(level) if level in self.names else range(len(self.widths))[level]  # type: ignore[index]  # another name raises TypeError

    def activity(self, level: int | str) -> memoryview[float]:
        """A level's activities, a row for each row seen; the lowest level's are what was observed."""
        position = self._position(level)
        values = self._top if position == len(self._levels) else self._levels[position]["values"]
        return frames_view(values, (self._rows, self.widths[position]))

    def misses(self, level: int | str) -> memoryview[float]:
        """How far a level is from what the one above it predicts. Nothing predicts the topmost."""
        position = self._position(level)
        return frames_view(self._levels[position]["misses"], (self._rows, self.widths[position]))

    def precision(self, level: int | str) -> list[float]:
        """How precisely each unit of a level is predicted, as one over the variance of its misses."""
        return [1.0 / value for value in self._levels[self._position(level)]["variance"]]

    @property
    def surprise(self) -> memoryview[float]:
        """How unlikely each row was at each level, a row of negative log likelihoods for every row seen."""
        return frames_view(self._surprise, (self._rows, len(self.widths)))

    def predict(self, activities: Numbers, level: int | str = -1) -> memoryview[float]:
        """What the lowest level is predicted to be from activities of another."""
        values, position = flat(activities, "activities"), self._position(level)
        rows, rest = divmod(len(values), self.widths[position])
        if rest or not rows:
            raise ValueError(f"activities must be rows of {self.widths[position]} numbers")
        if position:
            predicted = zeros(rows * self.widths[0])
            _cpu_backend().predict_levels(self._levels[:position], values, predicted)
            values = predicted
        return frames_view(values, (rows, self.widths[0]))

    def complete(self, observations: Numbers) -> memoryview[float]:
        """The observations, with what was not seen as the rest of it suggests."""
        self.see(observations)
        seen = self._levels[0]["values"]
        expected = self.predict(self.activity(1), 1).cast("B").cast("f")
        values = zeros(len(seen))
        _cpu_backend().complete_rows(seen, expected, values)
        return frames_view(values, (self._rows, self.widths[0]))

    def state_dict(self) -> HierarchyState:
        """What the hierarchy has learned."""
        return {"levels": [{"weights": level["weights"][:], "bias": level["bias"][:], "variance": level["variance"][:]}
                           for level in self._levels]}

    def load_state_dict(self, state: HierarchyState) -> None:
        """Take over what another hierarchy of the same size has learned."""
        levels = state["levels"]
        given: list[dict[str, Any]] = [{**level} for level in levels]
        if [{name: len(values) for name, values in level.items()} for level in given] != [
                {name: len(level[name]) for name in ("weights", "bias", "variance")} for level in self._levels]:
            raise ValueError("the state is of a hierarchy of another size")
        for level, values in zip(self._levels, levels):
            level.update(weights=array("f", values["weights"]), bias=array("f", values["bias"]),
                         variance=array("f", values["variance"]))
