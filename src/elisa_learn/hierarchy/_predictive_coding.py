"""Predictive coding: levels that each predict the one beneath, and know how precisely."""

from __future__ import annotations

from array import array
from collections.abc import Mapping
from ctypes import Structure, byref, c_double
from itertools import accumulate, chain
from math import isfinite
from operator import index
from typing import TYPE_CHECKING, Any, TypedDict

from .._callers import Closed, Uncopied
from .._credit._buffers import copied, flat, frames_view, zeros
from .._handles import Handle, done
from .._library_calls import choice, fields, lend, quick, real, whole

if TYPE_CHECKING:
    from collections.abc import Sequence

    from typing_extensions import Self

    from .._types import FilePath, Numbers


class LevelState(TypedDict):
    """What a level has learned."""
    weights: array[float]
    bias: array[float]
    variance: array[float]


class HierarchyState(TypedDict):
    """What a hierarchy has learned, from the lowest level up."""
    levels: list[LevelState]


class _Rule(Structure):
    """`ElisaLearnHierarchyRule`."""

    _fields_ = fields(c_double, "prior", "eta", "spread_rate", "floor")


# The library's numbers for what a level has of each row, and for the surprise of all levels at once.
_VALUES, _MISSES, _SURPRISE = 3, 4, 5
_UNSEEN, _FIRST = 30, "call see() first"


class PredictiveHierarchy(Uncopied, Closed):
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

    names: tuple[int | str, ...]
    widths: tuple[int, ...]

    def __init__(self, widths: Mapping[str, int] | Sequence[int], *, prior: float = 1.0, rounds: int = 50,
                 variance: float = 1.0, floor: float = 1e-3, seed: int = 0) -> None:
        self.names = tuple(widths) if isinstance(widths, Mapping) else tuple(range(len(widths)))
        self.widths = tuple(map(int, widths.values() if isinstance(widths, Mapping) else widths))
        self._search(prior, rounds, floor)
        if len(self.widths) < 2 or min(self.widths) < 1:
            raise ValueError("a hierarchy needs at least two levels, each with a unit")
        seed = abs(index(seed))
        if seed >> 64:
            raise ValueError("a seed has at most 64 bits")
        try:
            self._handle = Handle("owned_hierarchy", *lend(array("Q", self.widths)), real(variance), whole(seed))
        except ValueError as error:
            raise ValueError("variance must be positive, and the levels no wider than memory has room for") from error

    def _search(self, prior: float, rounds: int, floor: float) -> None:
        if not all(isfinite(value) and value > 0.0 for value in (prior, floor)) or rounds < 1:
            raise ValueError("prior and floor must be positive, and there must be rounds to see in")
        self._prior, self._rounds, self._floor = float(prior), int(rounds), float(floor)

    def _rule(self, eta: float = 0.0, spread_rate: float = 0.0) -> Any:  # noqa: ANN401 - a reference, which ctypes has no type for
        return byref(_Rule(self._prior, eta, spread_rate, self._floor))

    @classmethod
    def load(cls, path: FilePath, *, names: Sequence[str] | None = None, prior: float = 1.0, rounds: int = 50,
             floor: float = 1e-3) -> Self:
        """The hierarchy that a file holds, with what it saw last. Names and settings are not in the file: say them again."""
        found = cls.__new__(cls)
        found._search(prior, rounds, floor)
        found._handle = Handle.load("owned_hierarchy", path)
        widths = array("Q", bytes(8 * found._counts()[0]))
        found._handle.does("widths", *lend(widths))
        found.widths = tuple(widths)
        found.names = tuple(range(len(widths)) if names is None else names)
        if len(found.names) != len(found.widths):
            raise ValueError(f"the file has {len(found.widths)} levels to name")
        return found

    def save(self, path: FilePath) -> None:
        """Keep what the hierarchy has learned and what it saw last in a file, for load()."""
        self._handle.save(path)

    def see(self, observations: Numbers, *, fresh: bool = True) -> memoryview[float]:
        """Find what explains rows of observations, and return the topmost level's activities.

        Looking starts anew, or with fresh=False from where it last came to,
        which is quicker where little has changed.
        """
        values, top = copied(observations), len(self.widths) - 1
        self._handle.does("see", self._rule(), *lend(values), whole(self._rounds), choice(fresh),
                          refusal=f"observations must be rows of {self.widths[0]} numbers")
        return self._read(top, _VALUES, self.widths[top], len(values) // self.widths[0])

    def learn(self, eta: float = 0.1, *, spread_rate: float = 0.05) -> None:
        """Predict better what was last seen. Weights go a share `eta` of the way, and variances `spread_rate`."""
        status = quick("owned_hierarchy_learn")(self._handle.number, self._rule(eta, spread_rate))
        if status == _UNSEEN:
            raise RuntimeError(_FIRST)
        done(status, refusal="eta and spread_rate must be in [0, 1]")

    def _counts(self) -> array[int]:
        """How many levels there are, and how many rows were seen last."""
        counts = array("Q", (0, 0))
        self._handle.does("counts", *lend(counts))
        return counts

    def _position(self, level: int | str) -> int:
        return self.names.index(level) if level in self.names else range(len(self.widths))[level]  # type: ignore[index]  # another name raises TypeError

    def _read(self, level: int, part: int, columns: int, rows: int = 0) -> memoryview[float]:
        """A copy of a part of a level that has a row for each row seen, which are as many as `rows` says or the library."""
        rows = rows or self._counts()[1]
        if not rows:
            raise RuntimeError(_FIRST)
        values = zeros(rows * columns)
        self._handle.does("read", whole(level), whole(part), *lend(values))
        return frames_view(values, (rows, columns))

    def activity(self, level: int | str) -> memoryview[float]:
        """A level's activities, a row for each row seen; the lowest level's are what was observed."""
        position = self._position(level)
        return self._read(position, _VALUES, self.widths[position])

    def misses(self, level: int | str) -> memoryview[float]:
        """How far a level is from what the one above it predicts. Nothing predicts the topmost."""
        position = self._predicted(level)
        return self._read(position, _MISSES, self.widths[position])

    def _predicted(self, level: int | str) -> int:
        position = self._position(level)
        if position == len(self.widths) - 1:
            raise ValueError("nothing predicts the topmost level")
        return position

    def precision(self, level: int | str) -> list[float]:
        """How precisely each unit of a level is predicted, as one over the variance of its misses."""
        position = self._predicted(level)
        precisions = array("d", bytes(8 * self.widths[position]))
        self._handle.does("precisions", whole(position), *lend(precisions))
        return precisions.tolist()

    @property
    def surprise(self) -> memoryview[float]:
        """How unlikely each row was at each level, a row of negative log likelihoods for every row seen."""
        return self._read(len(self.widths) - 1, _SURPRISE, len(self.widths))

    def predict(self, activities: Numbers, level: int | str = -1) -> memoryview[float]:
        """What the lowest level is predicted to be from activities of another."""
        values, position = flat(activities, "activities"), self._position(level)
        rows, rest = divmod(len(values), self.widths[position])
        if rest or not rows:
            raise ValueError(f"activities must be rows of {self.widths[position]} numbers")
        if position:
            predicted = zeros(rows * self.widths[0])
            self._handle.does("predict", whole(position), *lend(values), *lend(predicted))
            values = predicted
        return frames_view(values, (rows, self.widths[0]))

    def complete(self, observations: Numbers) -> memoryview[float]:
        """The observations, with what was not seen as the rest of it suggests."""
        rows = self.see(observations).shape[0]  # type: ignore[index]  # every view has a shape
        values = zeros(rows * self.widths[0])
        self._handle.does("complete", *lend(values))
        return frames_view(values, (rows, self.widths[0]))

    def _sizes(self) -> list[int]:
        """How many weights, biases and variances each level has, one after another."""
        return [size for below, above in zip(self.widths, self.widths[1:]) for size in (below * above, below, below)]

    def state_dict(self) -> HierarchyState:
        """What the hierarchy has learned."""
        sizes = self._sizes()
        learned = zeros(sum(sizes))
        self._handle.does("learned", *lend(learned))
        parts = [learned[end - size:end] for size, end in zip(sizes, accumulate(sizes))]
        return {"levels": [{"weights": weights, "bias": bias, "variance": variance}
                           for weights, bias, variance in zip(parts[::3], parts[1::3], parts[2::3])]}

    def load_state_dict(self, state: HierarchyState) -> None:
        """Take over what another hierarchy of the same size has learned."""
        parts = [array("f", part) for level in state["levels"] for part in (level["weights"], level["bias"], level["variance"])]
        if list(map(len, parts)) != self._sizes():
            raise ValueError("the state is of a hierarchy of another size")
        self._handle.does("take_over", *lend(array("f", chain.from_iterable(parts))),
                          refusal="the state must have finite numbers, and variances above 0")
