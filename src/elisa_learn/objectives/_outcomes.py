"""What a network's outputs should have been."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING

from .._arguments import _finite_fp32
from .._layers import _cpu_backend
from .._credit._buffers import flat
from .._library_binding import address
from ._objective import Objective
from ._records import Kind

if TYPE_CHECKING:
    from types import ModuleType

    from .._types import Floats, Goal, Numbers
    from ._objective import Block
    from ._records import Record

    # What a mixture guesses: how probable it is, every feature's mean and every feature's variance.
    Guess = tuple[float, tuple[float, ...], tuple[float, ...]]

# The aims as the native code numbers them.
_SQUARED, _NORMAL, _MIXTURE, _CHOICE, _YES_NO = range(5)


def _positive(value: float, name: str) -> float:
    value = _finite_fp32(value, name)
    if not value > 0:
        raise ValueError(f"{name} must be positive")
    return value


def _goal(aim: int, weight: float, *, precision: Floats | None = None, floor: float = 0.0, even: float = 0.0,
          parts: int = 0, any_right: bool = False) -> Goal:
    return {"aim": aim, "weight": weight, "precision": array("f") if precision is None else precision, "floor": floor,
            "even": even, "parts": parts, "any_right": any_right}


class SquaredError(Objective):
    """Half the squared distance from `targets`. A target that is not a number is missing.

    precision weighs each feature by how far its errors can be trusted, one
    over their variance, as one number per feature. Passing `precision` with
    the block weighs each target by its own instead.
    """

    _kind = Kind.SQUARED
    _reads = ("targets", "precision")

    def __init__(self, weight: float = 1.0, *, precision: Numbers | None = None) -> None:
        super().__init__(weight)
        self.precision = precision

    def _precision(self, block: Block) -> Floats:
        if "precision" in block._inputs:
            return block.input("precision")
        return array("f") if self.precision is None else flat(self.precision, "precision")

    def _lend(self, record: Record, held: list[object]) -> None:
        if self.precision is not None:
            record.precision, record.precision_length = address(flat(self.precision, "precision"), held)

    def _add(self, backend: ModuleType, block: Block, signals: Floats, weight: float) -> float:
        return backend.squared_signals(block.rates, block.input("targets"), self._precision(block),
                                       block.width, weight, signals)

    def _goal(self) -> Goal:
        precision = None if self.precision is None else flat(self.precision, "precision")
        return _goal(_SQUARED, self.weight, precision=precision)


class NormalLikelihood(Objective):
    """The likelihood of `targets` where the network also says how uncertain it is.

    The last layer has two outputs per feature, all the means and then all
    the spreads. A spread becomes a variance that is always above floor, so
    no output can claim to be certain. even, from zero to one, weighs each
    feature by that power of its variance, which keeps a feature from
    excusing a poor mean with a large variance.
    """

    _kind = Kind.NORMAL
    _reads = ("targets",)

    def __init__(self, weight: float = 1.0, *, floor: float = 1e-3, even: float = 0.0) -> None:
        super().__init__(weight)
        self.floor: float = _positive(floor, "floor")
        self.even: float = _finite_fp32(even, "even")
        if not 0.0 <= self.even <= 1.0:
            raise ValueError("even must be in [0, 1]")

    def _add(self, backend: ModuleType, block: Block, signals: Floats, weight: float) -> float:
        if block.width % 2:
            return float("nan")
        return backend.normal_signals(block.rates, block.input("targets"), block.width // 2, self.floor, self.even,
                                      weight, signals)

    def _goal(self) -> Goal:
        return _goal(_NORMAL, self.weight, floor=self.floor, even=self.even)


class MixtureLikelihood(Objective):
    """The likelihood of `targets` where several different outcomes are possible.

    For each of `parts` guesses the last layer has a score, then come the
    guesses' means of every feature, and then their spreads, as
    NormalLikelihood reads them.
    """

    _kind = Kind.MIXTURE
    _reads = ("targets",)

    def __init__(self, parts: int, weight: float = 1.0, *, floor: float = 1e-3) -> None:
        super().__init__(weight)
        self.parts: int = int(parts)
        if self.parts < 1:
            raise ValueError("parts must be positive")
        self.floor: float = _positive(floor, "floor")

    def outputs(self, features: int) -> int:
        """How many outputs a network needs to guess `features` features."""
        return self.parts * (1 + 2 * features)

    def _add(self, backend: ModuleType, block: Block, signals: Floats, weight: float) -> float:
        features = (block.width // self.parts - 1) // 2
        if block.width != self.outputs(features):
            return float("nan")
        return backend.mixture_signals(block.rates, block.input("targets"), features, self.parts, self.floor, weight,
                                       signals)

    def _goal(self) -> Goal:
        return _goal(_MIXTURE, self.weight, floor=self.floor, parts=self.parts)

    def read(self, rates: Numbers) -> list[Guess]:
        """A row's guesses, most probable first, as (probability, means, variances)."""
        row = flat(rates)
        features = (len(row) // self.parts - 1) // 2
        shares, means = array("f", bytes(4 * self.parts)), array("f", bytes(4 * max(self.parts * features, 0)))
        spread = means[:]
        if not _cpu_backend().mixture_guesses(row, self.floor, shares, means, spread):
            raise ValueError(f"a row that {self.parts} parts can read has a score, means and spreads for each")
        return list(zip(shares, _rows(means, self.parts), _rows(spread, self.parts)))


class QuantileError(Objective):
    """How `targets` are spread out, as quantiles: the values they fall below with evenly spaced probabilities.

    The last layer has `quantiles` outputs for each feature, the first
    feature's first. Misses beyond `knee` count in proportion to their size,
    and smaller ones to their square.
    """

    _kind = Kind.QUANTILES
    _reads = ("targets",)
    quantiles: int
    knee: float

    def __init__(self, quantiles: int, weight: float = 1.0, *, knee: float = 1.0) -> None:
        super().__init__(weight)
        self.quantiles, self.knee = int(quantiles), _positive(knee, "knee")
        if self.quantiles < 1:
            raise ValueError("quantiles must be positive")

    def _add(self, backend: ModuleType, block: Block, signals: Floats, weight: float) -> float:
        return backend.quantile_signals(block.rates, block.width, self.quantiles, block.input("targets"),
                                        self.knee, weight, signals)


class ChoiceLikelihood(Objective):
    """The probability that each row's scores give to its right answers.

    `answers` holds one share per score: the probability it should get, or zero.
    With any_right=True every answer above zero is right and any of them will do,
    so the network need not say how likely each was. A row of zeros has no
    answer. The last layer is linear, its outputs the scores.
    """

    _kind = Kind.CHOICE
    _reads = ("answers",)

    def __init__(self, weight: float = 1.0, *, any_right: bool = False) -> None:
        super().__init__(weight)
        self.any_right: bool = bool(any_right)

    def _add(self, backend: ModuleType, block: Block, signals: Floats, weight: float) -> float:
        return backend.choice_signals(block.rates, block.input("answers"), block.width, self.any_right, weight, signals)

    def _goal(self) -> Goal:
        return _goal(_CHOICE, self.weight, any_right=self.any_right)


class YesNoLikelihood(Objective):
    """The probability that independent scores give to yes-or-no `targets`, one or zero each."""

    _kind = Kind.YES_NO
    _reads = ("targets",)

    def _add(self, backend: ModuleType, block: Block, signals: Floats, weight: float) -> float:
        return backend.yes_no_signals(block.rates, block.input("targets"), block.width, weight, signals)

    def _goal(self) -> Goal:
        return _goal(_YES_NO, self.weight)


def _rows(values: array[float], count: int) -> list[tuple[float, ...]]:
    """Numbers in so many rows."""
    width = len(values) // count
    return list(zip(*[iter(values)] * width)) if width else [()] * count


def probabilities(scores: Numbers, options: int | None = None) -> array[float]:
    """The probabilities that rows of `options` scores stand for, or one row's where options is None."""
    scores = flat(scores)
    shares = array("f", bytes(4 * len(scores)))
    if not _cpu_backend().choice_probabilities(scores, len(scores) if options is None else options, shares):
        raise ValueError("scores must be whole rows of options")
    return shares


def variances(spreads: Numbers, floor: float = 1e-3) -> array[float]:
    """The variances that NormalLikelihood's and MixtureLikelihood's spread outputs stand for."""
    spreads = flat(spreads)
    result = array("f", bytes(4 * len(spreads)))
    _cpu_backend().spread_variances(spreads, _positive(floor, "floor"), result)
    return result
