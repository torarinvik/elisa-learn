"""Scores of a network on held-out data that the library works out by itself between the passes of a fit."""

from __future__ import annotations

from array import array
from copy import copy
from ctypes import c_double, c_int64
from operator import index
from typing import TYPE_CHECKING, Any, Final, SupportsIndex, Union

from ._data._datasets import final_rates
from ._metrics import balanced_accuracy, cross_entropy, roc_auc, top_k_accuracy
from ._regression_metrics import mean_absolute_error, mean_squared_error, r2_score
from ._scored_values import integers, packed

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from ctypes import Array

    from typing_extensions import Unpack

    from ._population_fit import PopulationFitting
    from ._types import HeldTiming, Labels, Measurable, NetworkFrames, PopulationFrames
    from ._workflow import NetworkWorkflow

    # One answer for each row: a label, or a row of targets.
    Answers = Union[Labels, Measurable]

# The library's number for each measure, and whether it compares rows with labels.
_MEASURES: Final = {"accuracy": (1, True), "top_k_accuracy": (1, True), "balanced_accuracy": (2, True),
                    "cross_entropy": (3, True), "roc_auc": (4, True), "mean_squared_error": (5, False),
                    "mean_absolute_error": (6, False), "r2_score": (7, False)}


class HeldOutScore:
    """How well a network answers held-out frames, for the `score` of `fit`.

    `measure` names one of the package's measures: "accuracy",
    "top_k_accuracy", which needs `k`, "balanced_accuracy",
    "cross_entropy", "roc_auc", "mean_squared_error",
    "mean_absolute_error" or "r2_score". Errors and cross entropy count
    negative, so that higher is always better.

    `inputs` are frames as `predict` takes them, such as `present` makes.
    The network answers them from rest with the time step and time
    constants of the fit, each frame lasting the fit's `repeat` steps. The
    rates at the end of every `hold` frames are scored, one row for each row
    of the batch, against `answers`: one label per row, or one row of
    targets. There may be fewer answers than rows, as when `present` filled
    the last batch. For a population, `inputs` and `answers` hold one entry
    per network.
    """
    measure: str
    hold: int
    k: int
    floor: float

    def __init__(self, measure: str, inputs: NetworkFrames | PopulationFrames, answers: Answers | Iterable[Answers], *,
                 hold: SupportsIndex = 1, k: SupportsIndex = 1, floor: float = 1e-12) -> None:
        if measure not in _MEASURES:
            raise ValueError(f"unknown measure {measure!r}; choose one of {', '.join(_MEASURES)}")
        self.measure, self.hold, self.k, self.floor = measure, index(hold), index(k), float(floor)
        if self.hold < 1 or self.k < 1:
            raise ValueError("hold and k must be at least 1")
        # One network's, or one entry for each network of a population: `prepare` hears which.
        self._inputs: Any = inputs
        self._answers: Any = answers
        self._packed: tuple[array[float], Array[c_int64], Array[c_double]] | None = None

    def __repr__(self) -> str:
        return f"HeldOutScore({self.measure!r}, hold={self.hold})"

    def settings(self) -> tuple[int, float, int, int]:
        """How many of a row's rates count, the least rate, the hold and the measure, as the library takes them."""
        return self.k, self.floor, self.hold, _MEASURES[self.measure][0]

    def prepare(self, networks: int | None, batch: int, inputs: int, outputs: int) -> None:
        """Pack the frames and the answers for networks of these widths, and check them. None stands for one network
        without a dimension of its own."""
        from ._layers import _sequence_buffer
        sources = [self._inputs] if networks is None else _separate(self._inputs)
        answers = [self._answers] if networks is None else list(self._answers)
        if len(sources) != len(answers) or len(sources) != (networks or 1):
            raise ValueError("a score needs inputs and answers for each network")
        frames, labels, targets, counts = array("f"), [], array("d"), set()
        for source, wanted in zip(sources, answers):
            given = _sequence_buffer(source, batch, inputs, "inputs")
            rows = len(given) // (self.hold * inputs)
            if not rows or len(given) % (self.hold * batch * inputs):
                raise ValueError("the score's inputs must hold a whole number of held batches")
            frames.frombytes(memoryview(given).cast("B"))
            if _MEASURES[self.measure][1]:
                count = _extend_labels(labels, wanted, outputs)
            else:
                count = _extend_targets(targets, wanted, outputs)
            if not 0 < count <= rows:
                raise ValueError(f"expected 1 to {rows} answers, received {count}")
            counts.add(count)
        if len(counts) > 1:
            raise ValueError("every network needs the same number of answers")
        if self.k > outputs:
            raise ValueError(f"k must lie between 1 and the {outputs} classes")
        self._packed = frames, (c_int64 * len(labels))(*labels), (c_double * len(targets)).from_buffer(targets)

    def share(self, networks: range, batch: int, inputs: int, outputs: int) -> HeldOutScore:
        """The same score of some networks of a population, once `prepare` has checked it for all of them."""
        own = copy(self)
        own._inputs = _separate(self._inputs)[networks.start:networks.stop]
        own._answers = list(self._answers)[networks.start:networks.stop]
        own.prepare(len(networks), batch, inputs, outputs)
        return own

    def examination(self) -> tuple[array[float], Array[c_int64], Array[c_double]]:
        """The packed frames, labels and targets."""
        if self._packed is None:
            raise RuntimeError("the score was not prepared for a network")
        return self._packed

    def _rate(self, rates: memoryview[float], answers: Sequence[Any], steps: int) -> float:
        rows = final_rates(rates, steps, len(answers))
        if self.measure in ("accuracy", "top_k_accuracy"):
            return top_k_accuracy(rows, answers, self.k)
        if self.measure == "cross_entropy":
            return -cross_entropy(rows, answers, floor=self.floor)
        measures: dict[str, tuple[Callable[[Any, Any], float], float]] = {
            "balanced_accuracy": (balanced_accuracy, 1.0), "roc_auc": (roc_auc, 1.0), "r2_score": (r2_score, 1.0),
            "mean_squared_error": (mean_squared_error, -1.0), "mean_absolute_error": (mean_absolute_error, -1.0)}
        measure, sign = measures[self.measure]
        return sign * measure(rows, answers)

    def of_network(self, network: NetworkWorkflow, *, repeat: int = 1, **timing: Unpack[HeldTiming]) -> float:
        """The score of one network, for a fit whose passes the library does not take."""
        rates = network.predict(self._inputs, from_rest=True, repeat=repeat, **timing)
        return self._rate(rates, self._answers, self.hold * repeat)

    def of_population(self, population: PopulationFitting, *, repeat: int = 1,
                      **timing: Unpack[HeldTiming]) -> Sequence[float]:
        """The score of each network of a population, for a fit whose passes the library does not take."""
        rates = population.predict(self._inputs, from_rest=True, repeat=repeat, **timing)
        return [self._rate(own, wanted, self.hold * repeat) for own, wanted in zip(rates, self._answers)]


def _separate(inputs: PopulationFrames) -> list[Any]:
    """Each network's frames, from one buffer for all of them or from one for each."""
    try:
        view = memoryview(inputs)  # type: ignore[arg-type]  # a TypeError says that it is no buffer
    except TypeError:
        return list(inputs)  # type: ignore[arg-type]  # what is no buffer is iterable
    if view.ndim != 4 or not view.nbytes or view.shape is None:
        return view.tolist()
    flat = memoryview(view.tobytes())
    size = len(flat) // view.shape[0]
    return [flat[first:first + size].cast(view.format, view.shape[1:])  # type: ignore[call-overload]  # its own format
            for first in range(0, len(flat), size)]


def _extend_labels(labels: list[int], given: Labels, classes: int) -> int:
    own = list(integers(given))
    for position, label in enumerate(own):
        if not 0 <= label < classes:
            raise ValueError(f"labels[{position}] is {label}, outside 0 to {classes - 1}")
    labels.extend(own)
    return len(own)


def _extend_targets(targets: array[float], given: Measurable, width: int) -> int:
    own = packed(given, "answers")
    if own.width != width:
        raise ValueError(f"every row of answers must hold {width} values")
    targets.extend(own.flat)
    return own.rows
