"""Gates that learn which values are worth reading."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, TypedDict

from .._credit._buffers import copied, zeros
from .._layers import _cpu_backend

if TYPE_CHECKING:
    from .._types import Lent, Numbers


class _GateScores(TypedDict):
    """Every gate's score, and the spread of the noise around it."""
    scores: Lent
    spread: float


class FeatureGates:
    """Learn which of a layer's inputs are worth reading, and shut out the rest.

    Every gate that is likely to be open costs `price`, so one stays open
    only while what it lets through lowers the loss by more. While learning,
    each row draws its gates around the scores with noise of standard
    deviation `spread`; settled() gives them without noise. Pass the gates
    to a SignalTrainer or RowTrainer and, after its backward(), call
    learn() with the trainer's gate_signals().
    """

    def __init__(self, size: int, *, price: float = 0.03, spread: float = 0.5, start: float = 1.0,
                 seed: int = 0) -> None:
        if size < 1 or price < 0.0 or not spread > 0.0:
            raise ValueError("FeatureGates need a size, a price of at least zero and a positive spread")
        self._record: _GateScores = {"scores": array("f", [start]) * size, "spread": float(spread)}
        self.price: float = float(price)
        self._gates = array("f")
        self._seed, self._step = seed, 0

    @property
    def scores(self) -> array[float]:
        """Each gate's score, which a step of learning moves. At zero a gate is shut, and at one wide open."""
        return self._record["scores"]

    @property
    def open(self) -> list[int]:
        """The values whose settled gates let something through, by their places."""
        return [place for place, score in enumerate(self.scores) if score > 0.0]

    def settled(self) -> array[float]:
        """The gates without noise."""
        gates = zeros(len(self.scores))
        _cpu_backend().settle_gates(self.scores, gates)
        return gates

    def draw(self, rows: int) -> array[float]:
        """Gates for rows to learn from, flat."""
        if len(self._gates) != rows * len(self.scores):
            self._gates = zeros(rows * len(self.scores))
        if not rows or not _cpu_backend().draw_gates(self._record, self._seed, self._step, self._gates):
            raise ValueError("there must be rows to draw gates for")
        self._step += 1
        return self._gates

    def learn(self, eta: float, signals: Numbers) -> None:
        """Move the scores by what the rows asked of the gates drawn last, averaged, and by the price."""
        if not _cpu_backend().learn_gates(self._record, self._gates, copied(signals), self.price, eta):
            raise ValueError("signals must match the gates drawn last")
