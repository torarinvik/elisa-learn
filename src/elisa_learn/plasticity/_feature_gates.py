"""Gates that learn which values are worth reading."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING

from .._callers import Closed
from .._credit._buffers import copied, zeros
from .._handles import Handle, done
from .._library_calls import lend, measuring, quick, real, whole

if TYPE_CHECKING:
    from typing_extensions import Self

    from .._types import FilePath, Numbers


class FeatureGates(Closed):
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
        try:
            self._hold(Handle("gating", whole(max(size, 0)), real(start), real(price), real(spread), whole(seed)))
        except ValueError as error:
            raise ValueError("FeatureGates need a size, a price of at least zero and a positive spread") from error

    def _hold(self, handle: Handle) -> None:
        self._handle, self._gates = handle, array("f")
        self._scores, = handle.lent("f")

    @classmethod
    def load(cls, path: FilePath) -> Self:
        """The gates that a file holds, which go on as if they had never stopped."""
        gates = cls.__new__(cls)
        gates._hold(Handle.load("gating", path))
        return gates

    def save(self, path: FilePath) -> None:
        """Keep the gates in a file, for load(). Keep the network too."""
        self._handle.save(path)

    @property
    def scores(self) -> memoryview[float]:
        """Each gate's score, live, which a step of learning moves. At zero a gate is shut, and at one wide open."""
        return self._scores

    @property
    def price(self) -> float:
        """What a gate that is likely to be open costs."""
        return measuring("gating_price")(self._handle.number)

    @price.setter
    def price(self, value: float) -> None:
        done(quick("gating_reprice")(self._handle.number, real(value)))

    @property
    def open(self) -> list[int]:
        """The values whose settled gates let something through, by their places."""
        return [place for place, score in enumerate(self.scores) if score > 0.0]

    def settled(self) -> array[float]:
        """The gates without noise."""
        gates = zeros(len(self.scores))
        done(quick("gating_settle")(self._handle.number, *lend(gates)))
        return gates

    def draw(self, rows: int) -> array[float]:
        """Gates for rows to learn from, flat."""
        if rows < 1:
            raise ValueError("there must be rows to draw gates for")
        if len(self._gates) != rows * len(self.scores):
            self._gates = zeros(rows * len(self.scores))
        done(quick("gating_draw")(self._handle.number, *lend(self._gates)))
        return self._gates

    def learn(self, eta: float, signals: Numbers) -> None:
        """Move the scores by what the rows asked of the gates drawn last, averaged, and by the price."""
        try:
            done(quick("gating_learn")(self._handle.number, *lend(self._gates), *lend(copied(signals)), real(eta)))
        except ValueError as error:
            raise ValueError("signals must be finite and match the gates drawn last") from error
