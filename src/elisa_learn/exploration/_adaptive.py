"""How much to explore."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, Final

from .._callers import Closed
from .._layers import _cpu_backend

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from typing_extensions import Buffer

    from .._types import Values


_RATE: Final = 5
_MISFIT: Final = "expected matching exploration inputs and one output row per step"


class ExplorationRate(Closed):
    """Explore more where there is something to find out, and less once there is not.

    update() takes how unsure one is, from zero to one; how much progress is
    being made; and whether something changed. Uncertainty raises the rate for
    as long as progress is made, or for `patience` updates after the start or
    a change. Uncertainty that all that did not lower is taken for noise.
    """

    def __init__(self, *, low: float = 0.02, high: float = 0.5, speed: float = 0.1, patience: int = 100) -> None:
        # The library's `RateCell`: the settings, how many updates are left, and the rate.
        self._cells = array("d", bytes(48))
        if not _cpu_backend().explore_begin(self._cells, low, high, speed, patience):
            raise ValueError("ExplorationRate needs 0 <= low <= high <= 1, speed in (0, 1] and patience")

    @property
    def rate(self) -> float:
        """How often to explore now."""
        return self._cells[_RATE]

    @rate.setter
    def rate(self, rate: float) -> None:
        self._cells[_RATE] = rate

    def update(self, uncertainty: float, *, progress: float = 0.0, changed: bool = False) -> float:
        """Take in how things stand and return how often to explore."""
        return _cpu_backend().explore(self._cells, uncertainty, progress, changed)

    def update_into(self, uncertainty: Values, rates: Buffer, *, progress: Values = (),
                    changed: Sequence[int] | Buffer = b"") -> None:
        """Write successive rates into a double buffer. Omitted progress and change flags are zero."""
        if not _cpu_backend().explore_steps(self._cells, uncertainty, progress, changed, rates):
            raise ValueError(_MISFIT)

    def mix_into(self, probabilities: Values, actions: int, uncertainty: Values, output: Buffer, *,
                 progress: Values = (), changed: Sequence[int] | Buffer = b"") -> None:
        """Update before mixing each row of action probabilities into a flat double buffer."""
        if not _cpu_backend().explore_actions(self._cells, probabilities, actions, uncertainty, progress, changed, output):
            raise ValueError(_MISFIT)

    def mixed(self, probabilities: Iterable[float]) -> tuple[float, ...]:
        """Action probabilities that explore at the rate: that share of the time, any action."""
        mixed = array("d", probabilities)
        _cpu_backend().mix_exploration(mixed, self._cells[_RATE])
        return tuple(mixed)
