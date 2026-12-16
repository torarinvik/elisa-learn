"""How much to explore."""

from __future__ import annotations

from .._layers import _cpu_backend


class ExplorationRate:
    """Explore more where there is something to find out, and less once there is not.

    update() takes how unsure one is, from zero to one; how much progress is
    being made; and whether something changed. Uncertainty raises the rate for
    as long as progress is made, or for `patience` updates after the start or
    a change. Uncertainty that all that did not lower is taken for noise.
    """

    def __init__(self, *, low: float = 0.02, high: float = 0.5, speed: float = 0.1, patience: int = 100):
        if not 0.0 <= low <= high <= 1.0 or not 0.0 < speed <= 1.0 or patience < 0:
            raise ValueError("ExplorationRate needs 0 <= low <= high <= 1, speed in (0, 1] and patience")
        self._low, self._high, self._speed, self._patience = low, high, speed, patience
        self._left, self.rate = patience, high

    def update(self, uncertainty: float, *, progress: float = 0.0, changed: bool = False) -> float:
        """Take in how things stand and return how often to explore."""
        if changed:
            self._left, self.rate = self._patience, self._high
        elif progress > 0.0:
            self._left = min(self._patience, self._left + 1)
        else:
            self._left = max(0, self._left - 1)
        drive = min(1.0, max(0.0, uncertainty)) if progress > 0.0 or self._left else 0.0
        self.rate += self._speed * (self._low + drive * (self._high - self._low) - self.rate)
        return self.rate

    def update_into(self, uncertainty, rates, *, progress=(), changed=b"") -> None:
        """Write successive rates into a double buffer. Omitted progress and change flags are zero."""
        state = _cpu_backend().explore(uncertainty, progress, changed, rates, self._low, self._high,
                                       self._speed, self._patience, self._left, self.rate)
        self._advance(state)

    def mix_into(self, probabilities, actions: int, uncertainty, output, *, progress=(), changed=b"") -> None:
        """Update before mixing each row of action probabilities into a flat double buffer."""
        state = _cpu_backend().mix_actions(probabilities, actions, uncertainty, progress, changed, output,
                                           self._low, self._high, self._speed, self._patience, self._left, self.rate)
        self._advance(state)

    def _advance(self, state):
        if state is None:
            raise ValueError("expected matching exploration inputs and one output row per step")
        self._left, self.rate = state["remaining"], state["rate"]

    def mixed(self, probabilities) -> tuple[float, ...]:
        """Action probabilities that explore at the rate: that share of the time, any action."""
        return tuple((1.0 - self.rate) * chance + self.rate / len(probabilities) for chance in probabilities)
