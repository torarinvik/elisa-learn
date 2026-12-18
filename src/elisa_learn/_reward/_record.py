"""Room for what happens over a rollout, which the native code fills in as it happens."""

from __future__ import annotations

from .._credit._buffers import Workspace

_FIRST_ROOM = 16
_WHOLE_NUMBERS = "actions", "ended"


class Record:
    """What some environments showed at each step of a rollout, and what came of the choices made there.

    widths says how many neurons each layer of the network has, where the
    record is to hold their rates too.
    """

    def __init__(self, environments, inputs, widths, seed):
        self._rows, self._widths, self._seed = environments, widths, seed
        # How many values each buffer has for an environment at a step.
        self._sizes = dict(observations=inputs, rates=sum(widths), actions=1, chances=1, rewards=1, ended=1, elapsed=1)
        self._space = Workspace()
        self._lay_out(_FIRST_ROOM)

    def _lay_out(self, steps):
        self.room = steps
        # What the native code fills in.
        self.buffers = {name: self._space.take(name, steps * self._rows * size) for name, size in self._sizes.items()}
        for name in _WHOLE_NUMBERS:
            self.buffers[name] = self.buffers[name].cast("B").cast("I")
        self.buffers["seed"] = self._seed

    def start(self, steps):
        """Forget the rollout, and have room for as many steps as the last one had, if it had any."""
        self._lay_out(steps or self.room)

    def grow(self):
        """Have room for twice as many steps."""
        room, before = self.room, self.buffers
        self._lay_out(2 * room)
        for name in self._sizes:
            if name != "rates":
                self.buffers[name][:len(before[name])] = before[name]
        self._move_rates(before["rates"], room, self.buffers["rates"], self.room, room)

    def rates(self, steps):
        """Every layer's rates over the first steps, laid out as a block of so many would leave them."""
        whole = self.buffers["rates"]
        if steps != self.room:
            self._move_rates(whole, self.room, whole, steps, steps)
            self.room = steps
        return whole[:steps * self._rows * self._sizes["rates"]]

    def _move_rates(self, source, room, target, wanted, steps):
        """Move every layer's rates at some steps from where they are with `room` for steps to where they go."""
        moves, below = [], 0
        for width in self._widths:
            moves.append((room * self._rows * below, wanted * self._rows * below, steps * self._rows * width))
            below += width
        # Source and target may be one buffer, so no layer may land on one that has yet to move.
        for start, goal, size in moves if wanted < room else reversed(moves):
            target[goal:goal + size] = source[start:start + size]

    def first(self, name, steps):
        """One buffer's values at the first steps."""
        return self.buffers[name][:steps * self._rows * self._sizes[name]]
