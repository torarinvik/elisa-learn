"""Imagined steps of a network that stays as it is, made by the native library."""

from __future__ import annotations

from array import array
from struct import Struct
from typing import TYPE_CHECKING, Any, NamedTuple

from .._arguments import _matrix

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from .._network import MultilayerGLE

_EMPTY = array("f")


class Imagined(NamedTuple):
    """Where one branch has got to: its membrane potentials, and the rates its forecasts are read from."""

    state: bytes
    activity: tuple[Any, ...]


class _RolloutBatch:
    """Branches from a live batch-one network. States hold every layer's membrane potentials, first layer first."""

    def __init__(self, network: MultilayerGLE, timing: Mapping[str, float], *, capture_hidden: bool = False) -> None:
        from .._layers import _cpu_backend

        self._backend = _cpu_backend()
        self._network = network
        self._timing = timing["dt"], timing["tau_m"], timing["tau_r"]
        self._shapes = tuple((layer.inputs, layer.outputs) for layer in network._layers)
        self._neurons = sum(outputs for _, outputs in self._shapes)
        self._rates = Struct(f"={self._shapes[-1][1]}f")
        self._hidden = Struct(f"={self._shapes[-2][1]}f") if capture_hidden else None
        self._bound: tuple[Any, Any] = (), ()

    def start(self) -> Imagined:
        """Read the live row without advancing it."""
        live = self._network._layers
        if tuple((layer.inputs, layer.outputs) for layer in live) != self._shapes:
            raise RuntimeError("predictor layer shapes changed; make a new planner")
        if any(layer.backward_weights is not None for layer in live):
            raise ValueError("planning expects a forward-only successor predictor")
        self._bound = self._network._cpu_bindings(self._timing[0])
        rates = tuple(live[-1].rates)
        return Imagined(b"".join(bytes(layer.soma) for layer in live),
                        rates if self._hidden is None else (tuple(live[-2].rates), rates))

    def advance(self, observations: Sequence[Iterable[float]], parents: Iterable[bytes]) -> list[Imagined]:
        """Show each parent state one observation, and return where each of them gets to."""
        rows = len(observations)
        inputs = _matrix(observations, rows, self._shapes[0][0], "imagined observations")
        states = array("f", bytes(4 * rows * self._neurons))
        rates = array("f", bytes(rows * self._rates.size))
        hidden = _EMPTY if self._hidden is None else array("f", bytes(rows * self._hidden.size))
        given = array("f", b"".join(parents))
        if not self._backend.imagine(*self._bound, given, inputs, rows, *self._timing, states, hidden, rates):
            raise RuntimeError("the CPU backend refused the imagined batch")
        packed, size = states.tobytes(), 4 * self._neurons
        activities = self._rates.iter_unpack(rates)
        if self._hidden is not None:
            activities = zip(self._hidden.iter_unpack(hidden), activities)
        return [Imagined(packed[start:start + size], activity)
                for start, activity in zip(range(0, len(packed), size), activities)]
