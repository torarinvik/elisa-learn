"""Small sets of gates that fit one network to several contexts."""

from __future__ import annotations

from array import array
from ctypes import Structure, byref, c_double, c_uint32, c_uint64
from operator import index
from types import MappingProxyType
from typing import TYPE_CHECKING, SupportsIndex

from .._arguments import _finite_fp32
from .._callers import Closed
from .._credit._buffers import _PackedGates, flat, zeros
from .._credit._row_trainer import RowTrainer
from .._handles import Handle, done
from .._library_calls import choice, fields, lend, quick, real, whole
from .._owned import at_home

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from typing_extensions import Self

    from .._credit._signal_trainer import SignalTrainer
    from .._types import FilePath, Goal, Numbers
    from ..objectives._objective import Objective


class _Goal(Structure):
    """`ElisaLearnGoal`."""

    _fields_ = [*fields(c_uint32, "aim", "any_right"), *fields(c_uint64, "parts"), *fields(c_double, "weight", "floor", "even")]


def _aim(goal: Goal) -> _Goal:
    return _Goal(goal["aim"], goal["any_right"], goal["parts"], goal["weight"], goal["floor"], goal["even"])


class ContextAdapters(Closed):
    """Fit a network to each of several contexts by gates of that context's own.

    trainer is a SignalTrainer or RowTrainer. Every context has a gate for
    each value the network's layers read, or only the layers named, and all
    gates start at one. Run the trainer with gates(contexts) and, after its
    backward(), call learn(), which moves only the gates of the contexts
    seen. The network's weights can stay as they are or learn too.
    """

    def __init__(self, trainer: SignalTrainer, contexts: int, *, layers: Iterable[int] | None = None) -> None:
        count = len(trainer.network._layers)
        chosen = range(count) if layers is None else sorted(range(count)[layer] for layer in layers)
        if contexts < 1 or not chosen:
            raise ValueError("ContextAdapters need contexts, and layers to fit to them")
        self._hold(trainer, Handle("fitting", *lend(at_home(trainer.network).arrays()._counts), whole(int(contexts)),
                                   *lend(array("Q", chosen))))

    def _hold(self, trainer: SignalTrainer, handle: Handle) -> None:
        self._trainer, self._handle = trainer, handle
        gates, chosen, widths = handle.lent("fQQ")
        self._row_width = sum(widths)
        contexts = len(gates) // sum(widths[layer] for layer in chosen)
        tables, first = {}, 0
        for layer in chosen:
            tables[layer] = gates[first:first + contexts * widths[layer]]
            first += contexts * widths[layer]
        # Where each chosen layer's gates are in a row of all layers' gates.
        self._places = {layer: (sum(widths[:layer]), widths[layer]) for layer in chosen}
        self._tables = MappingProxyType(tables)

    @classmethod
    def load(cls, path: FilePath, trainer: SignalTrainer) -> Self:
        """The gates that a file holds, for a trainer of the same network."""
        adapters = cls.__new__(cls)
        adapters._hold(trainer, Handle.load("fitting", path))
        if list(adapters._handle.lent("fQQ")[2]) != [layer.inputs for layer in trainer.network._layers]:
            raise ValueError("the file is about a network with other layers")
        return adapters

    def save(self, path: FilePath) -> None:
        """Keep the gates in a file, for load(). Keep the network too."""
        self._handle.save(path)

    @property
    def tables(self) -> Mapping[int, memoryview[float]]:
        """Each fitted layer's gates, a row for each context: live views, which may be written into."""
        return self._tables

    def _gathered(self, contexts: Iterable[int]) -> tuple[int, array[float]]:
        """How many rows these are, and every layer's gates for them."""
        rows = array("I", contexts)
        values = zeros(len(rows) * self._row_width)
        try:
            done(quick("fitting_gather")(self._handle.number, *lend(rows), *lend(values)))
        except ValueError as error:
            raise ValueError("contexts must number those the adapters have") from error
        return len(rows), values

    def gates(self, contexts: Iterable[int]) -> dict[int, array[float]]:
        """The gates for rows in these contexts, for the trainer's forward() or rows()."""
        rows, values = self._gathered(contexts)
        return {layer: values[rows * first:rows * (first + width)] for layer, (first, width) in self._places.items()}

    def packed_gates(self, contexts: Iterable[int]) -> _PackedGates:
        """Gather one gate buffer for this trainer's next forward() or rows() call."""
        rows, values = self._gathered(contexts)
        return _PackedGates(self._trainer, rows, values)

    def learn(self, eta: float) -> None:
        """Move the gates along what the trainer's latest backward() asked of them, averaged over the rows."""
        signals = self._trainer._gate_signals
        if not signals:
            raise RuntimeError("run forward() with gates, and then backward(), first")
        try:
            done(quick("fitting_adapt")(self._handle.number, *lend(signals), real(self._trainer._gate_signal_scale), real(eta)))
        except ValueError as error:
            raise ValueError("gate signals must match the most recent context rows") from error

    def fit(self, inputs: Numbers, targets: Numbers, contexts: Iterable[int], objective: Objective, *,
            batch: SupportsIndex, eta: float) -> array[float]:
        """Fit gates in ordered full batches on a RowTrainer, returning one loss per batch.

        The network and optimizer stay fixed. If a batch fails, earlier updates remain.
        """
        trainer = self._trainer
        if not isinstance(trainer, RowTrainer) or trainer._credit != "reverse":
            raise ValueError("context fitting requires a RowTrainer with reverse credit")
        batch = index(batch)
        rows = contexts if isinstance(contexts, array) and contexts.typecode == "I" else array("I", contexts)
        if batch <= 0 or not rows or len(rows) % batch:
            raise ValueError("contexts must form nonempty complete batches")
        frames, wanted = flat(inputs, "inputs"), flat(targets, "targets")
        if len(frames) != len(rows) * trainer._inputs:
            raise ValueError("inputs must have one row per context")
        _finite_fp32(eta, "eta")
        network, goal = trainer.network, objective._goal()
        own, losses, finished = at_home(network).arrays(), array("d", [0.0]) * (len(rows) // batch), array("Q", (0,))
        try:
            done(quick("fitting_fit")(
                self._handle.number, *lend(own._counts), *lend(own._cells), *lend(rows), byref(_aim(goal)), *lend(goal["precision"]),
                *lend(frames), *lend(wanted), whole(batch), real(eta), choice(trainer._threads), *lend(losses),
                *lend(finished)))
        except ValueError as error:
            raise ValueError(f"context fitting stopped after {finished[0]} of {len(losses)} batches: {error}") from error
        finally:
            if finished[0]:
                network._steps += finished[0]
                network._block_learner.continues = False
        return losses

    def copy_context(self, source: int, target: int) -> None:
        """Start one context from what another learned."""
        try:
            done(quick("fitting_start")(self._handle.number, whole(source), whole(target)))
        except ValueError as error:
            raise ValueError("source and target must name existing contexts") from error
