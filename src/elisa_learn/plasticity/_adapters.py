"""Small sets of gates that fit one network to several contexts."""

from __future__ import annotations

from array import array
from operator import index
from typing import TYPE_CHECKING, SupportsIndex, TypedDict

from .._arguments import _finite_fp32
from .._credit._buffers import _PackedGates, flat, zeros
from .._credit._row_trainer import RowTrainer
from .._layers import _cpu_backend

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .._credit._signal_trainer import SignalTrainer
    from .._types import Lent, Lessons, Numbers
    from ..objectives._objective import Objective


class _Table(TypedDict):
    """A layer's gates, a row for each context, and where they go in a row of all the layers' gates."""
    offset: int
    width: int
    values: Lent


class ContextAdapters:
    """Fit a network to each of several contexts by gates of that context's own.

    trainer is a SignalTrainer or RowTrainer. Every context has a gate for
    each value the network's layers read, or only the layers named, and all
    gates start at one. Run the trainer with gates(contexts) and, after its
    backward(), call learn(), which moves only the gates of the contexts
    seen. The network's weights can stay as they are or learn too.
    """

    def __init__(self, trainer: SignalTrainer, contexts: int, *, layers: Iterable[int] | None = None) -> None:
        sizes = [layer.inputs for layer in trainer.network._layers]
        chosen = range(len(sizes)) if layers is None else sorted(range(len(sizes))[layer] for layer in layers)
        if contexts < 1 or not chosen:
            raise ValueError("ContextAdapters need contexts, and layers to fit to them")
        self._trainer, self._contexts = trainer, int(contexts)
        self._widths = {layer: sizes[layer] for layer in chosen}
        self.tables: dict[int, array[float]] = {
            layer: array("f", [1.0]) * (self._contexts * width) for layer, width in self._widths.items()}
        self._row_width = sum(sizes)
        self._bindings: dict[int, _Table] = {
            layer: {"offset": sum(sizes[:layer]), "width": width, "values": self.tables[layer]}
            for layer, width in self._widths.items()
        }
        self._packed = tuple(self._bindings.values())
        self._rows = array("I")

    def _check_tables(self) -> None:
        for layer, width in self._widths.items():
            if layer not in self.tables or len(self.tables[layer]) != self._contexts * width:
                raise ValueError("gate table must contain one complete row per context")
            self._bindings[layer]["values"] = self.tables[layer]

    def gates(self, contexts: Iterable[int]) -> dict[int, array[float]]:
        """The gates for rows in these contexts, for the trainer's forward() or rows()."""
        rows = array("I", contexts)
        if not rows or max(rows) >= self._contexts:
            raise ValueError("contexts must number those the adapters have")
        self._check_tables()
        gates = {}
        for layer, width in self._widths.items():
            table = self.tables[layer]
            gates[layer] = zeros(len(rows) * width)
            if not _cpu_backend().gather_rows(table, rows, 1, gates[layer]):
                raise ValueError("gate table does not match the requested contexts")
        self._rows = rows
        return gates

    def packed_gates(self, contexts: Iterable[int]) -> _PackedGates:
        """Gather one gate buffer for this trainer's next forward() or rows() call."""
        rows = array("I", contexts)
        self._check_tables()
        values = zeros(len(rows) * self._row_width)
        if not _cpu_backend().gather_contexts(self._packed, rows, values, self._row_width):
            raise ValueError("contexts must number those the adapters have")
        self._rows = rows
        return _PackedGates(self._trainer, len(rows), values)

    def learn(self, eta: float) -> None:
        """Move the gates along what the trainer's latest backward() asked of them, averaged over the rows."""
        self._check_tables()
        signals = self._trainer._gate_signals
        if not signals:
            raise RuntimeError("run forward() with gates, and then backward(), first")
        if not self._rows or not _cpu_backend().adapt_contexts(
            self._packed, self._rows, signals, self._row_width, self._trainer._gate_signal_scale, eta / len(self._rows)
        ):
            raise ValueError("gate signals must match the most recent context rows")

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
        self._check_tables()
        _finite_fp32(eta, "eta")
        network = trainer.network
        practice: Lessons = {"rows": batch, "count": trainer._batch, "threads": trainer._threads, "seed": 0, "shuffled": False}
        losses = array("d", [0.0]) * (len(rows) // batch)
        completed = _cpu_backend().fit_contexts(
            *network._cpu_bindings(trainer._timing["dt"]), self._packed, rows, frames, wanted,
            objective._goal(), practice, eta, losses,
        )
        if completed:
            network._steps += completed
            network._block_learner.continues = False
            self._rows = array("I")
        if completed != len(losses):
            raise ValueError(f"context fitting stopped after {completed} of {len(losses)} batches")
        return losses

    def copy_context(self, source: int, target: int) -> None:
        """Start one context from what another learned."""
        if not (0 <= source < self._contexts and 0 <= target < self._contexts):
            raise ValueError("source and target must name existing contexts")
        self._check_tables()
        for layer, width in self._widths.items():
            table = self.tables[layer]
            table[target * width:(target + 1) * width] = table[source * width:(source + 1) * width]
