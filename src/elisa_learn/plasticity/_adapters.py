"""Small sets of gates that fit one network to several contexts."""

from __future__ import annotations

from array import array

from .._credit._buffers import _PackedGates, zeros
from .._layers import _cpu_backend


class ContextAdapters:
    """Fit a network to each of several contexts by gates of that context's own.

    trainer is a SignalTrainer or RowTrainer. Every context has a gate for
    each value the network's layers read, or only the layers named, and all
    gates start at one. Run the trainer with gates(contexts) and, after its
    backward(), call learn(), which moves only the gates of the contexts
    seen. The network's weights can stay as they are or learn too.
    """

    def __init__(self, trainer, contexts, *, layers=None):
        sizes = [layer.inputs for layer in trainer.network._layers]
        chosen = range(len(sizes)) if layers is None else sorted(range(len(sizes))[layer] for layer in layers)
        if contexts < 1 or not chosen:
            raise ValueError("ContextAdapters need contexts, and layers to fit to them")
        self._trainer, self._contexts = trainer, int(contexts)
        self._widths = {layer: sizes[layer] for layer in chosen}
        self.tables = {layer: array("f", [1.0]) * (self._contexts * width) for layer, width in self._widths.items()}
        self._row_width = sum(sizes)
        self._bindings = {
            layer: {"offset": sum(sizes[:layer]), "width": width, "values": self.tables[layer]}
            for layer, width in self._widths.items()
        }
        self._packed = tuple(self._bindings.values())
        self._rows = array("I")

    def _check_tables(self):
        for layer, width in self._widths.items():
            if layer not in self.tables or len(self.tables[layer]) != self._contexts * width:
                raise ValueError("gate table must contain one complete row per context")
            self._bindings[layer]["values"] = self.tables[layer]

    def gates(self, contexts):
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

    def packed_gates(self, contexts) -> _PackedGates:
        """Gather one gate buffer for this trainer's next forward() or rows() call."""
        rows = array("I", contexts)
        self._check_tables()
        values = zeros(len(rows) * self._row_width)
        if not _cpu_backend().gather_contexts(self._packed, rows, values, self._row_width):
            raise ValueError("contexts must number those the adapters have")
        self._rows = rows
        return _PackedGates(self._trainer, len(rows), values)

    def learn(self, eta):
        """Move the gates along what the trainer's latest backward() asked of them, averaged over the rows."""
        self._check_tables()
        signals = self._trainer._gate_signals
        if not signals:
            raise RuntimeError("run forward() with gates, and then backward(), first")
        if not self._rows or not _cpu_backend().adapt_contexts(
            self._packed, self._rows, signals, self._row_width, self._trainer._gate_signal_scale, eta / len(self._rows)
        ):
            raise ValueError("gate signals must match the most recent context rows")

    def copy_context(self, source, target):
        """Start one context from what another learned."""
        if not (0 <= source < self._contexts and 0 <= target < self._contexts):
            raise ValueError("source and target must name existing contexts")
        self._check_tables()
        for layer, width in self._widths.items():
            table = self.tables[layer]
            table[target * width:(target + 1) * width] = table[source * width:(source + 1) * width]
