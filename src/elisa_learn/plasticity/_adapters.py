"""Small sets of gates that fit one network to several contexts."""

from __future__ import annotations

from array import array

from .._credit._buffers import zeros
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
        self.tables = {layer: array("f", [1.0]) * (self._contexts * sizes[layer]) for layer in chosen}
        self._rows = array("I")

    def gates(self, contexts):
        """The gates for rows in these contexts, for the trainer's forward() or rows()."""
        rows = array("I", contexts)
        if not rows or max(rows) >= self._contexts:
            raise ValueError("contexts must number those the adapters have")
        self._rows = rows
        gates = {}
        for layer, table in self.tables.items():
            gates[layer] = zeros(len(rows) * (len(table) // self._contexts))
            _cpu_backend().gather_rows(table, rows, 1, gates[layer])
        return gates

    def learn(self, eta):
        """Move the gates along what the trainer's latest backward() asked of them, averaged over the rows."""
        for layer, table in self.tables.items():
            asked = self._trainer.gate_signals(layer)
            _cpu_backend().scale_values(asked, eta / len(self._rows))
            _cpu_backend().put_back_rows(asked, self._rows, 1, array("f"), table)

    def copy_context(self, source, target):
        """Start one context from what another learned."""
        for table in self.tables.values():
            width = len(table) // self._contexts
            table[target * width:(target + 1) * width] = table[source * width:(source + 1) * width]
