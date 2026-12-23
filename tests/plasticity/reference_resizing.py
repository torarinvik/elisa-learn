"""How a network's layer gets other neurons, written out in Python to compare the library's way with."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from elisa_learn import MultilayerGLE
from elisa_learn._initialization import initial_weights

Row = Sequence[float]
Picks = Sequence["int | None"]


def _picked(values: Row, width: int, rows: Picks, columns: Picks, new: float = 0.0) -> list[float]:
    """Some rows and columns of a matrix `width` wide, with `new` in those that are None."""
    return [new if row is None or column is None else values[row * width + column] for row in rows for column in columns]


def _moved(entry: dict[str, Any], rows: Picks, columns: Picks) -> dict[str, Any]:
    """A layer's checkpoint with other outputs and inputs."""
    batch, inputs, outputs = range(entry["batch"]), entry["inputs"], entry["outputs"]
    moved = {**entry, "outputs": len(rows), "inputs": len(columns), "weights": _picked(entry["weights"], inputs, rows, columns),
             "bias": _picked(entry["bias"], 1, rows, (0,))}
    for name in ("soma", "error_state", "rates", "errors", "error_slope"):
        if name in entry:
            moved[name] = _picked(entry[name], outputs, batch, rows)
    if "feedback" in entry:
        moved["feedback"] = _picked(entry["feedback"], inputs, batch, columns)
    for name in ("backward_weights", "aligned_weights"):
        if name in entry:
            moved[name] = _picked(entry[name], outputs, columns, rows)
    for name in ("tau_m", "tau_r"):
        if name in entry:
            moved[name] = _picked(entry[name], 1, rows, (0,), sum(entry[name]) / outputs)
    for name, new in (("velocity", 0.0), ("second_moment", 0.0), ("plasticity", 1.0)):
        if name in entry:
            weights, biases = entry[name][:inputs * outputs], entry[name][inputs * outputs:]
            moved[name] = _picked(weights, inputs, rows, columns, new) + _picked(biases, 1, rows, (0,), new)
    return moved


def reference_resized(network: MultilayerGLE, position: int, neurons: Sequence[int], *, added: int, seed: int) -> MultilayerGLE:
    """What `resized` promises, for a layer counted from the first."""
    checkpoint: Any = network.state_dict()
    entries, rows, copies = checkpoint["layers"], [*neurons, *[None] * added], Counter(neurons)
    entries[position] = entry = _moved(entries[position], rows, range(entries[position]["inputs"]))
    if position + 1 < len(entries):
        if added:
            drawn = initial_weights(added, entry["inputs"], scheme="glorot", scale=None, seed=seed)
            entry["weights"][len(neurons) * entry["inputs"]:] = [weight for row in drawn for weight in row]
        above = entries[position + 1] = _moved(entries[position + 1], range(entries[position + 1]["outputs"]), rows)
        shares = [1.0 if row is None else 1.0 / copies[row] for row in rows]
        above["weights"] = [weight * shares[place % len(rows)] for place, weight in enumerate(above["weights"])]
        for name in ("backward_weights", "aligned_weights"):
            if name in above:
                above[name] = [weight * shares[place // above["outputs"]] for place, weight in enumerate(above[name])]
    return MultilayerGLE.from_state_dict(checkpoint)
