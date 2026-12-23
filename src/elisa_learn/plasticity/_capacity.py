"""Networks that grow and shrink with what they have to learn."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, Any, Literal, cast

from .._credit._buffers import copied, flat, zeros
from .._initialization import initial_weights
from .._layers import _cpu_backend
from .._network import MultilayerGLE

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .._credit._signal_trainer import SignalTrainer
    from .._layers import DenseGLE
    from .._types import LayerState, LentRecord, Numbers, Seed

# How the native code marks a neuron that is new, and what it says is to be done with a layer.
_NEW = 0xFFFFFFFF
_STAY, _KEEP = 0, 1


def _picked(values: Numbers, width: int, rows: array[int], columns: array[int], new: float = 0.0) -> array[float]:
    """Some rows and columns of a matrix `width` wide, with `new` in those that it does not have."""
    picked = zeros(len(rows) * len(columns))
    if not _cpu_backend().pick_values(copied(values), width, rows, columns, new, picked):
        raise ValueError("a checkpoint's values must fit its layers")
    return picked


def _moved(state: LayerState, rows: array[int], columns: array[int]) -> LayerState:
    """A layer's checkpoint with other outputs (rows of its weights) and inputs (columns). _NEW stands for new ones."""
    entry: dict[str, Any] = {**state}
    batch, inputs, outputs = entry["batch"], entry["inputs"], entry["outputs"]
    samples, one = _places(batch), _places(1)
    layouts: dict[str, Any] = dict.fromkeys(("soma", "error_state", "rates", "errors", "error_slope"), (outputs, samples, rows))
    layouts.update(dict.fromkeys(("backward_weights", "aligned_weights"), (outputs, columns, rows)),
                   weights=(inputs, rows, columns), bias=(1, rows, one), feedback=(inputs, samples, columns))
    moved = dict(entry, inputs=len(columns), outputs=len(rows))
    moved.update({name: _picked(entry[name], *layout).tolist() for name, layout in layouts.items() if name in entry})
    for name in ("tau_m", "tau_r"):
        if name in entry:
            average = _cpu_backend().average_values(copied(entry[name]))
            moved[name] = _picked(entry[name], 1, rows, one, average).tolist()
    # Whatever is new may change freely.
    for name, new in (("velocity", 0.0), ("second_moment", 0.0), ("plasticity", 1.0)):
        if name in entry:
            weights, biases = entry[name][:inputs * outputs], entry[name][inputs * outputs:]
            moved[name] = (_picked(weights, inputs, rows, columns, new) + _picked(biases, 1, rows, one, new)).tolist()
    return cast("LayerState", moved)  # it has the fields that `state` has


def _places(count: int) -> array[int]:
    return array("I", range(count))


def resized(network: MultilayerGLE, layer: int, neurons: Sequence[int], *, added: int = 0,
            seed: Seed | None = None) -> MultilayerGLE:
    """A copy of a network in which a layer has only the neurons listed, and then `added` new ones.

    A hidden layer's new neurons read what is below by fresh weights, and
    nothing above heeds them yet, so they leave the network's answers as
    they were. A neuron listed more than once is copied, and its copies
    share its weights above. New neurons of the last layer answer zero.
    """
    checkpoint = network.state_dict()
    entries = checkpoint["layers"]
    position = range(len(entries))[layer]
    if not len(neurons) + added or not all(0 <= neuron < entries[position]["outputs"] for neuron in neurons):
        raise ValueError("neurons must list neurons of the layer, and some must be left")
    if any("time_state" in entry for entry in entries[position:position + 2]):
        raise ValueError("a layer that learns its time constants keeps its neurons")
    kept = array("I", neurons)
    rows = kept + array("I", [_NEW]) * added
    entries[position] = entry = _moved(entries[position], rows, _places(entries[position]["inputs"]))
    if position + 1 == len(entries):
        return MultilayerGLE.from_state_dict(checkpoint, device=network.device)
    if added:
        drawn = initial_weights(added, entry["inputs"], scheme="glorot", scale=None, seed=seed)
        entry["weights"][len(kept) * entry["inputs"]:] = [weight for row in drawn for weight in row]
    above = entries[position + 1]
    entries[position + 1] = above = _moved(above, _places(above["outputs"]), rows)
    name: Literal["weights", "backward_weights", "aligned_weights"]
    for name in ("weights", "backward_weights", "aligned_weights"):
        # Weights run along the neurons, and the feedback's across them.
        if name in above:
            shared, across = copied(above[name]), name != "weights"  # type: ignore[typeddict-item]  # it is there
            _cpu_backend().share_copies(shared, above["outputs"] if across else len(rows), kept, across)
            above[name] = shared.tolist()
    return MultilayerGLE.from_state_dict(checkpoint, device=network.device)


class AdaptiveCapacity:
    """Give a hidden layer more neurons where its network cannot learn on, and take away those that do nothing.

    trainer is a SignalTrainer or RowTrainer on the CPU. After each of its
    lessons call observe() with the error it made. Once the error has
    stopped falling, neurons that are worth less than `idle` times the
    average to the layer above are dropped, and their average activity goes
    into its biases. If the error is above `good` even so, the layer gets
    `grow` new ones. When new ones have not lowered the error by `gain` of
    it, they are taken out again, and no more are tried until the error has
    risen by half.

    The trainer's network changes in place, so make anything else that
    follows its weights, such as a Protection, anew when observe() returns True.
    """
    trainer: SignalTrainer
    layer: int

    def __init__(self, trainer: SignalTrainer, layer: int = 0, *, good: float = 0.0, least: int = 1, most: int = 256,
                 grow: int = 8, idle: float = 0.02, gain: float = 0.1, settle: int = 100, seed: int = 0) -> None:
        layers = trainer.network._layers
        if trainer.network.device != "cpu" or not 0 <= layer < len(layers) - 1:
            raise ValueError("AdaptiveCapacity changes a hidden layer of a network on the CPU")
        if not 1 <= least <= most or grow < 1 or settle < 1:
            raise ValueError("AdaptiveCapacity needs 1 <= least <= most, and to grow and settle by at least one")
        self.trainer, self.layer, self._seed = trainer, layer, seed
        rule: LentRecord = {"good": good, "least": least, "most": most, "grow": grow, "idle": idle, "gain": gain, "settle": settle}
        self._kept = array("I", bytes(4 * max(most, self.width)))
        self._state = array("d", bytes(8 * _cpu_backend().capacity_cells(len(self._kept))))
        _cpu_backend().capacity_begin(self._state, rule, self.width)

    @property
    def width(self) -> int:
        """How many neurons the layer has."""
        return self.trainer.network._layers[self.layer].outputs

    @property
    def worth(self) -> array[float]:
        """How much the layer above would miss each neuron."""
        worth = zeros(self.width)
        _cpu_backend().capacity_weigh(self._state, self._above.weights, worth)
        return worth

    @property
    def _above(self) -> DenseGLE:
        return self.trainer.network._layers[self.layer + 1]

    def observe(self, error: float | Numbers) -> bool:
        """Take in the error of the lesson just learned from. Return whether the layer changed."""
        rates = self.trainer.rates(self.layer).cast("B").cast("f")
        rows = getattr(self.trainer, "_count", None)
        rates = rates if rows is None else rates[:rows * self.width]
        errors = array("f", [error]) if isinstance(error, (int, float)) else flat(error)
        change = _cpu_backend().capacity_observe(self._state, rates, errors, self._above.weights, self._kept)
        if change is None:
            raise ValueError("the trainer's rates do not fit the layer")
        if change["step"] == _STAY:
            return False
        if change["step"] == _KEEP:
            # The layer above has what the others did on average.
            kept = self._kept[:change["count"]]
            _cpu_backend().capacity_absorb(self._state, kept, self._above.weights, self._above.bias)
            network = resized(self.trainer.network, self.layer, kept)
        else:
            self._seed += 1
            network = resized(self.trainer.network, self.layer, range(self.width), added=change["count"],
                              seed=self._seed)
        self.trainer.network._take_over(network)
        self.trainer.refit()
        _cpu_backend().capacity_moved(self._state, self.width)
        return True
