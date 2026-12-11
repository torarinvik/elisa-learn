"""Networks that grow and shrink with what they have to learn."""

from __future__ import annotations

from array import array
from collections import Counter
from operator import mul

from .._credit._buffers import copied, zeros
from .._initialization import initial_weights
from .._layers import _cpu_backend
from .._network import MultilayerGLE
from ..exploration import LearningProgress

_NONE = 0xFFFFFFFF


def _picked(values, width, rows, columns):
    picked = zeros(len(rows) * len(columns))
    if not _cpu_backend().pick_values(copied(values), width, array("I", rows), array("I", columns), picked):
        raise ValueError("a checkpoint's values must fit its layers")
    return list(picked)


def _moved(entry, rows, columns):
    """A layer's checkpoint with other outputs (rows of its weights) and inputs (columns). _NONE stands for new ones."""
    batch, inputs, outputs = entry["batch"], entry["inputs"], entry["outputs"]
    own, samples = range(outputs), range(batch)
    moved = dict(entry, inputs=len(columns), outputs=len(rows))
    for name in ("velocity", "second_moment", "plasticity"):
        if name in entry:
            first = inputs * outputs
            moved[name] = (_picked(entry[name][:first], inputs, rows, columns)
                           + _picked(entry[name][first:], 1, rows, (0,)))
    moved["weights"] = _picked(entry["weights"], inputs, rows, columns)
    for name in ("bias", "tau_m", "tau_r"):
        if name in entry:
            moved[name] = _picked(entry[name], 1, rows, (0,))
    for name in ("backward_weights", "aligned_weights"):
        if name in entry:
            moved[name] = _picked(entry[name], outputs, columns, rows)
    for name in ("soma", "error_state", "rates", "errors", "error_slope"):
        if name in entry:
            moved[name] = _picked(entry[name], outputs, samples, rows)
    moved["feedback"] = _picked(entry["feedback"], inputs, samples, columns)
    for name in ("tau_m", "tau_r"):
        if name in entry:
            mean = sum(entry[name]) / len(own)
            moved[name] = [mean if row == _NONE else value for row, value in zip(rows, moved[name])]
    if "plasticity" in entry:
        # Whatever is new may change freely.
        shares, width = moved["plasticity"], len(columns)
        for place in range(len(shares)):
            row, column = divmod(place, width) if place < width * len(rows) else (place - width * len(rows), None)
            if rows[row] == _NONE or (column is not None and columns[column] == _NONE):
                shares[place] = 1.0
    return moved


def resized(network, layer, neurons, *, added=0, seed=None):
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
    rows = [*neurons, *(_NONE,) * added]
    entries[position] = entry = _moved(entries[position], rows, range(entries[position]["inputs"]))
    if position + 1 == len(entries):
        return MultilayerGLE.from_state_dict(checkpoint, device=network.device)
    if added:
        drawn = initial_weights(added, entry["inputs"], scheme="glorot", scale=None, seed=seed)
        entry["weights"][len(neurons) * entry["inputs"]:] = [weight for row in drawn for weight in row]
    above = entries[position + 1]
    entries[position + 1] = above = _moved(above, range(above["outputs"]), rows)
    copies = Counter(neurons)
    if any(count > 1 for count in copies.values()):
        shares = [1.0 / copies[row] if row in copies else 1.0 for row in rows]
        for name in ("weights", "backward_weights", "aligned_weights"):
            # Weights run along the neurons, and the feedback's across them.
            if name in above:
                wide = len(rows) if name == "weights" else above["outputs"]
                above[name] = [value * shares[place % wide if name == "weights" else place // wide]
                               for place, value in enumerate(above[name])]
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

    # How fast averages follow, and how far the error must rise before growing is worth another try.
    _FOLLOW, _RISE = 0.05, 1.5

    def __init__(self, trainer, layer=0, *, good=0.0, least=1, most=256, grow=8, idle=0.02, gain=0.1, settle=100,
                 seed=0):
        layers = trainer.network._layers
        if trainer.network.device != "cpu" or not 0 <= layer < len(layers) - 1:
            raise ValueError("AdaptiveCapacity changes a hidden layer of a network on the CPU")
        if not 1 <= least <= most or grow < 1 or settle < 1:
            raise ValueError("AdaptiveCapacity needs 1 <= least <= most, and to grow and settle by at least one")
        self.trainer, self.layer = trainer, layer
        self._good, self._bounds, self._grow = good, (least, most), grow
        self._idle, self._gain, self._settle = idle, gain, settle
        self._seed, self._full = seed, None
        # The error and the width before the latest growth, while it is on trial.
        self._trial = None
        self._start_over()

    def _start_over(self):
        self._progress = LearningProgress()
        self._habits = dict(means=zeros(self.width), squares=zeros(self.width))
        self._seen = 0

    @property
    def width(self):
        """How many neurons the layer has."""
        return self.trainer.network._layers[self.layer].outputs

    @property
    def worth(self):
        """How much the layer above would miss each neuron."""
        worth = zeros(self.width)
        above = self.trainer.network._layers[self.layer + 1]
        _cpu_backend().weigh_neurons(self._habits, above.weights, worth)
        return worth

    def observe(self, error):
        """Take in the error of the lesson just learned from. Return whether the layer changed."""
        rates = self.trainer.rates(self.layer).cast("B").cast("f")
        rows = getattr(self.trainer, "_count", None)
        rates = rates if rows is None else rates[:rows * self.width]
        self._seen += 1
        _cpu_backend().follow_neurons(self._habits, rates, max(self._FOLLOW, 1.0 / self._seen))
        self._progress.observe(error)
        if self._progress.verdict(low=self._good, settle=self._settle) == "learn":
            return False
        return self._reconsider(self._progress.error())

    def _reconsider(self, error):
        width = self.width
        if self._trial is not None:
            before, old = self._trial
            self._trial = None
            if error > (1.0 - self._gain) * before:
                # What was added was no use.
                self._full = before
                self._take_out(sorted(sorted(range(width), key=self.worth.__getitem__)[old - width:]))
                return True
            self._full = None
        if self._drop_idle():
            return True
        if self._full is not None and error > self._RISE * self._full:
            self._full = None
        if error > self._good and self._full is None and width < self._bounds[1]:
            self._trial = error, width
            added = min(self._grow, self._bounds[1] - width)
            self._seed += 1
            self._move_to(resized(self.trainer.network, self.layer, range(width), added=added, seed=self._seed))
            return True
        self._start_over()
        return False

    def _drop_idle(self):
        worth, least = self.worth, self._bounds[0]
        bar = self._idle * sum(worth) / len(worth)
        ranked = sorted(range(len(worth)), key=worth.__getitem__, reverse=True)
        kept = sorted(neuron for place, neuron in enumerate(ranked) if place < least or worth[neuron] > bar)
        if len(kept) == len(worth):
            return False
        self._take_out(kept)
        return True

    def _take_out(self, kept):
        """Keep only these neurons, and let the layer above have what the others did on average."""
        above = self.trainer.network._layers[self.layer + 1]
        gone = array("f", self._habits["means"])
        for neuron in kept:
            gone[neuron] = 0.0
        for output in range(above.outputs):
            own = above.weights[output * above.inputs:(output + 1) * above.inputs]
            above.bias[output] += sum(map(mul, own, gone))
        self._move_to(resized(self.trainer.network, self.layer, kept))

    def _move_to(self, network):
        self.trainer.network._take_over(network)
        self.trainer.refit()
        self._start_over()
