"""Networks that grow and shrink with what they have to learn."""

from __future__ import annotations

from array import array
from random import Random
from typing import TYPE_CHECKING

from .._callers import Closed
from .._credit._buffers import flat, zeros
from .._handles import Handle, done
from .._layers import DenseGLE
from .._library_calls import lend, quick, real, sizing, whole
from .._network import MultilayerGLE
from .._owned import MOMENTS, at_home

if TYPE_CHECKING:
    from collections.abc import Sequence

    from typing_extensions import Self

    from .._credit._signal_trainer import SignalTrainer
    from .._types import FilePath, Numbers, Seed
    from ..networks._dense_network import DenseNetwork


def _room_for(network: MultilayerGLE, position: int, width: int) -> MultilayerGLE:
    """A network at rest like this one, but with so many neurons in one layer, for the library to fill in."""
    def room(place: int, layer: DenseGLE) -> DenseGLE:
        inputs, outputs = width if place == position + 1 else layer.inputs, width if place == position else layer.outputs
        nothing, ones = zeros(inputs * outputs), array("f", (1.0,)) * outputs
        return DenseGLE(layer.batch, inputs, outputs, nothing, activation=layer.activation, eta_scale=layer.eta_scale,
                        tau_m=None if layer.tau_m is None else ones, tau_r=None if layer.tau_r is None else ones,
                        backward_weights=None if layer.backward_weights is None else nothing,
                        learns_time_constants=layer.time_state is not None, plasticity=1.0 if len(layer.plasticity) else None)

    return MultilayerGLE([room(place, layer) for place, layer in enumerate(network._layers)])


def resized(network: MultilayerGLE, layer: int, neurons: Sequence[int], *, added: int = 0,
            seed: Seed | None = None) -> MultilayerGLE:
    """A copy of a network in which a layer has only the neurons listed, and then `added` new ones.

    A hidden layer's new neurons read what is below by fresh weights, and
    nothing above heeds them yet, so they leave the network's answers as
    they were. A neuron listed more than once is copied, and its copies
    share its weights above. New neurons of the last layer answer zero.
    """
    if network.device != "cpu":
        changed = resized(MultilayerGLE.from_state_dict(network.state_dict()), layer, neurons, added=added, seed=seed)
        return MultilayerGLE.from_state_dict(changed.state_dict(), device=network.device)
    position = range(len(network._layers))[layer]
    if not len(neurons) + added or not all(0 <= neuron < network._layers[position].outputs for neuron in neurons):
        raise ValueError("neurons must list neurons of the layer, and some must be left")
    if any(own.time_state is not None for own in network._layers[position:position + 2]):
        raise ValueError("a layer that learns its time constants keeps its neurons")
    drawn = seed if isinstance(seed, int) and 0 <= seed < 2**64 else Random(seed).getrandbits(64)
    changed = _room_for(network, position, len(neurons) + added)
    done(quick("network_resize")(*_lent(network), *_lent(changed, _moments(network)), whole(position), *lend(array("I", neurons)),
                                 whole(drawn)))
    return changed


def _moments(network: MultilayerGLE) -> int:
    return at_home(network).counts[MOMENTS]


def _lent(network: MultilayerGLE, moments: int = 0) -> tuple[object, ...]:
    """The network, as the library takes it."""
    own: DenseNetwork = at_home(network, moments).arrays()
    return *lend(own._counts), *lend(own._cells)


class AdaptiveCapacity(Closed):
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
        self._on(trainer, layer)
        if not 1 <= least <= most or grow < 1 or settle < 1:
            raise ValueError("AdaptiveCapacity needs 1 <= least <= most, and to grow and settle by at least one")
        self._handle = Handle("growth", *_lent(trainer.network), whole(layer), real(good), whole(least), whole(most), whole(grow),
                              real(idle), real(gain), whole(settle), whole(seed))

    def _on(self, trainer: SignalTrainer, layer: int) -> None:
        if trainer.network.device != "cpu" or not 0 <= layer < len(trainer.network._layers) - 1:
            raise ValueError("AdaptiveCapacity changes a hidden layer of a network on the CPU")
        self.trainer, self.layer = trainer, layer

    @classmethod
    def load(cls, path: FilePath, trainer: SignalTrainer) -> Self:
        """What a file holds of a layer, for a trainer of the network it was in. New neurons that were on trial still are."""
        capacity = cls.__new__(cls)
        capacity._handle = Handle.load("growth", path)
        capacity._on(trainer, sizing("growth_layer")(capacity._handle.number))
        if not sizing("growth_follows")(capacity._handle.number, *_lent(trainer.network)):
            raise ValueError("the file is about a network with other layers")
        return capacity

    def save(self, path: FilePath) -> None:
        """Keep what is known of the layer in a file, for load(). Keep the network too."""
        self._handle.save(path)

    @property
    def width(self) -> int:
        """How many neurons the layer has."""
        return self.trainer.network._layers[self.layer].outputs

    @property
    def worth(self) -> array[float]:
        """How much the layer above would miss each neuron."""
        worth = zeros(self.width)
        done(quick("growth_worth")(self._handle.number, *_lent(self.trainer.network), *lend(worth)))
        return worth

    def observe(self, error: float | Numbers) -> bool:
        """Take in the error of the lesson just learned from. Return whether the layer changed."""
        network, width = self.trainer.network, self.width
        rates = self.trainer.rates(self.layer).cast("B").cast("f")
        rows = getattr(self.trainer, "_count", None)
        rates = rates if rows is None else rates[:rows * width]
        errors = array("f", [error]) if isinstance(error, (int, float)) else flat(error)
        change, kept = array("Q", (0, 0)), array("I", bytes(4 * width))
        try:
            done(quick("growth_judge")(self._handle.number, *_lent(network), *lend(rates), *lend(errors), *lend(change), *lend(kept)))
        except ValueError as failure:
            raise ValueError("the trainer's rates do not fit the layer") from failure
        staying, added = change
        if staying == width and not added:
            return False
        changed = _room_for(network, self.layer, staying + added)
        done(quick("growth_carry")(self._handle.number, *_lent(network), *_lent(changed, _moments(network)), *lend(kept[:staying])))
        network._take_over(changed)
        self.trainer.refit()
        return True
