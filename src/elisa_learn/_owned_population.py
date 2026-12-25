"""Networks of one shape that Elisa Learn's library keeps side by side, behind one number."""

from __future__ import annotations

from array import array
from ctypes import byref, c_float, c_uint64
from itertools import cycle
from types import SimpleNamespace
from typing import TYPE_CHECKING

from ._handles import RUNNING, done
from ._layers import _MODEL_PARTS, _STATE_FIELDS
from ._library_calls import _NOTHING, lend, quick, whole
from ._owned import MOMENTS, Layout, _chunk, _done, _layout, _numbers, _Room, _run, at_home
from .networks._dense_network import EXTRAS, DensePopulation, taken_by

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from typing_extensions import Self

    from ._network import MultilayerGLE
    from ._types import Floats, LayerParts
    from .networks._dense_network import Rule

_PARTS = (*_STATE_FIELDS, *_MODEL_PARTS)
_ALONE = "; train networks of different kinds one by one, or together from Elisa with DenseNetworks::run_together"


class OwnedPopulation:
    """The library's memory of networks that learn together on the CPU, each by its own count of steps."""

    __slots__ = ("arrays", "networks", "_room", "_shape")

    # The networks' counts and cells, live, with the library's calls on them.
    arrays: DensePopulation

    def __init__(self, members: Sequence[MultilayerGLE]) -> None:
        """Copy these networks, which have to be of one kind, into memory of the library's."""
        homes = [at_home(member) for member in members]
        apart, number = array("Q", bytes(24)), array("Q", (0,))
        status = quick("networks_join")(*_numbers(homes), *lend(apart), *lend(number))
        if apart[0]:
            raise ValueError(_difference(members, *apart))
        _done(status)
        self.networks, self._shape = len(homes), homes[0]._shape
        self._keep(number[0])

    @classmethod
    def behind(cls, number: int) -> Self:
        """The network that a function of the library has just made, by its number."""
        own = cls.__new__(cls)
        own.networks = 1
        own._keep(number)
        layers, counts = own.counts[1], own.counts
        own._shape = (counts[0], own.arrays.widths, own.arrays.activations,
                      tuple(tuple(name for name, flag in EXTRAS.items() if held & flag) for held in counts[6 + 2 * layers:6 + 3 * layers]))
        return own

    def templates(self) -> Iterator[SimpleNamespace]:
        """What a checkpoint says of every layer besides its parts."""
        batch, widths, activations, _ = self._shape
        for scale, inputs, outputs, activation in zip(self.scales(), cycle(widths[:-1]), cycle(widths[1:]), cycle(activations)):
            yield SimpleNamespace(batch=batch, inputs=inputs, outputs=outputs, activation=activation, eta_scale=scale)

    def _keep(self, number: int) -> None:
        self._room, found = _Room(number), array("Q", bytes(32))
        _done(quick("network_lend")(whole(number), *lend(found)))
        self.arrays = DensePopulation.lying_in(self._room.view(found[0], found[1], c_uint64, "Q"),
                                               self._room.view(found[2], found[3], c_float, "f"))

    def duplicate(self) -> Self:
        """Memory of its own for the same networks, which go on from where these are."""
        other, number = type(self).__new__(type(self)), array("Q", (0,))
        _done(quick("network_own")(*lend(self.counts), *lend(self.arrays._cells), *lend(number)))
        other.networks, other._shape = self.networks, self._shape
        other._keep(number[0])
        return other

    @property
    def counts(self) -> memoryview[int]:
        return self.arrays._counts  # type: ignore[return-value]  # the library's memory

    @property
    def _placed(self) -> Layout:
        return _layout(*self._shape, self.counts[MOMENTS])

    def taken_by(self, network: int) -> tuple[int, int]:
        """The steps and the Adam steps that a network has taken."""
        return taken_by(self.counts, network)

    def remember(self, moments: int) -> None:
        """Keep at least so many moments from now on. Those that are new start at zero, and views taken before no longer follow."""
        if self.counts[MOMENTS] >= moments:
            return
        former, number = array("Q", (0,)), self._room.number
        _done(quick("network_remember")(whole(number), whole(moments), *lend(former)))
        self._room.number = former[0]
        self._keep(number)

    def train(self, rule: Rule, frames: Floats, targets: Floats) -> array[float] | None:
        """Train each network on its own share of the frames, and answer the losses, or None where the library refused."""
        losses = array("d", bytes(8 * self.networks))
        refused = _run()(*self._room.lent, byref(rule), _chunk(True, 0, False), *lend(frames), *lend(targets), *lend(losses),
                         *_NOTHING)
        if refused == RUNNING:
            done(refused, self._room.number)
        return None if refused else losses

    def take_over(self, arrays: DensePopulation) -> None:
        """Go on as networks of the same shape do that lie in these arrays."""
        self.counts[:], self.arrays._cells[:] = arrays._counts, arrays._cells

    def set_eta_scale(self, position: int, scale: float) -> None:
        """Give layer `position` of every network a new learning-rate scale."""
        layout = self._placed
        self.arrays._cells[layout.scales[position]::layout.cells] = array("f", (scale,)) * self.networks

    def scales(self) -> list[float]:
        """The learning-rate scale of every layer of every network."""
        layout, cells = self._placed, self.arrays._cells
        return [cells[first + scale] for first in range(0, len(cells), layout.cells) for scale in layout.scales]

    def snapshot(self) -> Iterator[LayerParts]:
        """What a checkpoint keeps of every layer of every network, None where a layer has no such part."""
        layout, cells = self._placed, self.arrays._cells
        for first in range(0, len(cells), layout.cells):
            for parts in layout.parts:
                found = {name: cells[first + place.start:first + place.stop] for name, place in parts}
                yield [found.get(name) for name in _PARTS]  # type: ignore[misc]  # in the order of LayerParts


def _difference(members: Sequence[MultilayerGLE], kind: int, network: int, place: int) -> str:
    """What sets a network apart from the first one, as the library tells it."""
    ours, first = members[network]._layers, members[0]._layers
    if kind == 1:
        return f"{_shaped(network)} has batches of {ours[0].batch}, and network 0 of {first[0].batch}"
    if kind == 2:
        return f"{_shaped(network)} has {len(ours)} layers, and network 0 has {len(first)}"
    if kind == 3:
        widths = [[layers[0].inputs, *(layer.outputs for layer in layers)] for layers in (ours, first)]
        return f"{_shaped(network)} has widths {widths[0]}, and network 0 has {widths[1]}"
    if kind == 4:
        return (f"network {network}, layer {place} is {ours[place].activation}, and that of network 0 "
                f"{first[place].activation}{_ALONE}")
    has = [[name for name in EXTRAS if name in at_home(members[index])._shape[3][place]] for index in (network, 0)]
    return (f"network {network}, layer {place} has {' and '.join(has[0]) or 'nothing'} of its own, and that of network 0 "
            f"{' and '.join(has[1]) or 'nothing'}{_ALONE}")


def _shaped(network: int) -> str:
    return f"networks must share one shape: network {network}"
