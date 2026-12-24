"""Networks that Elisa Learn's library owns, and the live views of their memory that Python holds."""

from __future__ import annotations

from array import array
from ctypes import byref, c_double, c_float, c_uint64
from functools import lru_cache
from operator import attrgetter, is_not
from typing import TYPE_CHECKING, Any, NamedTuple
from weakref import ref

from ._handles import RUNNING, done
from ._library_binding import explained
from ._library_calls import _NOTHING, count, lend, quick, whole
from ._arguments import _ZERO
from ._descent import _MOMENTS
from .networks._dense_network import PARTS, Chunk, DenseNetwork, DensePopulation, Rule
from ._layers import DenseGLE, _latest_change
from ._live import as_view, live

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ._network import MultilayerGLE
    from ._types import Floats

# Where a network's counts say how many steps it has taken, and Adam, and how many moments it keeps.
STEPS, ADAM_STEPS, MOMENTS = 2, 3, 4
_NO_MEMORY = 52
_ONE = count(1)
_NAMES = tuple(name for name in PARTS if name != "eta_scale")
_BUFFERS = attrgetter(*_NAMES)


class Layout(NamedTuple):
    """The counts of a network of one shape, how many cells it has, and which of them each layer's parts are."""

    counts: bytes
    cells: int
    parts: tuple[tuple[tuple[str, slice], ...], ...]
    scales: tuple[int, ...]


@lru_cache(maxsize=128)
def _layout(batch: int, widths: tuple[int, ...], activations: tuple[str, ...], extras: tuple[tuple[str, ...], ...],
            moments: int) -> Layout:
    network = DenseNetwork._described(1, batch, widths, activations, extras, moments)
    places = [[(name, network._place(position, name)) for name in _NAMES] for position in range(len(activations))]
    return Layout(network._counts.tobytes(), len(network._cells),
                  tuple(tuple((name, slice(first, first + length)) for name, (first, length) in layer if length) for layer in places),
                  tuple(network._place(position, "eta_scale")[0] for position in range(len(activations))))


@lru_cache(maxsize=1)
def _calls() -> tuple[Callable[..., int], ...]:
    return tuple(quick(f"network_{name}") for name in ("own", "lend", "remember", "disown"))


@lru_cache(maxsize=1)
def _run() -> Callable[..., int]:
    return quick("networks_run")


@lru_cache(maxsize=128)
def _chunk(supervised: bool, recorded: int, vectorized: bool) -> Any:  # noqa: ANN401 - a reference, which ctypes has no type for
    return byref(Chunk(supervised, recorded, vectorized))


def at_home(network: MultilayerGLE, moments: int = 0) -> OwnedNetwork:
    """The library's memory of a network, which gets it back from another owner such as a mixture. Several networks of
    the same layers have one memory."""
    owned = network._owned
    if owned is None or not owned.holds(network._layers):
        network._validated_state()
        network._take_in(moments=moments)
        owned = network._owned
        assert owned is not None  # taking the layers in has seen to it
    elif owned.counts[MOMENTS] < moments:
        network._start_moments(_MOMENTS[:moments])
    return owned


def train_together(networks: Sequence[OwnedNetwork], rule: Rule, frames: Floats, targets: Floats) -> array[float] | None:
    """Train each network on its own share of the frames, and answer the losses, or None where the library refused."""
    losses = array("d", bytes(8 * len(networks)))
    refused = _run()(*_numbers(networks), byref(rule), _chunk(True, 0, False), *lend(frames), *lend(targets), *lend(losses),
                     *_NOTHING)
    return None if refused else losses


def gather(networks: Sequence[OwnedNetwork], population: DensePopulation) -> None:
    """Copy the networks into the members of a population."""
    _done(quick("networks_gather")(*_numbers(networks), *lend(population._counts), *lend(population._cells)))


def scatter(population: DensePopulation, networks: Sequence[OwnedNetwork]) -> None:
    """Give each network what its member of a population has."""
    _done(quick("networks_scatter")(*lend(population._counts), *lend(population._cells), *_numbers(networks)))


def _numbers(networks: Sequence[OwnedNetwork]) -> tuple[Any, Any]:
    return lend(array("Q", [network.told() for network in networks]))


def _done(status: int) -> None:
    if status:
        raise MemoryError(explained(status)) if status == _NO_MEMORY else RuntimeError(explained(status))


def _extras(layer: DenseGLE) -> tuple[str, ...]:
    """What the layer has besides its weights, by the library's names."""
    return tuple(name for name, has in (("tau_m", layer.tau_m is not None), ("tau_r", layer.tau_r is not None),
                                        ("backward_weights", layer.backward_weights is not None),
                                        ("plasticity", len(layer.plasticity)),
                                        ("learns_time_constants", layer.time_state is not None)) if has)


def _shape_of(layers: Sequence[DenseGLE]) -> tuple[Any, ...]:
    """What `_layout` goes by, but for the moments."""
    return (layers[0].batch, (layers[0].inputs, *(layer.outputs for layer in layers)),
            tuple(layer.activation for layer in layers), tuple(map(_extras, layers)))


def _moments_in(layers: Sequence[DenseGLE]) -> int:
    """How many moments the layers have at the most."""
    return max(2 if len(layer.second_moment) else 1 if len(layer.velocity) else 0 for layer in layers)


def belong_together(layers: Sequence[DenseGLE]) -> OwnedNetwork | None:
    """The network that consists of these layers, or None where none of them belongs to any. Others are refused."""
    home = layers[0]._home_network()
    if (home is None or not home.consists_of(layers)) and any(layer._home_network() is not None for layer in layers):
        raise ValueError("a layer belongs to one network: copy the layers of another one first, with copy.deepcopy(layer)")
    return home


def fill(room: memoryview[float], layers: Sequence[DenseGLE], layout: Layout) -> None:
    """Copy what the layers have into cells of this layout."""
    for position, (layer, parts, scale) in enumerate(zip(layers, layout.parts, layout.scales)):
        room[scale] = layer.eta_scale
        given = dict(zip(_NAMES, _BUFFERS(layer)))
        for name, place in parts:
            # A layer without moments starts them at zero, also where another one had some.
            room[place] = _fitting(given[name] if len(given[name]) else _ZERO * (place.stop - place.start), place, position, name)


def _fitting(values: Any, place: slice, position: int, name: str) -> memoryview[float]:  # noqa: ANN401 - any buffer
    view, wanted = as_view(values), place.stop - place.start
    if view.format != "f" or len(view) != wanted:
        raise ValueError(f"layers[{position}].{name} expects {wanted} FP32 values, received {len(view)} "
                         f"of format {view.format!r}")
    return view


class _Room:
    """Memory of the library by its number, freed when neither the network nor a view of it is left."""

    __slots__ = ("lent", "numbers", "_free")

    def __init__(self, number: int) -> None:
        # As the library's functions for several networks take them.
        self.numbers, self._free = array("Q", (number,)), _calls()[3]
        self.lent = lend(self.numbers)

    @property
    def number(self) -> int:
        return self.numbers[0]

    @number.setter
    def number(self, value: int) -> None:
        self.numbers[0] = value

    def __del__(self) -> None:
        self._free(whole(self.number))

    def view(self, place: int, length: int, kind: type[Any], letter: str) -> memoryview[Any]:
        """The numbers of `kind` that lie at an address in this memory."""
        lent = (kind * length).from_address(place)
        # A view keeps its exporter, which keeps the room: the memory stays for as long as anybody can reach it.
        lent.room = self
        return memoryview(lent).cast("B").cast(letter)  # type: ignore[call-overload]  # one of the letters of a view


class OwnedNetwork:
    """The library's network that holds these layers, whose buffers are live views of it from then on."""

    __slots__ = ("counts", "_cells", "_held", "_layers", "_room", "_scaled", "_shape", "_shown", "_whole", "clock",
                 "__weakref__")

    counts: memoryview[int]
    # Where a mixture that the network belongs to counts its Adam steps.
    clock: memoryview[Any] | None

    def __init__(self, layers: Sequence[DenseGLE], steps: tuple[int, int] = (0, 0), moments: int = 0) -> None:
        self._layers, self.clock = tuple(layers), None
        self._take(steps, moments)

    def renew(self, moments: int) -> None:
        """Take the layers in as they are now, for everybody who has the network. The memory moves only for another layout."""
        self._take((self.counts[STEPS], self.counts[ADAM_STEPS]), moments, self._shape)

    def _take(self, steps: tuple[int, int], moments: int, former: tuple[Any, ...] | None = None) -> None:
        """Copy what the layers have into memory of the library, with at least so many moments. A refusal leaves the layers as they are."""
        layers = self._layers
        if set(map(type, layers)) != {DenseGLE}:
            raise TypeError("a network's layers are DenseGLE layers, and none of a subclass: the library would run none of its "
                            "methods. Give a DenseGLE what differs, or train in a loop of your own around run()")
        shape, kept = _shape_of(layers), max(moments, _moments_in(layers))
        layout = _layout(*shape, kept)
        if shape == former and kept == self.counts[MOMENTS]:
            fill(self._cells, layers, layout)
            self._show(layout)
            return
        counts, cells = array("Q", layout.counts), array("f", bytes(4 * layout.cells))
        counts[STEPS], counts[ADAM_STEPS] = steps
        fill(memoryview(cells), layers, layout)
        self._shape = shape
        self._own(counts, cells, layout)

    def handed_to(self, other: OwnedNetwork) -> OwnedNetwork:
        """Let another network of the same shape go on in this memory, and answer it. This one goes on where the other was."""
        if other is not self:
            other.remember(self.counts[MOMENTS])
            counts, cells = array("Q", self.counts), array("f", self._cells)
            self.counts[:], self._cells[:] = other.counts, other._cells
            other.counts[:], other._cells[:] = memoryview(counts), memoryview(cells)
            self._room, other._room = other._room, self._room
            self._show(_layout(*self._shape, self.counts[MOMENTS]))
            other._show(_layout(*other._shape, other.counts[MOMENTS]))
        return other

    def duplicate(self, layers: tuple[DenseGLE, ...]) -> OwnedNetwork:
        """Memory of its own for these copies of the layers, which goes on where this network is."""
        other = OwnedNetwork.__new__(OwnedNetwork)
        other._layers, other._shape, other.clock = layers, self._shape, None
        layout = _layout(*self._shape, self.counts[MOMENTS])
        self.scaled()
        other._own(self.counts, self._cells, layout)
        return other

    def run(self, rule: Rule, frames: Floats, heard: Floats, supervised: bool, recorded: int, rates: array[float],
            vectorized: bool) -> tuple[bool, float]:
        """Take a chunk of steps on targets or on errors, and answer whether the library took it, and the loss on targets."""
        self._tell_scales()
        loss = c_double()
        refused = _run()(*self._room.lent, byref(rule), _chunk(supervised, recorded, vectorized), *lend(frames), *lend(heard),
                         *((byref(loss), _ONE) if supervised else _NOTHING), *(lend(rates) if recorded else _NOTHING))
        if refused == RUNNING:
            done(refused, self._room.number)
        return not refused, loss.value

    def lent(self) -> tuple[Any, ...]:
        """The network's counts and cells, for the library's functions that take a whole network."""
        self._tell_scales()
        return self._whole

    def told(self) -> int:
        """The network's number, once the library knows its scales."""
        self._tell_scales()
        return self._room.number

    def _tell_scales(self) -> None:
        """Tell the library of scales that may have changed, or of all where the memory is another than before."""
        change = _latest_change[0]
        if self._scaled != change:
            self.scaled()
            self._scaled, self._whole = change, (*lend(self.counts), *lend(self._cells))

    def arrays(self) -> DenseNetwork:
        """The network's own memory, as the library describes networks."""
        self.scaled()
        return DenseNetwork.lying_in(self.counts, self._cells)

    def scaled(self) -> None:
        """Tell the library the layers' own scales, which are numbers of Python's."""
        for layer, scale in zip(self._layers, _layout(*self._shape, self.counts[MOMENTS]).scales):
            self._cells[scale] = layer.eta_scale

    def show_scales(self) -> None:
        """Take over the scales that the library has, as the best pass of a fit may bring back others."""
        for layer, scale in zip(self._layers, _layout(*self._shape, self.counts[MOMENTS]).scales):
            if layer.eta_scale != self._cells[scale]:
                layer.eta_scale = self._cells[scale]

    def together(self, count: int) -> DensePopulation:
        """Room for so many networks of this shape, one after another, and for the steps that each has taken."""
        batch, widths, activations, extras = self._shape
        return DensePopulation._described(count, batch, widths, activations, extras, self.counts[MOMENTS]).counting_each()

    def _own(self, counts: array[int] | memoryview[int], cells: array[float] | memoryview[float], layout: Layout) -> None:
        """Let the library copy these arrays into memory of its own."""
        number = array("Q", (0,))
        _done(_calls()[0](*lend(counts), *lend(cells), *lend(number)))
        self._room = _Room(number[0])
        self._show(layout)

    def consists_of(self, layers: Sequence[DenseGLE]) -> bool:
        """Whether these are its layers, all of them and in their order."""
        return len(layers) == len(self._layers) and not any(map(is_not, layers, self._layers))

    def holds(self, layers: Sequence[DenseGLE]) -> bool:
        """Whether these are its layers, every buffer of them lies here, and they are what the library was told.

        Another owner may have taken them in, or a layer have gained a part or another activation. Only layers that were
        assigned something since they were last found here are looked at.
        """
        if layers is not self._layers:
            return False
        change = _latest_change[0]
        if self._held != change:
            if not all(layer._revision <= self._held or (
                    layer._lies_in_memory() and (layer.batch, layer.inputs, layer.outputs, layer.activation) == (self._shape[0], *told)
                    and all(getattr(layer, name) is view for name, view in views.items()))
                       for layer, told, views in zip(self._layers, zip(self._shape[1], self._shape[1][1:], self._shape[2]), self._shown)):
                return False
            self._held = change
        return True

    def remember(self, moments: int) -> None:
        """Keep at least so many moments. Views taken before stay readable, and see nothing that is learned later."""
        if self.counts[MOMENTS] >= moments:
            return
        former = array("Q", (0,))
        _done(_calls()[2](whole(self._room.number), whole(moments), *lend(former)))
        number, self._room.number = self._room.number, former[0]
        self._room = _Room(number)
        self._show(_layout(*self._shape, moments))

    def _show(self, layout: Layout) -> None:
        """Lend the network's memory to its layers."""
        found = array("Q", bytes(32))
        _done(_calls()[1](whole(self._room.number), *lend(found)))
        self.counts, self._cells = self._room.view(found[0], found[1], c_uint64, "Q"), self._room.view(found[2], found[3], c_float, "f")
        # A view beyond the memory would be a fault that no test of numbers shows.
        if self.counts[:STEPS].tobytes() + self.counts[MOMENTS:].tobytes() != (
                layout.counts[:8 * STEPS] + layout.counts[8 * MOMENTS:]) or len(self._cells) != layout.cells:
            raise RuntimeError("the library's network has another shape than its layers")
        self._shown = [{name: live(self._cells[place]) for name, place in parts} for parts in layout.parts]
        self._held = self._scaled = 0
        home = ref(self)
        for layer, views in zip(self._layers, self._shown):
            layer._install_packed_views(views)
            layer.__dict__["_home"] = home
