"""The library's memory of a mixture of experts and of all that are in it, behind one number."""

from __future__ import annotations

from array import array
from ctypes import POINTER, Structure, byref, c_char_p, c_double, c_float, c_uint32, c_uint64, sizeof
from os import fsencode
from typing import TYPE_CHECKING, Any, Final, NamedTuple
from weakref import WeakValueDictionary

from .._handles import Handle
from .._layers import _borrowed, _layer_checkpoint
from .._library_calls import count, lend, quick, sizing, whole
from .._network import MultilayerGLE, _adam_count
from .._owned import at_home
from .._owned_population import OwnedPopulation
from ..networks._mixture_learner import Rule, Step
from ..networks._resident import finished

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .._types import FilePath
    from ._network import ExpertNetwork

_KIND: Final = "mixture_tree"


class LentNetwork(Structure):
    """`ElisaLearnLentNetwork`."""

    _fields_ = [("counts", POINTER(c_uint64)), ("count_length", c_uint64),
                ("cells", POINTER(c_float)), ("cell_length", c_uint64)]


class LentMixture(Structure):
    """`ElisaLearnMixture`."""

    _fields_ = [("router", LentNetwork), ("experts", LentNetwork),
                ("state", POINTER(c_double)), ("state_length", c_uint64),
                ("choices", POINTER(c_uint32)), ("choice_length", c_uint64),
                ("cells", POINTER(c_float)), ("cell_length", c_uint64)]

    def apart(self) -> tuple[Any, ...]:
        """The seven arrays, as the functions of one mixture take them."""
        return (self.router.counts, count(self.router.count_length), self.router.cells, count(self.router.cell_length),
                self.experts.counts, count(self.experts.count_length), self.experts.cells, count(self.experts.cell_length),
                self.state, count(self.state_length), self.choices, count(self.choice_length), self.cells, count(self.cell_length))


class Settings(NamedTuple):
    """What a mixture was made with that each of its calls hands to the library."""

    step: Step
    # What the costliest expert costs, where the others cost by their weights. None where the costs were given.
    price: float | None

    @property
    def moments(self) -> int:
        """How many averages of its gradient each parameter keeps for this."""
        return 2 if self.step.adam else int(self.step.momentum != 0.0)


def network_behind(number: int) -> MultilayerGLE:
    """A network that a function of the library has just made, which is its caller's from now on."""
    own = OwnedPopulation.behind(number)
    steps, adam_steps = own.taken_by(0)
    layers = [_layer_checkpoint(layer, parts, _borrowed)  # type: ignore[arg-type]  # it stands in for the layer
              for layer, parts in zip(own.templates(), own.snapshot())]
    return MultilayerGLE.from_state_dict({"version": 1, "steps": steps, **_adam_count(adam_steps), "layers": layers})


class MixtureTree:
    """A mixture that the library owns, with those among its experts. `inside` is a mixture's place in the list of them all."""

    def __init__(self, handle: Handle, settings: Sequence[Settings]) -> None:
        self._handle, self.settings = handle, list(settings)
        # Those of the mixtures within that somebody holds, by the experts on the way to them.
        self.windows: WeakValueDictionary[tuple[int, ...], ExpertNetwork] = WeakValueDictionary()
        self.revision = 0
        self._begin()
        self.look()

    def _begin(self) -> None:
        # The most rows that there is room for, as far as somebody has asked, and the most experts for each row of a mixture.
        self._rows = 0
        self._kept: dict[int, int] = {}

    @classmethod
    def made(cls, router: MultilayerGLE, experts: Sequence[MultilayerGLE | MixtureTree], moments: int, keep: int, rule: Rule,
             costs: Sequence[float] | None, settings: Settings) -> MixtureTree:
        """A mixture of copies of these."""
        numbers = array("Q", [0 if isinstance(expert, MixtureTree) else at_home(expert).told() for expert in experts])
        within = [expert for expert in experts if isinstance(expert, MixtureTree)]
        made = array("Q", (0,))
        finished(quick(f"{_KIND}_open")(whole(at_home(router).told()), *lend(numbers),
                                        *lend(array("Q", [tree._handle.key for tree in within])), whole(moments), whole(keep),
                                        byref(rule), *lend(array("d", costs or ())), *lend(made)))
        return cls(Handle.adopted(_KIND, made[0]), [settings, *(own for tree in within for own in tree.settings)])

    @classmethod
    def load(cls, path: FilePath, networks: Sequence[FilePath] | None = None) -> MixtureTree:
        """The mixture that a file holds, which does not say how it learns, or that lies in parts with `networks` in files of their own."""
        if networks is None:
            handle = Handle.load(_KIND, path)
        else:
            made = array("Q", (0,))
            paths = memoryview(b"\0".join([*map(fsencode, networks), b""]))
            finished(quick(f"{_KIND}_gather")(c_char_p(fsencode(path)), *lend(paths), *lend(made)))
            handle = Handle.adopted(_KIND, made[0])
        return cls(handle, [Settings(Step(), None)] * sizing(f"{_KIND}_count")(handle.number))

    def learn_by(self, inside: int, settings: Settings) -> None:
        """Let a mixture learn like this from now on."""
        self._change("remember", inside, whole(settings.moments))
        self.settings[inside] = settings
        self.look()

    def look(self) -> None:
        """Find where the library has the mixtures now, which any change to them may move."""
        self._members = (LentMixture * sizing(f"{_KIND}_count")(self._handle.number))()
        finished(quick(f"{_KIND}_lend")(self._handle.number, byref(self._members), count(len(self._members))))
        # Every mixture learns by the rule it was made with.
        self.rules = (Step * len(self._members))(*(own.step for own in self.settings))
        self.revision += 1

    def save(self, path: FilePath) -> None:
        self._handle.save(path)

    def copy(self, inside: int, span: int) -> MixtureTree:
        """A mixture of its own like the one here, with all that are in it."""
        made = array("Q", (0,))
        finished(quick(f"{_KIND}_copy")(self._handle.number, whole(inside), *lend(made)))
        return MixtureTree(Handle.adopted(_KIND, made[0]), self.settings[inside:inside + span])

    def listed(self, inside: int, span: int) -> tuple[Any, Any]:
        """These mixtures of the list, as the library takes them."""
        return byref(self._members, sizeof(LentMixture) * inside), count(span)

    def steps(self, inside: int, span: int) -> tuple[list[Step], tuple[Any, Any]]:
        """How the networks of these mixtures learn, for each of them, and for all as the library takes it."""
        return self.rules[inside:inside + span], (byref(self.rules, sizeof(Step) * inside), count(span))

    def apart(self, inside: int) -> tuple[Any, ...]:
        return self._members[inside].apart()

    def state(self, inside: int) -> memoryview[Any]:
        """What the library notes of a mixture, live until it changes its experts."""
        own = self._members[inside]
        return self._handle.view("d", _address(own.state), own.state_length)

    def choices(self, inside: int) -> memoryview[Any]:
        own = self._members[inside]
        return self._handle.view("I", _address(own.choices), own.choice_length)

    def within(self, inside: int, expert: int) -> tuple[int, int]:
        """The place in the list of an expert that is a mixture, and how many places it takes with all that are in it."""
        found = array("Q", bytes(16))
        if quick(f"{_KIND}_within")(self._handle.number, whole(inside), whole(expert), *lend(found)):
            raise ValueError(f"expert {expert} is a network, and no ExpertNetwork: take network({expert})")
        return found[0], found[1]

    def is_network(self, inside: int, expert: int) -> bool:
        return bool(quick(f"{_KIND}_within")(self._handle.number, whole(inside), whole(expert), *lend(array("Q", bytes(16)))))

    def make_room(self, inside: int, rows: int, keep: int) -> None:
        """Have room for answers to so many rows, in one mixture by `keep` experts each."""
        if rows <= self._rows and keep <= self._kept.get(inside, 1):
            return
        finished(quick(f"{_KIND}_room")(self._handle.number, whole(inside), whole(rows), whole(keep)))
        self._rows, self._kept[inside] = max(rows, self._rows), max(keep, self._kept.get(inside, 1))
        self.look()

    def split(self, inside: int, expert: int, nudge: float, seed: int) -> None:
        self._change("split", inside, whole(expert), c_double(nudge), whole(seed))

    def remove(self, inside: int, expert: int) -> None:
        self._change("remove", inside, whole(expert), renewed=(inside, expert, ()))

    def replace(self, inside: int, place: int, other: MultilayerGLE | MixtureTree) -> None:
        """Let a copy of another take an expert's place, or the router's, which comes after them."""
        if isinstance(other, MixtureTree):
            self._change("replace", inside, whole(place), whole(0), other._handle.number, renewed=(inside, place, other.settings))
        else:
            renewed = (inside, place, ()) if place < self.state(inside)[1] else None
            self._change("replace", inside, whole(place), whole(at_home(other).told()), whole(0), renewed=renewed)

    def _change(self, what: str, inside: int, *how: Any,
                renewed: tuple[int, int, Sequence[Settings]] | None = None) -> None:
        """Have the library change the mixtures, and the settings of an expert that is `renewed` with it."""
        settings = self.settings
        if renewed is not None and not self.is_network(*renewed[:2]):
            first, span = self.within(*renewed[:2])
            settings = [*settings[:first], *renewed[2], *settings[first + span:]]
        elif renewed is not None and renewed[2]:
            # It comes after all that are in the experts before it.
            first = max((sum(self.within(inside, place)) for place in range(renewed[1]) if not self.is_network(inside, place)),
                        default=inside + 1)
            settings = [*settings[:first], *renewed[2], *settings[first:]]
        finished(quick(f"{_KIND}_{what}")(self._handle.number, whole(inside), *how))
        self.settings = settings
        self._begin()
        self.look()

    def network(self, inside: int, place: int) -> MultilayerGLE:
        """A copy of an expert's network, or of the router's, which comes after them."""
        made = array("Q", (0,))
        finished(quick(f"{_KIND}_network")(self._handle.number, whole(inside), whole(place), *lend(made)))
        return network_behind(made[0])


def _address(place: object) -> int:
    return c_uint64.from_buffer(place).value  # type: ignore[arg-type]  # a pointer, which is a buffer of its own
