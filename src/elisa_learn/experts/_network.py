"""A network of experts that each answer a share of the rows."""

from __future__ import annotations

from array import array
from ctypes import c_double, c_uint64
from operator import index
from random import Random
from typing import TYPE_CHECKING, Any, Final, NoReturn, SupportsIndex, overload

from .._arguments import _finite_fp32
from .._callers import Closed, Gone, ShownList, Uncopied, own_methods, refuse_own, take_from
from .._credit import RowTrainer
from .._credit._buffers import flat, zeros
from .._layers import _cpu_backend
from .._library_calls import choice, lend, quick
from ..networks._mixture_learner import MixtureCalls, Rule, Step
from ..networks._resident import finished
from ._routes import PackedRouteResult, PackedTrainingRoutes, pack
from ._tree import MixtureTree, Settings

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from typing_extensions import Self, Unpack

    from .._network import MultilayerGLE
    from .._types import FilePath, Floats, Numbers, RowOptions, Seed
    from ..objectives._objective import Objective
    from ._routes import TrainingRoute
    from ._tree import LentMixture

# Where a mixture's state counts, and begins with what it says of every expert: the rows it answered, its cost, whether it
# is awake, and its steps. And how many choices for each expert come before those for the rows.
_ROWS, _EXPERTS, _KEPT, _ANSWERS, _FIXED, _CHOSEN = 0, 1, 2, 4, 9, 7
# The steps of an answer and a lesson, which the library takes together where it can.
_CALLED: Final = ("rows", "backward", "reward", "step")
_NONE: Final = lend(array("f"))


def _settings(router: RowTrainer, price: float | None) -> Settings:
    """How a mixture with this router learns, as the library takes it."""
    if router._credit != "reverse":
        raise ValueError("a mixture answers each row on its own, so it takes credit='reverse'")
    momentum, nesterov, adam = router._rule
    return Settings(Step(0.0, router._weight_decay, momentum, adam["second_decay"], adam["epsilon"], nesterov, adam["stepping"],
                         router._threads), price)


def _whole(mixture: ExpertNetwork) -> ExpertNetwork:
    """A mixture that may become an expert of another."""
    refuse_own(mixture, ExpertNetwork, _CALLED, "the library runs the mixtures among a mixture's experts by itself, so do it in the outer one")
    if mixture._way:
        raise ValueError("this mixture is an expert of another one: give its copy()")
    return mixture


def _take_over(value: MultilayerGLE | ExpertNetwork, what: str, how: str) -> None:
    """Leave empty what a mixture has a copy of. Every later use of it says where its numbers are."""
    where = f"{what} an ExpertNetwork now, which took it over: `{how}` of the mixture "
    if isinstance(value, ExpertNetwork):
        for window in list(value._tree.windows.values()):
            take_from(window, f"the mixture that this belongs to is {where}answers and learns like it. Give a copy() to keep a mixture too")
        take_from(value, f"this is {where}is it. Give a copy() to keep a mixture too")
        return
    for layer in value.layers:
        take_from(layer, f"the layer belongs to {where}is a copy of its network. Give `network.copy()` to keep a network too")
    take_from(value, f"this is {where}is a copy of it. Give `network.copy()` to keep a network too")


class ExpertNetwork(Uncopied, Closed, MixtureCalls):
    """A router and the experts it sends each row of inputs to. Experts that are not chosen do not run.

    router scores every expert, and for each row the `keep` best answer.
    Their answers are mixed by the softmax of their scores. experts and
    router are CPU networks that answer each row on its own, and an expert
    may be an ExpertNetwork itself.

    The signals at the answers teach the experts that gave them and, where
    several answered, how the router mixed them. Which ones it chose is
    taught by reward(): the rows' rewards, less `price` times the experts'
    `costs`, which are how many weights each one multiplies, as a share of
    the costliest's, unless given. entropy above zero keeps the router from
    making its mind up too soon.

    The mixture takes its networks over, and using one of them afterwards
    raises RuntimeError. network(n) and router() give copies as they are
    now, and replace() puts one back. inner(n) is an expert that is a
    mixture itself, which answers and learns by itself too.
    """

    _own_copy = "its copy()"
    signals: array[float]
    _answers: memoryview[Any]
    experts = Gone("len(mixture) says how many there are, network(n) gives a copy of one, and inner(n) one that is a mixture")

    def __init__(self, experts: Iterable[MultilayerGLE | ExpertNetwork], router: MultilayerGLE, *, keep: int = 1,
                 price: float = 0.0, costs: Sequence[float] | None = None, entropy: float = 0.0, seed: int = 0,
                 **options: Unpack[RowOptions]) -> None:
        members, scoring = tuple(experts), RowTrainer(router, **options)
        # A trainer says what is wrong with a network.
        parts = [_whole(expert) if isinstance(expert, ExpertNetwork) else RowTrainer(expert, **options) for expert in members]
        if not parts or ({(part._inputs, part._outputs) for part in parts} != {(scoring._inputs, parts[0]._outputs)}
                         or scoring._outputs != len(parts)):
            raise ValueError("the experts must read what the router reads and answer alike, and it must score each one")
        if not 1 <= keep <= len(parts):
            raise ValueError("keep must be at least one and no more than the experts")
        if costs is not None and len(costs) != len(parts):
            raise ValueError("costs must have a number for each expert")
        layers = [layer for part in (scoring, *parts) if isinstance(part, RowTrainer) for layer in part.network._layers]
        if len(set(map(id, layers))) != len(layers) or len(set(map(id, members))) != len(members):
            raise ValueError("a mixture takes experts and a router that are networks of their own")
        settings = _settings(scoring, price if costs is None else None)
        self._hold(MixtureTree.made(router, [member._tree if isinstance(member, ExpertNetwork) else member for member in members],
                                    settings.moments, keep, Rule(price, entropy, seed & 0xffffffff), costs,
                                    settings), ())
        self._set_prices()
        for place, member in enumerate(members):
            _take_over(member, f"expert {place} of", f"network({place})" if not isinstance(member, ExpertNetwork) else f"inner({place})")
        _take_over(router, "the router of", "router()")

    def __reduce__(self) -> NoReturn:
        raise TypeError("an ExpertNetwork can be neither deep-copied nor pickled: take its copy(), or save() it and load() it again")

    def _hold(self, tree: MixtureTree, way: tuple[int, ...]) -> None:
        """Be the mixture that one comes to in the tree by these experts."""
        self._tree, self._way, self._found = tree, way, 0
        self._find()
        own = self._tree._members[self._inside]
        self._inputs, self._outputs = own.router.counts[5], self._answered_by(own)
        self._workers = choice(self._tree.settings[self._inside].step.threads)
        self.signals, self._answers = array("f"), memoryview(array("f"))

    @staticmethod
    def _answered_by(own: LentMixture) -> int:
        """How many numbers the first expert answers a row with."""
        counts = own.experts.counts
        return counts[5 + counts[1]] if counts[1] else counts[0]

    def _find(self) -> None:
        """Look up where in the list of mixtures this one is."""
        tree = self._tree
        if self._found == tree.revision:
            return
        inside, span = 0, len(tree.settings)
        for expert in self._way:
            inside, span = tree.within(inside, expert)
        self._inside, self._span, self._found = inside, span, tree.revision
        self._lent, self._alone, self._mixture = tree.listed(inside, span), tree.listed(inside, 1), tree.apart(inside)
        self._noted, self._choices = tree.state(inside), tree.choices(inside)
        self._steps, self._pace = tree.steps(inside, span)
        # For how many rows and experts for each there is room, as far as this mixture has asked.
        self._rows, self._most = 0, 0

    def _ready(self, rows: int = 1, keep: int = 1) -> tuple[Any, ...]:
        """The list of mixtures for the library, which has room for so many rows."""
        self._find()
        if rows > self._rows or keep > self._most:
            self._tree.make_room(self._inside, rows, keep)
            self._find()
            self._rows, self._most = max(rows, self._rows), max(keep, self._most)
        return self._lent

    def _arrange(self, rows: int, keep: int) -> None:
        """Answer so many rows at a time by `keep` experts each, in the calls that go through many examples."""
        finished(quick("mixtures_arrange")(*self._one(rows, keep), c_uint64(rows), c_uint64(keep)))

    def _one(self, rows: int = 1, keep: int = 1) -> tuple[Any, ...]:
        """This mixture without those among its experts."""
        self._ready(rows, keep)
        return self._alone

    def _set_prices(self) -> None:
        self._find()
        price = self._tree.settings[self._inside].price
        if price is not None:
            finished(quick("mixtures_price")(*self._ready(), c_double(price)))

    def _state(self) -> memoryview[Any]:
        self._find()
        return self._noted

    def _part(self, number: int) -> memoryview[float]:
        """What the state says of every expert."""
        state = self._state()
        count = int(state[_EXPERTS])
        return state[_FIXED + number * count:_FIXED + (number + 1) * count]

    # What the mixture says of itself.

    @property
    def _keep(self) -> int:
        return int(self._state()[_KEPT])

    def __len__(self) -> int:
        """How many experts there are."""
        return int(self._state()[_EXPERTS])

    @property
    def usage(self) -> list[int]:
        """How many rows each expert has answered."""
        return ShownList(map(int, self._part(0)), "assign a whole list, as in usage = [0, 0]")

    @usage.setter
    def usage(self, counts: Iterable[int]) -> None:
        self._part(0)[:] = array("d", counts)

    @property
    def work(self) -> float:
        """How many weights an answer takes: the router's, and the experts' on average."""
        taken = array("d", (0.0,))
        finished(quick("mixtures_work")(*self._ready(), *lend(taken)))
        return taken[0]

    @property
    def chosen(self) -> list[list[int]]:
        """The experts that answered each of the latest rows, best first, as a list for each row."""
        state, first = self._state(), _CHOSEN * len(self) + 1
        kept, rows = self._keep, int(state[_ROWS]) if state[_ANSWERS] else 0
        choices = self._choices
        return [choices[place:place + kept].tolist() for place in range(first, first + rows * kept, kept)]

    # Which experts there are.

    def sleep(self, expert: int) -> None:
        """Keep the router from choosing an expert until it is woken."""
        self._wake(expert, 0)

    def wake(self, expert: int) -> None:
        self._wake(expert, 1)

    def _wake(self, expert: int, awake: int) -> None:
        place = range(len(self))[expert]
        finished(quick("mixture_wake")(*self._mixture, c_uint64(place), choice(awake)))

    def _check_settled(self) -> None:
        # The library notes there which gradients wait.
        self._find()
        if any(self._choices[-2:]):
            raise RuntimeError("gradients still wait for a step: take it first")

    def network(self, expert: SupportsIndex) -> MultilayerGLE:
        """A copy of an expert's network as it is now, which answers one row at a time.

        Its with_batch() makes one for more rows. An expert that is a mixture is had by inner().
        """
        place = range(len(self))[index(expert)]
        if not self._tree.is_network(self._inside, place):
            raise ValueError(f"expert {place} is an ExpertNetwork: take inner({place})")
        return self._tree.network(self._inside, place)

    def router(self) -> MultilayerGLE:
        """A copy of the router as it is now."""
        self._find()
        return self._tree.network(self._inside, len(self))

    def inner(self, expert: SupportsIndex) -> ExpertNetwork:
        """An expert that is an ExpertNetwork, which lives in this one and goes with it.

        It answers and learns by itself. What it then learns, this one has learned too.
        """
        place = range(len(self))[index(expert)]
        way = (*self._way, place)
        self._tree.within(self._inside, place)
        window = self._tree.windows.get(way)
        if window is None:
            window = ExpertNetwork.__new__(ExpertNetwork)
            window._hold(self._tree, way)
            self._tree.windows[way] = window
        return window

    def replace(self, expert: SupportsIndex, other: MultilayerGLE | ExpertNetwork) -> None:
        """Let another network, or a mixture, take an expert's place, and take it over.

        The expert keeps its number and what the router thinks of it. A step
        has to have taken all gradients up. The latest answer is over.
        """
        place = range(len(self))[index(expert)]
        self._put(place, other, f"expert {place} of", f"network({place})" if not isinstance(other, ExpertNetwork) else f"inner({place})")

    def replace_router(self, router: MultilayerGLE) -> None:
        """Let another network with the same layers be the router, and take it over."""
        self._put(len(self), router, "the router of", "router()")

    def _put(self, place: int, other: MultilayerGLE | ExpertNetwork, what: str, how: str) -> None:
        if isinstance(other, ExpertNetwork):
            _whole(other)
            if other._tree is self._tree:
                raise ValueError("a mixture cannot be one of its own experts: give it a copy()")
        else:
            other = RowTrainer(other).network
        inputs, outputs = (other._inputs, other._outputs) if isinstance(other, ExpertNetwork) else (other.layers[0].inputs, other.layers[-1].outputs)
        if (inputs, outputs) != (self._inputs, self._outputs if place < len(self) else len(self)):
            raise ValueError("an expert must read and answer as the others do, and a router score each of them")
        self._check_settled()
        self._tree.replace(self._inside, place, other._tree if isinstance(other, ExpertNetwork) else other)
        self._close_windows(place, "another expert has its place")
        self._set_prices()
        _take_over(other, what, how)

    def split(self, expert: int, *, nudge: float = 0.1, seed: Seed | None = None) -> int:
        """Add a copy of an expert, scored as it is and with weights `nudge` away from its own, and return its place."""
        count = len(self)
        place = range(count)[expert]
        if not self._tree.is_network(self._inside, place):
            raise ValueError("an ExpertNetwork among the experts cannot be split")
        self._tree.split(self._inside, place, nudge, seed if type(seed) is int and 0 <= seed < 2**64 else Random(seed).getrandbits(64))
        self._set_prices()
        return count

    def remove(self, expert: int) -> None:
        """Do without an expert. Those after it move one place forward."""
        count = len(self)
        place = range(count)[expert]
        if count <= self._keep:
            raise ValueError("as many experts as answer a row must be left awake")
        self._tree.remove(self._inside, place)
        self._close_windows(place, "it was taken out", moved=1)
        self._set_prices()

    def _close_windows(self, place: int, why: str, moved: int = 0) -> None:
        """Say of the mixtures within an expert that they are gone, and let those behind it follow their experts."""
        windows, depth = self._tree.windows, len(self._way)
        for way, window in list(windows.items()):
            if way[:depth] == self._way and len(way) > depth and way[depth] >= place:
                if way[depth] == place:
                    del windows[way]
                    take_from(window, f"this was {way[depth]} among the experts of a mixture, and {why}")
                elif moved:
                    del windows[way]
                    window._way = (*self._way, way[depth] - moved, *way[depth + 1:])
                    window._found = 0
                    windows[window._way] = window

    def copy(self) -> ExpertNetwork:
        """A mixture of its own that goes on from where this one is, with all that are in it."""
        self._find()
        return self._on(self._tree.copy(self._inside, self._span))

    @classmethod
    def _on(cls, tree: MixtureTree) -> Self:
        mixture = cls.__new__(cls)
        mixture._hold(tree, ())
        return mixture

    def save(self, path: FilePath) -> None:
        """Keep the mixture and all that are in it in one file, which is replaced in one step.

        A step has to have taken all gradients up. The file does not say how they learn.
        """
        self._find()
        (self._tree if not self._way else self._tree.copy(self._inside, self._span)).save(path)

    @classmethod
    def load(cls, path: FilePath, *, networks: Sequence[FilePath] | None = None, price: float | None = None,
             **options: Unpack[RowOptions]) -> Self:
        """The mixture that save() kept, which goes on from there. It and all that are in it learn by these options.

        The experts cost what they did, or by their weights if a price is given.
        A file that a MixtureLearner wrote needs the files of its `networks`
        too: the router's, and then the experts', together or one by one.
        """
        tree = MixtureTree.load(path, networks)
        mixture = cls._on(tree)
        settings = _settings(RowTrainer(mixture.router(), **options), price)
        for inside in range(len(tree.settings)):
            tree.learn_by(inside, settings)
        mixture._set_prices()
        return mixture

    def learn_by(self, **options: Unpack[RowOptions]) -> None:
        """Learn by these options from the next step on, in place of those the mixture was made with.

        A step has to have taken all gradients up. Going over to another kind
        of descent starts its averages at zero. A mixture among the experts
        keeps its own options: `inner(n).learn_by(...)` changes them.
        """
        self._check_settled()
        price = self._tree.settings[self._inside].price
        self._tree.learn_by(self._inside, _settings(RowTrainer(self.router(), **options), price))
        self._workers = choice(self._step.threads)

    # Answering and learning.

    def rows(self, inputs: Numbers, *, explore: bool = False) -> memoryview[float]:
        """Answer rows of inputs, flat, and return the answers, flat and live. signals is then as long.

        With explore=True the router draws the experts, as reward() needs.
        """
        seen = flat(inputs, "inputs")
        rows, left = divmod(len(seen), self._inputs)
        if left or not rows:
            raise ValueError("inputs must be whole rows")
        lent, size = self._ready(rows), rows * self._outputs
        if len(self._answers) != size:
            self._answers = memoryview(zeros(size))
            self._answers_lent = lend(self._answers)
        finished(quick("mixtures_answer")(*lent, self._workers, *lend(seen), choice(bool(explore)), *self._answers_lent))
        if len(self.signals) == size:
            _cpu_backend().fill_values(self.signals, 0.0)
        else:
            self.signals = zeros(size)
        return self._answers

    def backward(self, signals: Numbers | None = None, *, input_signals: bool = False,
                 over: float | None = None) -> array[float] | None:
        """Add the gradient for the signals at the answers without moving a weight yet, as RowTrainer.backward()."""
        given = self.signals if signals is None else flat(signals, "signals")
        if over == 0:
            raise ValueError("over must be another number than zero")
        below = zeros(len(self._answers) // self._outputs * self._inputs if input_signals else 0)
        finished(quick("mixtures_credit")(*self._ready(), self._workers, c_double(over or 0.0), *lend(given), *lend(below)))
        return below if input_signals else None

    def reward(self, rewards: Numbers) -> float:
        """Teach the router from a reward for each of the latest rows, which it explored, and return their mean.

        Call it after backward().
        """
        earned = array("d", (0.0,))
        finished(quick("mixtures_reward")(*self._ready(), self._workers, *lend(flat(rewards, "rewards")), *lend(earned)))
        return earned[0]

    def step(self, eta: float) -> None:
        """Apply accumulated gradients once to each participating expert and the trained router."""
        finished(quick("mixtures_step")(*self._ready(), *self._paced(eta)))

    def learn(self, eta: float, signals: Numbers | None = None, *, rewards: Numbers | None = None) -> None:
        """Learn from the signals at the latest answers and, if given, the rows' rewards."""
        if own_methods(self, ExpertNetwork, ("backward", "reward", "step")):
            self.backward(signals)
            if rewards is not None:
                self.reward(rewards)
            self.step(eta)
            return
        given = self.signals if signals is None else flat(signals, "signals")
        finished(quick("mixtures_learn")(*self._ready(), *self._paced(eta), *lend(given),
                                         *(_NONE if rewards is None else lend(flat(rewards, "rewards")))))

    def _paced(self, eta: float) -> tuple[Any, Any]:
        """How the networks of each mixture learn, for the library."""
        self._find()
        pace = _finite_fp32(eta, "eta")
        for step in self._steps:
            step.eta = pace
        return self._pace

    @property
    def _step(self) -> Step:
        """How this mixture's own networks learn."""
        self._find()
        return self._steps[0]

    # Learning from many examples in one call.

    def _examples(self, inputs: Numbers, targets: Numbers, batch: SupportsIndex) -> tuple[Floats, Floats, int, int]:
        """The examples' inputs and targets, flat, how many examples there are, and how many of them a batch takes."""
        seen, wanted, batch = flat(inputs, "inputs"), flat(targets, "targets"), index(batch)
        examples, left = divmod(len(seen), self._inputs)
        if batch < 1 or examples < 1 or left:
            raise ValueError("batch must be at least 1, and inputs whole rows")
        self._find()
        if self._span > 1:
            raise ValueError("fit() takes experts that are networks, and not mixtures")
        return seen, wanted, examples, min(batch, examples)

    def fit(self, inputs: Numbers, targets: Numbers, objective: Objective, *, eta: float, epochs: int = 1,
            batch: SupportsIndex = 32, explore: bool = False, shuffled: bool = True, seed: int = 0,
            patience: int | None = None, min_delta: float = 0.0) -> array[float]:
        """Learn from many examples in one call, and return each epoch's mean loss.

        It is what rows() and learn() do with `batch` of the rows in `inputs` at
        a time. The last batch of an epoch is filled up from the epoch's first
        examples. objective is one of elisa_learn.objectives that compares outputs
        with what they should have been, which `targets` gives for every row. With
        explore=True the router draws the experts, and learns whom to choose from
        minus each row's loss. Every epoch takes the examples in a new order unless
        shuffled is false. Stop after `patience` epochs without improving the best
        loss by more than `min_delta`. Ctrl-C ends it between two batches. The
        experts must be networks themselves, and not mixtures.
        """
        seen, wanted, _, rows = self._examples(inputs, targets, batch)
        pace = _finite_fp32(eta, "eta")
        self._check_settled()
        self._arrange(rows, self._keep)
        self._step.eta = pace
        return self._practise(seen, wanted, objective, self._step, epochs=epochs, explore=explore,
                              shuffled=shuffled, seed=seed, patience=patience, min_delta=min_delta)

    @overload
    def train_routes(self, routes: PackedTrainingRoutes, *, eta: float | None = None) -> PackedRouteResult: ...
    @overload
    def train_routes(self, routes: Iterable[TrainingRoute], *,
                     eta: float | None = None) -> list[tuple[array[float], array[float] | None]]: ...
    def train_routes(self, routes: Iterable[TrainingRoute] | PackedTrainingRoutes, *,
                     eta: float | None = None) -> PackedRouteResult | list[tuple[array[float], array[float] | None]]:
        """Train dense experts on equally sized TrainingRoute batches in one native call.

        Return independent per-route buffers, or flat buffers for PackedTrainingRoutes.
        An update applies all gradients since the previous update. The last route
        must request an update. Supply eta or a packed schedule with rates.
        Finish pending interactive training first.
        """
        self._find()
        if self._span > 1:
            raise ValueError("train_routes() takes experts that are networks, and not mixtures")
        schedule = routes if isinstance(routes, PackedTrainingRoutes) else pack(routes, self._inputs, self._outputs)
        if (eta is None) != (schedule._rates is not None):
            raise ValueError("supply eta, or a packed schedule with rates")
        rows, result = schedule._batch_size, schedule._result(self._inputs, self._outputs)
        self._check_settled()
        lent = self._ready(rows)
        rule, _ = self._paced(0.0 if eta is None else eta)
        finished(quick("mixtures_follow")(*lent, rule, c_uint64(rows), *schedule._lent(), *lend(result.answers),
                                          *(_NONE if result.input_signals is None else lend(result.input_signals))))
        return result if schedule is routes else schedule._apart(result)
