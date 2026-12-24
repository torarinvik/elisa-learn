"""A network of experts that each answer a share of the rows."""

from __future__ import annotations

from array import array
from ctypes import byref, c_double, c_size_t, c_uint64
from operator import index
from random import Random
from typing import TYPE_CHECKING, Any, Final, SupportsIndex, overload

from .._arguments import _finite_fp32
from .._callers import Closed, ShownList, Uncopied, own_methods, refuse_own
from .._credit import RowTrainer
from .._credit._buffers import flat, zeros
from .._descent import _wanted_moments
from .._layers import _cpu_backend, _latest_change
from .._library_calls import choice, lend, quick
from ..networks._mixture_learner import MixtureCalls, Rule, Step
from ..networks import DenseNetwork
from ..networks._resident import described, finished, moments_of
from ..plasticity import resized
from ._arrays import BindingRevision, MixtureArrays, listed, move_in
from ._routes import PackedRouteResult, PackedTrainingRoutes, joined, pack
from .._live import as_view

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from typing_extensions import Unpack

    from .._network import MultilayerGLE
    from .._types import Floats, Numbers, RowOptions, Seed
    from ..objectives._objective import Objective
    from ._routes import TrainingRoute

# Where a mixture's state counts its answers, and begins with what it says of every expert: the rows it answered, its cost,
# whether it is awake, and its steps. And how many choices for each expert come before those for the rows.
_KEPT, _ANSWERS, _FIXED, _STEPS, _CHOSEN = 2, 4, 9, 3, 7
# How many counts stand for an expert that is a mixture itself.
_NESTED = 6
# The steps of an answer and a lesson, which the library takes together where it can.
_CALLED: Final = ("rows", "backward", "reward", "step")
_NONE: Final = lend(array("f"))


def _taught(expert: MultilayerGLE | ExpertNetwork, options: RowOptions) -> RowTrainer | ExpertNetwork:
    """An expert as a mixture keeps it."""
    if not isinstance(expert, ExpertNetwork):
        return RowTrainer(expert, **options)
    refuse_own(expert, ExpertNetwork, _CALLED, "the library runs the mixtures among a mixture's experts by itself, so do it in the outer one")
    return expert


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

    The mixture keeps what its networks learn side by side in arrays of its
    own, and their layers' buffers become live views there.
    """

    _own_copy = "an ExpertNetwork of copies of its networks"
    experts: tuple[RowTrainer | ExpertNetwork, ...]
    router: RowTrainer
    signals: array[float]
    _answers: memoryview[Any]

    def __init__(self, experts: Iterable[MultilayerGLE | ExpertNetwork], router: MultilayerGLE, *, keep: int = 1,
                 price: float = 0.0, costs: Sequence[float] | None = None, entropy: float = 0.0, seed: int = 0,
                 **options: Unpack[RowOptions]) -> None:
        self.experts = tuple(_taught(expert, options) for expert in experts)
        self.router = RowTrainer(router, **options)
        count = len(self.experts)
        self._inputs, self._outputs = self.router._inputs, self.experts[0]._outputs if count else 0
        if ({(expert._inputs, expert._outputs) for expert in self.experts} != {(self._inputs, self._outputs)}
                or self.router._outputs != count):
            raise ValueError("the experts must read what the router reads and answer alike, and it must score each one")
        if not 1 <= keep <= count:
            raise ValueError("keep must be at least one and no more than the experts")
        if costs is not None and len(costs) != count:
            raise ValueError("costs must have a number for each expert")
        if self.router._credit != "reverse":
            raise ValueError("a mixture answers each row on its own, so it takes credit='reverse'")
        momentum, nesterov, adam = self.router._rule
        self._threads = self.router._threads
        self._workers = choice(self._threads)
        self._step = Step(0.0, self.router._weight_decay, momentum, adam["second_decay"], adam["epsilon"], nesterov,
                          adam["stepping"], self._threads)
        self._wanted = len(_wanted_moments(momentum, adam))
        # What an expert costs follows from the experts there are, unless it was given.
        self._price = price if costs is None else None
        self.signals, self._answers = array("f"), memoryview(array("f"))
        self._move_in(keep, begin=(c_uint64(keep), byref(Rule(price, entropy, seed & 0xffffffff)),
                                   *lend(array("d", () if costs is None else costs))))
        self._set_prices()

    # The arrays, and the networks in them.

    def _networks(self, experts: Sequence[RowTrainer | ExpertNetwork]) -> list[MultilayerGLE]:
        """The router and those of these experts that are networks."""
        return [self.router.network, *(expert.network for expert in experts if isinstance(expert, RowTrainer))]

    def _describe(self, experts: Sequence[RowTrainer | ExpertNetwork]) -> tuple[DenseNetwork, list[DenseNetwork | None],
                                                                              array[int], array[float]]:
        """The router and these experts in the library's layout, with the counts and the cells that the experts share.

        One that is a mixture itself has counts alone.
        """
        moments = moments_of(self._networks(experts), self._wanted)
        router = described(self.router.network, self.router.network._layers[0].batch, moments, len(experts))
        natives: list[DenseNetwork | None] = []
        sets, size = [], 0
        for expert in experts:
            native = None if isinstance(expert, ExpertNetwork) else described(expert.network, 1, moments)
            natives.append(native)
            sets.append(self._nested(1, moments) if native is None else native._counts[:])
            size += 0 if native is None else len(native._cells)
        whole, first = array("f", bytes(4 * size)), 0
        for native in natives:
            if native is not None:
                past = first + len(native._cells)
                native._keep_in(native._counts, memoryview(whole)[first:past])  # type: ignore[arg-type]  # a view of floats
                first = past
        # One set of counts stands for networks of one shape.
        alike = None not in natives and sets.count(sets[0]) == len(sets)
        return router, natives, sets[0] if alike else joined(sets, "Q"), whole

    def _nested(self, behind: int, moments: int) -> array[int]:
        """The counts of an expert that is a mixture itself, and comes so far behind this one in the list of them."""
        counts = array("Q", bytes(8 * _NESTED))
        finished(quick("mixtures_nest")(*lend(counts), *map(c_uint64, (behind, self._inputs, self._outputs, moments))))
        return counts

    def _keep_arrays(self, arrays: MixtureArrays) -> None:
        self._arrays, self._mixture = arrays, arrays.lent
        self._list()

    def _list(self) -> None:
        """List this mixture before those among its experts, as the library takes them."""
        self._inner: list[ExpertNetwork] = []
        self._inner_lent, self._everyone = [], [self]
        place, counts = 0, self._arrays.expert_counts
        for expert, native in zip(self.experts, self._natives[1]):
            if isinstance(expert, ExpertNetwork):
                counts[place:place + _NESTED] = self._nested(len(self._everyone), self._natives[0]._counts[4])
                self._inner.append(expert)
                self._inner_lent.append(expert._lent)
                self._everyone += expert._everyone
            place += _NESTED if native is None else len(native._counts)
        self._lent = listed([mixture._arrays for mixture in self._everyone])
        # Each one learns by the rule it was made with.
        self._rules = (Step * len(self._everyone))(*(mixture._step for mixture in self._everyone))

    def _move_in(self, keep: int, state: array[float] | None = None, begin: tuple[Any, ...] | None = None) -> None:
        """Take the networks' parameters, and the Adam steps they have taken, into arrays of the mixture's own."""
        networks = self._networks(self.experts)
        layers = [layer for network in networks for layer in network._layers]
        if len(set(map(id, layers))) != len(layers) or len(set(map(id, self.experts))) != len(self.experts):
            raise ValueError("a mixture takes experts and a router that are networks of their own")
        router, natives, counts, cells = self._describe(self.experts)
        self._natives = router, natives
        self._keep_arrays(MixtureArrays(router, (counts, cells), keep,
                                        max(self._arrays.room[0] if state is not None else 1, router.batch), state))
        if begin is not None:
            finished(quick("mixture_begin")(*self._mixture, *begin))
        self._watch()
        for network, native, clock in self._seats:
            move_in(network, native, clock)
        self._seen = _latest_change[0]

    def _watch(self) -> None:
        """Note which network is where, and let each one say when it changes."""
        router, natives = self._natives
        steps = memoryview(self._arrays.state)[_FIXED + _STEPS * len(self.experts):]
        self._changes = BindingRevision()
        self._seats = [(self.router.network, router, memoryview(router._counts)[3:4])]
        self.router.network._watch_expert_bindings(self._changes)
        for place, (expert, native) in enumerate(zip(self.experts, natives)):
            if isinstance(expert, RowTrainer) and native is not None:
                self._seats.append((expert.network, native, steps[place:place + 1]))
                expert.network._watch_expert_bindings(self._changes)

    def _take_changes(self) -> None:
        """Take in the networks whose layers have got other buffers or settings."""
        for network, native, clock in self._seats:
            if any(layer._revision > self._seen for layer in network._layers):
                now = described(network, native.batch, moments_of([network], native._counts[4]))._counts
                if now[:2] != array("Q", native._counts[:2]) or now[4:] != array("Q", native._counts[4:]):
                    self._check_settled()
                    self._move_in(self._keep, self._arrays.state)
                    self._set_prices()
                    return
                move_in(network, native, clock)
        self._seen = _latest_change[0]

    def _ready(self, rows: int = 1, keep: int = 1) -> tuple[Any, ...]:
        """The list of mixtures for the library, which knows of every change by now and has room for so many rows."""
        if self._changes.mark > self._seen:
            self._take_changes()
        room = self._arrays.room
        if rows > room[0] or keep > room[1]:
            old = self._arrays
            wider = MixtureArrays(old.router, (old.expert_counts, old.expert_cells), max(keep, room[1]), max(rows, room[0]), old.state)
            finished(quick("mixtures_widen")(*listed([old]), *listed([wider])))
            self._keep_arrays(wider)
        if self._inner and [expert._ready(rows) for expert in self._inner] != self._inner_lent:
            self._list()
        return self._lent

    def _arrange(self, rows: int, keep: int) -> None:
        """Answer so many rows at a time by `keep` experts each, in the calls that go through many examples."""
        finished(quick("mixtures_arrange")(*self._ready(rows, keep), c_uint64(rows), c_uint64(keep)))

    def _set_prices(self) -> None:
        if self._price is not None:
            finished(quick("mixtures_price")(*self._ready(), c_double(self._price)))

    def _part(self, number: int) -> memoryview[float]:
        """What the state says of every expert."""
        count = len(self.experts)
        return memoryview(self._arrays.state)[_FIXED + number * count:_FIXED + (number + 1) * count]  # type: ignore[return-value]  # its numbers are FP64

    # What the mixture says of itself.

    @property
    def _keep(self) -> int:
        return int(self._arrays.state[_KEPT])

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
        state, first = self._arrays.state, _CHOSEN * len(self.experts) + 1
        kept, rows = self._keep, int(state[0]) if state[_ANSWERS] else 0
        return [self._arrays.choices[place:place + kept].tolist() for place in range(first, first + rows * kept, kept)]

    # Which experts there are.

    def sleep(self, expert: int) -> None:
        """Keep the router from choosing an expert until it is woken."""
        self._wake(expert, 0)

    def wake(self, expert: int) -> None:
        self._wake(expert, 1)

    def _wake(self, expert: int, awake: int) -> None:
        finished(quick("mixture_wake")(*self._mixture, c_uint64(range(len(self.experts))[expert]), choice(awake)))

    def _check_settled(self) -> None:
        # The library notes there which gradients wait.
        if any(self._arrays.choices[-2:]):
            raise RuntimeError("gradients still wait for a step: take it first")

    def split(self, expert: int, *, nudge: float = 0.1, seed: Seed | None = None) -> int:
        """Add a copy of an expert, scored as it is and with weights `nudge` away from its own, and return its place."""
        count = len(self.experts)
        if not isinstance(self.experts[expert], RowTrainer):
            raise ValueError("an ExpertNetwork among the experts cannot be split")
        self._regroup([*range(count), range(count)[expert]], nudge, seed)
        return count

    def remove(self, expert: int) -> None:
        """Do without an expert. Those after it move one place forward."""
        members = list(range(len(self.experts)))
        del members[expert]
        if not members:
            raise ValueError("as many experts as answer a row must be left awake")
        self._regroup(members)

    def _regroup(self, members: Sequence[int], nudge: float = 0.0, seed: Seed | None = 0) -> None:
        """Go on with the experts of these numbers, where one that is there again is a new copy."""
        self._ready()
        draw = seed if type(seed) is int and 0 <= seed < 2**64 else Random(seed).getrandbits(64)
        old, keep, experts = self._arrays, self._keep, [self.experts[member] for member in members]
        router, natives, counts, cells = self._describe(experts)
        arrays = MixtureArrays(router, (counts, cells), keep, max(old.room[0], router.batch))
        finished(quick("mixture_regroup")(*old.lent, *arrays.lent, c_uint64(keep), *lend(array("I", members)), c_double(nudge),
                                          c_uint64(draw)))
        self.experts = tuple(expert.on(expert.network.copy()) if isinstance(expert, RowTrainer) and expert in experts[:place] else expert
                             for place, expert in enumerate(experts))
        self.router = self.router.on(resized(self.router.network, -1, members))
        self._natives = router, natives
        self._keep_arrays(arrays)
        self._watch()
        for network, native, clock in self._seats:
            move_in(network, native, clock, filled=True)
        self._seen = _latest_change[0]
        self._set_prices()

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
        pace = _finite_fp32(eta, "eta")
        for rule in self._rules:
            rule.eta = pace
        return byref(self._rules), c_size_t(len(self._rules))

    # Learning from many examples in one call.

    def _apart(self, *values: Floats) -> None:
        """Refuse numbers that change while a call learns from them, as they are the weights themselves."""
        learning = id(self._arrays.expert_cells), id(self._arrays.router._cells)
        if any(id(as_view(part).obj) in learning for part in values):
            raise ValueError("examples must not lie in the weights that learn from them")

    def _examples(self, inputs: Numbers, targets: Numbers, batch: SupportsIndex) -> tuple[Floats, Floats, int, int]:
        """The examples' inputs and targets, flat, how many examples there are, and how many of them a batch takes."""
        seen, wanted, batch = flat(inputs, "inputs"), flat(targets, "targets"), index(batch)
        self._apart(seen, wanted)
        examples, left = divmod(len(seen), self._inputs)
        if batch < 1 or examples < 1 or left:
            raise ValueError("batch must be at least 1, and inputs whole rows")
        if self._inner:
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
        self._step.eta = _finite_fp32(eta, "eta")
        self._check_settled()
        self._arrange(rows, self._keep)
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
        if self._inner:
            raise ValueError("train_routes() takes experts that are networks, and not mixtures")
        schedule = routes if isinstance(routes, PackedTrainingRoutes) else pack(routes, self._inputs, self._outputs)
        if (eta is None) != (schedule._rates is not None):
            raise ValueError("supply eta, or a packed schedule with rates")
        self._apart(schedule._inputs, schedule._signals)
        rule, _ = self._paced(0.0 if eta is None else eta)
        rows, result = schedule._batch_size, schedule._result(self._inputs, self._outputs)
        self._check_settled()
        finished(quick("mixtures_follow")(*self._ready(rows), rule, c_uint64(rows), *schedule._lent(), *lend(result.answers),
                                          *(_NONE if result.input_signals is None else lend(result.input_signals))))
        return result if schedule is routes else schedule._apart(result)
