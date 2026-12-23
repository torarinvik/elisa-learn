"""A network of experts that each answer a share of the rows."""

from __future__ import annotations

from array import array
from operator import add
from typing import TYPE_CHECKING, TypedDict, TypeVar, overload

from .._arguments import _finite_fp32, _weight_keep
from .._credit import RowTrainer
from .._credit._buffers import Workspace, flat, zeros
from .._descent import _ADAM_STEP_LIMIT, _descent, _wanted_moments
from .._layers import DenseGLE, _cpu_backend
from .._network import MultilayerGLE
from .._random_state import random_state
from ..plasticity import resized
from ._bindings import BoundExperts
from ._fit import fit
from ._route_schedule import _ExpertBindingRevision, _NestedRoute, _PendingUpdates
from ._routes import prepare_flat_routes, retain_route_parameters, train_routes

_NONE, _NO_OFFSETS = array("f"), array("Q")

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from typing_extensions import Unpack

    from .._types import Floats, LayerRecord, Lent, LentRecord, Numbers, RowOptions, Seed
    from ._route_schedule import PackedRouteResult, PackedTrainingRoutes
    from ._routes import _RetainedRoutes, FlatRoutes, TrainingRoute

    Cell = TypeVar("Cell", int, float)


class Choice(TypedDict):
    """Which experts answer each row, best first, and with what share, and where each expert's rows are among theirs."""
    chosen: Lent
    shares: Lent
    kept: int
    places: Lent
    starts: Lent


class ExpertNetwork(BoundExperts):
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
    """
    router: RowTrainer
    signals: array[float]

    def __init__(self, experts: Iterable[MultilayerGLE | ExpertNetwork], router: MultilayerGLE, *, keep: int = 1,
                 price: float = 0.0, costs: Sequence[float] | None = None, entropy: float = 0.0, seed: int = 0,
                 **options: Unpack[RowOptions]) -> None:
        self.experts: list[RowTrainer | ExpertNetwork] = [
            expert if isinstance(expert, ExpertNetwork) else RowTrainer(expert, **options)
            for expert in experts]
        self.router = RowTrainer(router, **options)
        count = len(self.experts)
        self._inputs, self._outputs = self.router._inputs, self.experts[0]._outputs if count else 0
        shapes = {(expert._inputs, expert._outputs) for expert in self.experts}
        if shapes != {(self._inputs, self._outputs)} or self.router._outputs != count:
            raise ValueError("the experts must read what the router reads and answer alike, and it must score each one")
        if not 1 <= keep <= count:
            raise ValueError("keep must be at least one and no more than the experts")
        if costs is not None and len(costs) != count:
            raise ValueError("costs must have a number for each expert")
        self._price, self._given_costs = price, None if costs is None else list(costs)
        self._entropy, self._seed, self._step = entropy, seed, 0
        self._awake = array("I", [1]) * count
        self._choice: Choice = {
            "chosen": array("I"), "shares": array("f"), "kept": keep, "places": array("I"), "starts": array("I")}
        # How many lessons from rewards there were, and what rows earn on average.
        self._memory, self.signals = array("d", [0.0, 0.0]), array("f")
        self._route_usage: array[int] | None = array("Q", [0]) * count
        self._usage_bound = 0
        self._set_up()

    @property
    def _earned(self) -> int:
        return int(self._memory[0])

    @property
    def usage(self) -> list[int]:
        """Live per-expert row counts, materialized on first inspection."""
        if self._route_usage is not None:
            self.usage = self._route_usage.tolist()
        return self._usage

    @usage.setter
    def usage(self, counts: list[int]) -> None:
        self._usage = counts
        self._route_usage = None

    def _usage_counts(self) -> array[int] | list[int]:
        """Internal edits should not expose the public list."""
        return self._route_usage if self._route_usage is not None else self._usage

    def _set_up(self) -> None:
        """Fit what is kept for every expert to the experts there are."""
        count, costs = len(self.experts), self._given_costs
        if costs is None:
            costs = [expert.work for expert in self.experts]
            largest = max(costs) or 1.0
            costs = [work / largest for work in costs]
        self._costs = array("f", (self._price * cost for cost in costs))
        self._starts = array("I", [0]) * (count + 1)
        self._choice["places"], self._choice["starts"] = array("I"), self._starts
        self._active = memoryview(array("I", [0]) * count)
        self._nested = memoryview(array("I", [0]) * count)
        self._empty_depths = array("I", [0]) * count
        self._router_gradients: array[float] | None = None
        self._route_pending = array("I", [0]) * count
        self._taken = array("I", [0]) * count
        self._ran, self._kept = (), Workspace()
        self._inner_ran: Sequence[int] = ()
        self._over: float = 1
        self._pending: _PendingUpdates | None = None
        self._router_taught = self._rewarded = self._taught = False
        self._networks = {place: expert.network for place, expert in enumerate(self.experts)
                          if isinstance(expert, RowTrainer)}
        self._forward_valid = False
        self._children = {place: _NestedRoute(expert) for place, expert in enumerate(self.experts)
                          if isinstance(expert, ExpertNetwork)}
        self._retained_routes: _RetainedRoutes | None = None
        self._bound_at = self._gradients = self._route_binding = None
        self._flat_route_parameters: FlatRoutes | None = None
        # The router's gradient size and its flat activation kinds for its current layer
        # records, and the last flat work record.
        self._router_gradient_size: tuple[list[LayerRecord], int] | None = None
        self._router_activations: tuple[list[LayerRecord], memoryview[int] | None] | None = None
        self._flat_work: tuple[memoryview[float], array[float], tuple[object, ...], LentRecord] | None = None
        self._moment_names, self._moment_buffers = (), []
        self._unclearable_moments = None
        self._expert_binding_revision = None
        if all(type(network) is MultilayerGLE and all(type(layer) is DenseGLE for layer in network._layers)
               for network in self._networks.values()):
            self._expert_binding_revision = _ExpertBindingRevision()
            for network in self._networks.values():
                network._watch_expert_bindings(self._expert_binding_revision)

    @property
    def work(self) -> float:
        """How many weights an answer takes: the router's, and the experts' on average."""
        return self.router.work + self._choice["kept"] * sum(expert.work for expert in self.experts) / len(self.experts)

    @property
    def chosen(self) -> list[list[int]]:
        """The experts that answered each of the latest rows, best first, as a list for each row."""
        chosen, kept = self._choice["chosen"], self._choice["kept"]
        return [chosen[start:start + kept].tolist() for start in range(0, len(chosen), kept)]

    def sleep(self, expert: int) -> None:
        """Keep the router from choosing an expert until it is woken."""
        if sum(self._awake) - self._awake[expert] < self._choice["kept"]:
            raise ValueError("as many experts as answer a row must stay awake")
        self._awake[expert] = 0

    def wake(self, expert: int) -> None:
        self._awake[expert] = 1

    def _check_layout_change(self, *, training: bool = False) -> None:
        if not training and self._retained_routes is not None:
            raise ValueError("release retained route parameters before changing layout")
        if self._router_taught or self._taught or (self._pending is not None and self._pending.counts is not None):
            raise RuntimeError("call step() before changing a team with pending gradients")

    def split(self, expert: int, *, nudge: float = 0.1, seed: Seed | None = None) -> int:
        """Add a copy of an expert, scored as it is and with weights `nudge` away from its own, and return its place."""
        self._check_layout_change()
        if not isinstance(source := self.experts[expert], RowTrainer):
            raise ValueError("an ExpertNetwork among the experts cannot be split")
        random, network = random_state(seed), source.network.copy()
        for layer in network.layers:
            _cpu_backend().nudge_weights(layer.weights, nudge, random)
        self._score([*range(len(self.experts)), expert])
        self.experts.append(source.on(network))
        if self._given_costs is not None:
            self._given_costs.append(self._given_costs[expert])
        self._awake.append(1)
        self._usage_counts().append(0)
        self._set_up()
        return len(self.experts) - 1

    def remove(self, expert: int) -> None:
        """Do without an expert. Those after it move one place forward."""
        self._check_layout_change()
        if sum(self._awake) - self._awake[expert] < self._choice["kept"]:
            raise ValueError("as many experts as answer a row must be left awake")
        self._score([place for place in range(len(self.experts)) if place != expert])
        for kept in (self.experts, self._awake, self._usage_counts(), self._given_costs):
            if kept is not None:
                kept.pop(expert)
        self._set_up()

    def _score(self, experts: Sequence[int]) -> None:
        """Let the router score these experts, as it did each of them before."""
        self.router = self.router.on(resized(self.router.network, -1, experts))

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
        return train_routes(self, routes, eta)

    prepare_flat_routes = prepare_flat_routes
    retain_route_parameters = retain_route_parameters
    fit = fit

    def _fit_choice(self, places: int) -> None:
        if len(self._choice["chosen"]) != places or len(self._choice["places"]) != places:
            self._choice["chosen"], self._choice["shares"] = array("I", [0]) * places, zeros(places)
            self._choice["places"] = array("I", [0]) * places
            self._places: memoryview[int] = memoryview(self._choice["places"])

    def rows(self, inputs: Numbers, *, explore: bool = False) -> memoryview[float]:
        """Answer rows of inputs, flat, and return the answers, flat and live. signals is then as long.

        With explore=True the router draws the experts, as reward() needs.
        """
        self._forward_valid = False
        backend, seen = _cpu_backend(), flat(inputs, "inputs")
        if self._taught or self._rewarded:
            self._remember_updates()
        scores = self.router.rows(seen)
        rows, take = len(seen) // self._inputs, self._kept.take
        places = rows * self._choice["kept"]
        self._fit_choice(places)
        self._bound()
        # Past what 64 bits hold, the counts are Python's own numbers.
        usage = self._route_usage if self._usage_bound + places < (1 << 64) else None
        counts = array("Q", bytes(8 * len(self.experts))) if usage is None else usage
        self._own_inputs = take("inputs", places * self._inputs)
        selection = backend.route_experts(scores, self._awake, self._choice,
                                          take("routing", len(scores)) if explore else _NONE, self._seed, self._step,
                                          self._widths, self._active, self._nested, seen, self._own_inputs, counts)
        if not selection["active"]:
            raise ValueError("as many experts as answer a row must be awake")
        self._step, self._scores = self._step + 1, scores
        self._ran = self._active[:selection["active"]]
        self._inner_ran = self._nested[:selection["nested"]]
        self._usage_bound += places
        if usage is None:
            self.usage[:] = map(add, self.usage, counts)
        self._selected = None
        self._own_answers = take("answers", places * self._outputs)
        self._own_signals = take("signals", places * self._outputs)
        self._rates = take("rates", selection["rates"])
        answers = take("joined", rows * self._outputs)
        self._run_experts(answers, explore)
        if len(self.signals) == len(answers):
            backend.fill_values(self.signals, 0.0)
        else:
            self.signals = zeros(len(answers))
        self._forward_valid = True
        return answers

    def _run_experts(self, answers: memoryview[float], explore: bool) -> None:
        """Let every expert answer what it was sent, its rows after those of the expert before it, and mix that."""
        backend, nested = _cpu_backend(), self._inner_ran
        if self._rates and not backend.answer_experts(*self._selected_bindings(), self._choice, self._own_inputs,
                                                      self._rates, self._own_answers, _NONE if nested else answers):
            raise ValueError("inputs must match the experts' dimensions")
        for position in nested:
            route = self._children[position]
            child: ExpertNetwork = self.experts[position]  # type: ignore[assignment]  # as nested experts are
            if child is not route.owner:
                pending = self._pending
                if (pending is not None and pending.counts is not None
                        and pending.starts[position] != pending.starts[position + 1]):
                    raise RuntimeError("call step() before replacing a child with pending updates")
                route.owner = child
            self._part(self._own_answers, position)[:] = child.rows(
                self._part(self._own_inputs, position), explore=explore)
            route.generation = child._step
        if nested and not backend.mix_answers(self._choice, self._own_answers, answers):
            raise ValueError("expert answers do not match the selected rows")

    def _check_forward(self) -> None:
        """Check the entire active route before any branch accumulates gradients."""
        if not self._forward_valid:
            raise RuntimeError("run a successful forward pass before training")
        for position in self._inner_ran:
            route = self._children[position]
            child = route.owner
            if child is not self.experts[position] or child._step != route.generation:
                raise RuntimeError("nested expert changed since forward pass")
            child._check_forward()

    def _part(self, values: memoryview[Cell], expert: int) -> memoryview[Cell]:
        """One expert's part of something that every place has its share of."""
        width = len(values) // self._starts[-1]
        return values[self._starts[expert] * width:self._starts[expert + 1] * width]

    def backward(self, signals: Numbers | None = None, *, input_signals: bool = False,
                 over: float | None = None) -> array[float] | None:
        """Add the gradient for the signals at the answers without moving a weight yet, as RowTrainer.backward()."""
        self._check_forward()
        return self._backward(signals, input_signals=input_signals, over=over)

    def _backward(self, signals: Numbers | None, *, input_signals: bool, over: float | None) -> array[float] | None:
        given = self.signals if signals is None else flat(signals, "signals")
        if len(given) != len(self.signals):
            raise ValueError("signals must match the rows' answers")
        rows, several = len(given) // self._outputs, self._choice["kept"] > 1
        self._over = rows if over is None else over
        below = zeros(rows * self._inputs if input_signals else 0)
        self._teach_experts(given, below, self.router.signals if several else _NONE)
        if several:
            asked = self._teach_router(input_signals)
            if asked is not None and not _cpu_backend().add_scaled(below, asked, 1.0):
                raise ValueError("router and expert input signals must have the same length")
        return below if input_signals else None

    def _teach_experts(self, signals: Floats | None = None, below: Floats = _NONE, asked: Floats = _NONE) -> None:
        """Take in what the answers are asked for, or without signals what each expert's own already are.

        below receives what that asks of the rows' inputs, and asked what it asks of the router's scores.
        """
        backend, choice, nested = _cpu_backend(), self._choice, self._inner_ran
        places = len(choice["places"])
        grouped: LentRecord = {"inputs": self._own_inputs, "answers": self._own_answers, "signals": self._own_signals,
                   "below": self._kept.take("below", len(below) * choice["kept"]),
                   "worth": self._kept.take("worth", places)}
        dense = self._selected_bindings() if self._rates else None
        share, offsets = 1.0 / self._over, _NO_OFFSETS if self._selected is None else self._offsets
        if dense is not None and signals is not None and not nested:
            taught = backend.teach_experts(*dense, choice, signals, self._rates, grouped, share, self._gradients,
                                           offsets, below, asked)
        else:
            if signals is not None and not backend.credit_answers(choice, signals, grouped):
                raise ValueError("expert credit does not match the selected rows")
            for position in nested:
                own = self._children[position].owner._backward(
                    self._part(self._own_signals, position), input_signals=bool(below), over=self._over)
                if below:
                    self._part(grouped["below"], position)[:] = own  # type: ignore[assignment]  # asked for with `below`
            taught = dense is None or backend.reverse_experts(*dense, self._rates, grouped, share, self._gradients, offsets)
        if not taught:
            raise ValueError("the experts must keep the shape they had when they answered")
        self._taught = True
        if nested and signals is not None and not backend.settle_experts(choice, grouped, below, asked, len(self.experts)):
            raise ValueError("expert input signals do not match the selected rows")

    def _teach_router(self, input_signals: bool = False) -> Floats | None:
        """Take in what the router's scores are asked for by now."""
        asked = self.router.backward(input_signals=input_signals, over=self._over)
        _cpu_backend().fill_values(self.router.signals, 0.0)
        self._router_taught = True
        return asked

    def reward(self, rewards: Numbers) -> float:
        """Teach the router from a reward for each of the latest rows, which it explored, and return their mean.

        Call it after backward().
        """
        self._check_forward()
        return self._reward(flat(rewards, "rewards"))

    def _reward(self, rewards: Floats) -> float:
        earned = _cpu_backend().reward_router(self._scores, self._awake, self._costs, self._entropy, self._choice,
                                              rewards, self.router.signals, self._memory)
        if earned != earned:
            raise ValueError("rewards must be numbers, one for each row")
        self._teach_router()
        for position in self._inner_ran:
            places = self._part(self._places, position)
            own = self._kept.take("rewards", len(places))
            if not _cpu_backend().gather_rows(rewards, places, self._choice["kept"], own):
                raise ValueError("nested rewards do not match the selected rows")
            child = self._children[position].owner
            child._reward(own)
        self._rewarded = bool(self._inner_ran)
        return earned

    def _remember_updates(self) -> None:
        if self._pending is None:
            self._pending = _PendingUpdates(len(self.experts))
        self._pending.remember(self._team, self._taught)
        self._taught = self._rewarded = False

    def step(self, eta: float) -> None:
        """Apply accumulated gradients once to each participating expert and the trained router."""
        rate = _finite_fp32(eta, "eta")
        pending = self._pending if self._pending is not None and self._pending.counts is not None else None
        if not (self._router_taught or self._taught or pending is not None):
            return
        self._forward_valid = False
        if self._router_taught:
            self.router.step(eta)
            self._router_taught = False
        if pending is not None:
            if self._taught or self._rewarded:
                self._remember_updates()
            active = pending.active[:pending.counts["active"]]
            nested = pending.nested[:pending.counts["nested"]]
        elif self._taught:
            active, nested = self._ran, self._inner_ran
        elif self._rewarded:
            active = nested = self._inner_ran
        else:
            return
        if len(active) != len(nested):
            self._step_experts(rate, active, pending)
        for position in nested:
            self._children[position].owner.step(eta)
        if pending is not None:
            pending.counts = None
        self._taught = self._rewarded = False

    def _step_experts(self, eta: float, active: Sequence[int], pending: _PendingUpdates | None) -> None:
        momentum, nesterov, adam = _descent(*self.router._descent, 0)
        moments = _wanted_moments(momentum, adam)
        if moments:
            for position in active:
                network = self._networks.get(position)
                if network is not None:
                    network._start_moments(moments)
                    if adam["stepping"]:
                        self._taken[position] = min(network._adam_steps, _ADAM_STEP_LIMIT)
        if pending is not None:
            records, _, full = self._bound()
            team = pending.layout
            team["threads"] = full["threads"]
            # At high coverage, reuse the existing layer list. The schedule
            # still skips idle experts, including their optimizer state.
            if len(active) * 5 >= len(self.experts) * 4:
                team["depths"] = full["depths"]
            else:
                records = pending.records
                team["depths"] = pending.depths
                self._pack_layers(active, records, team)
        else:
            records, _, team = self._selected_bindings()
        keep = _weight_keep(eta, self.router._weight_decay)
        gradients = self._gradients
        assert gradients is not None  # as the experts that ran are bound
        rule = gradients, self._taken, eta, keep, momentum, nesterov, adam
        if records is self._records:
            moved = _cpu_backend().step_team(records, team, *rule)
        else:
            moved = _cpu_backend().step_sparse_team(records, team, *rule, self._offsets)
        if not moved:
            raise ValueError("the experts must keep the shape they had when they answered")
        if adam["stepping"]:
            for position in active:
                if position in self._networks:
                    self._networks[position]._adam_steps += 1

    def learn(self, eta: float, signals: Numbers | None = None, *, rewards: Numbers | None = None) -> None:
        """Learn from the signals at the latest answers and, if given, the rows' rewards."""
        self.backward(signals)
        if rewards is not None:
            self.reward(rewards)
        self.step(eta)
