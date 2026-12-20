"""A network of experts that each answer a share of the rows."""

from __future__ import annotations

from array import array
from random import Random

from .._arguments import _finite_fp32, _weight_keep
from .._credit import RowTrainer
from .._credit._buffers import Workspace, flat, zeros
from .._descent import _ADAM_STEP_LIMIT, _descent, _wanted_moments
from .._layers import DenseGLE, _cpu_backend, _latest_change
from .._network import MultilayerGLE
from ..plasticity import resized
from ._routes import prepare_flat_routes, refresh_route_binding, restore_cleared_moments, train_routes


class _ExpertBindingRevision:
    __slots__ = ("mark", "__weakref__")

    def __init__(self):
        self.mark = 0


class _NestedRoute:
    """One child owns both the latest forward pass and any pending update at its slot."""

    __slots__ = ("owner", "generation")

    def __init__(self, owner):
        self.owner = owner
        self.generation = None


class _PendingUpdates:
    """Reusable native schedule for credit spanning several forward passes."""

    def __init__(self, count):
        self.starts = array("I", [0]) * (count + 1)
        self.records = []
        self.depths = array("I", [0]) * count
        self.layout = dict(starts=self.starts)
        self.active = memoryview(array("I", [0]) * count)
        self.nested = memoryview(array("I", [0]) * count)
        self.counts = None

    def remember(self, team, gradients):
        backend = _cpu_backend()
        schedule = backend.schedule_team if gradients else backend.schedule_routers
        counts = schedule(team["depths"], team["starts"], self.counts is None,
                          self.starts, self.active, self.nested)
        if not counts["active"]:
            raise ValueError("the expert schedule must match the network layout")
        self.counts = counts


class ExpertNetwork:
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

    def __init__(self, experts, router, *, keep=1, price=0.0, costs=None, entropy=0.0, seed=0, **options):
        self.experts = [expert if isinstance(expert, ExpertNetwork) else RowTrainer(expert, **options)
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
        self._choice = dict(chosen=array("I"), shares=array("f"), kept=keep)
        self._baseline, self._earned, self.signals = 0.0, 0, array("f")
        self._route_usage = array("Q", [0]) * count
        self._usage_bound = 0
        self._set_up()

    @property
    def usage(self):
        """Live per-expert row counts, materialized on first inspection."""
        if self._route_usage is not None:
            self.usage = self._route_usage.tolist()
        return self._usage

    @usage.setter
    def usage(self, counts):
        self._usage = counts
        self._route_usage = None

    def _usage_counts(self):
        """Internal edits should not expose the public list."""
        return self._route_usage if self._route_usage is not None else self._usage

    def _set_up(self):
        """Fit what is kept for every expert to the experts there are."""
        count, costs = len(self.experts), self._given_costs
        if costs is None:
            costs = [expert.work for expert in self.experts]
            largest = max(costs) or 1.0
            costs = [work / largest for work in costs]
        self._costs = array("f", (self._price * cost for cost in costs))
        self._starts = array("I", [0]) * (count + 1)
        self._choice.update(places=array("I"), starts=self._starts)
        self._active = memoryview(array("I", [0]) * count)
        self._nested = memoryview(array("I", [0]) * count)
        self._empty_depths = array("I", [0]) * count
        self._router_gradients = None
        self._route_pending = array("I", [0]) * count
        self._taken = array("I", [0]) * count
        self._ran, self._inner_ran, self._kept = (), (), Workspace()
        self._over, self._router_taught = 1, False
        self._pending = None
        self._rewarded = False
        self._taught = False
        self._networks = {place: expert.network for place, expert in enumerate(self.experts)
                          if isinstance(expert, RowTrainer)}
        self._forward_valid = False
        self._children = {place: _NestedRoute(expert) for place, expert in enumerate(self.experts)
                          if isinstance(expert, ExpertNetwork)}
        self._bound_at = self._gradients = self._route_binding = self._flat_route_parameters = None
        # The router's gradient size and its flat activation kinds for its current layer
        # records, and the last flat work record.
        self._router_gradient_size = self._router_activations = self._flat_work = None
        self._moment_names, self._moment_buffers = (), []
        # The last moment list found to hold only nonempty memoryviews. The list is
        # replaced, never edited, so its identity keeps the finding.
        self._unclearable_moments = None
        self._expert_binding_revision = None
        if all(type(network) is MultilayerGLE and all(type(layer) is DenseGLE for layer in network._layers)
               for network in self._networks.values()):
            self._expert_binding_revision = _ExpertBindingRevision()
            for network in self._networks.values():
                network._watch_expert_bindings(self._expert_binding_revision)

    @property
    def work(self):
        """How many weights an answer takes: the router's, and the experts' on average."""
        return self.router.work + self._choice["kept"] * sum(expert.work for expert in self.experts) / len(self.experts)

    @property
    def chosen(self):
        """The experts that answered each of the latest rows, best first, as a list for each row."""
        chosen, kept = self._choice["chosen"], self._choice["kept"]
        return [chosen[start:start + kept].tolist() for start in range(0, len(chosen), kept)]

    def sleep(self, expert):
        """Keep the router from choosing an expert until it is woken."""
        if sum(self._awake) - self._awake[expert] < self._choice["kept"]:
            raise ValueError("as many experts as answer a row must stay awake")
        self._awake[expert] = 0

    def wake(self, expert):
        self._awake[expert] = 1

    def _check_layout_change(self):
        if self._router_taught or self._taught or (self._pending is not None and self._pending.counts is not None):
            raise RuntimeError("call step() before changing a team with pending gradients")

    def split(self, expert, *, nudge=0.1, seed=None):
        """Add a copy of an expert, scored as it is and with weights `nudge` away from its own, and return its place."""
        self._check_layout_change()
        if not isinstance(self.experts[expert], RowTrainer):
            raise ValueError("an ExpertNetwork among the experts cannot be split")
        generator, network = Random(seed), self.experts[expert].network.copy()
        for layer in network.layers:
            size = nudge * (sum(weight * weight for weight in layer.weights) / len(layer.weights)) ** 0.5
            layer.weights[:] = array("f", (weight + generator.gauss(0.0, size) for weight in layer.weights))
        self._score([*range(len(self.experts)), expert])
        self.experts.append(self.experts[expert].on(network))
        if self._given_costs is not None:
            self._given_costs.append(self._given_costs[expert])
        self._awake.append(1)
        self._usage_counts().append(0)
        self._set_up()
        return len(self.experts) - 1

    def remove(self, expert):
        """Do without an expert. Those after it move one place forward."""
        self._check_layout_change()
        if sum(self._awake) - self._awake[expert] < self._choice["kept"]:
            raise ValueError("as many experts as answer a row must be left awake")
        self._score([place for place in range(len(self.experts)) if place != expert])
        for kept in (self.experts, self._awake, self._usage_counts(), self._given_costs):
            if kept is not None:
                kept.pop(expert)
        self._set_up()

    def _score(self, experts):
        """Let the router score these experts, as it did each of them before."""
        self.router = self.router.on(resized(self.router.network, -1, experts))

    def train_routes(self, routes, *, eta=None):
        """Train dense experts on equally sized TrainingRoute batches in one native call.

        Return independent per-route buffers, or flat buffers for PackedTrainingRoutes.
        An update applies all gradients since the previous update. The last route
        must request an update. Supply eta or a packed schedule with rates.
        Finish pending interactive training first.
        """
        return train_routes(self, routes, eta)

    prepare_flat_routes = prepare_flat_routes

    def _fit_choice(self, places):
        if len(self._choice["chosen"]) != places or len(self._choice["places"]) != places:
            self._choice.update(chosen=array("I", [0]) * places, shares=zeros(places),
                                places=array("I", [0]) * places)
            self._places = memoryview(self._choice["places"])

    def rows(self, inputs, *, explore=False):
        """Answer rows of inputs, flat, and return the answers, flat and live. signals is then as long.

        With explore=True the router draws the experts, as reward() needs.
        """
        self._forward_valid = False
        backend, inputs = _cpu_backend(), flat(inputs, "inputs")
        if self._taught or self._rewarded:
            self._remember_updates()
        scores = self.router.rows(inputs)
        rows, kept = len(inputs) // self._inputs, self._choice["kept"]
        self._fit_choice(rows * kept)
        self._bound()
        if explore:
            tried = self._kept.take("routing", len(scores))
            selection = backend.explore_team(scores, self._awake, self._choice, tried, self._seed, self._step,
                                             self._widths, self._active, self._nested)
        else:
            selection = backend.choose_team(scores, self._awake, self._choice, False, self._seed, self._step,
                                            self._widths, self._active, self._nested)
        if not selection["active"]:
            raise ValueError("as many experts as answer a row must be awake")
        self._step, self._scores = self._step + 1, scores
        self._ran = self._active[:selection["active"]]
        self._inner_ran = self._nested[:selection["nested"]]
        self._usage_bound += rows * kept
        counts = self._usage_counts() if self._usage_bound < (1 << 64) else self.usage
        for position in self._ran:
            counts[position] += self._starts[position + 1] - self._starts[position]
        self._selected = None
        self._run_experts(inputs, rows * kept, explore, selection["rates"])
        answers = self._kept.take("joined", rows * self._outputs)
        backend.fill_values(answers, 0.0)
        backend.put_back_rows(self._own_answers, self._places, kept, self._choice["shares"], answers)
        if len(self.signals) == len(answers):
            backend.fill_values(self.signals, 0.0)
        else:
            self.signals = zeros(len(answers))
        self._forward_valid = True
        return answers

    def _run_experts(self, inputs, places, explore, rates):
        """Let every expert answer what it was sent, its rows after those of the expert before it."""
        backend, take = _cpu_backend(), self._kept.take
        self._own_inputs = take("inputs", places * self._inputs)
        self._own_answers = take("answers", places * self._outputs)
        self._own_signals = take("signals", places * self._outputs)
        backend.gather_rows(inputs, self._places, self._choice["kept"], self._own_inputs)
        self._rates = take("rates", rates)
        if rates and not backend.run_team(*self._selected_bindings(), self._own_inputs, self._rates,
                                          self._own_answers):
            raise ValueError("inputs must match the experts' dimensions")
        for position in self._inner_ran:
            route = self._children[position]
            child = self.experts[position]
            if child is not route.owner:
                pending = self._pending
                if (pending is not None and pending.counts is not None
                        and pending.starts[position] != pending.starts[position + 1]):
                    raise RuntimeError("call step() before replacing a child with pending updates")
                route.owner = child
            self._part(self._own_answers, position)[:] = child.rows(
                self._part(self._own_inputs, position), explore=explore)
            route.generation = child._step

    def _check_forward(self):
        """Check the entire active route before any branch accumulates gradients."""
        if not self._forward_valid:
            raise RuntimeError("run a successful forward pass before training")
        for position in self._inner_ran:
            route = self._children[position]
            child = route.owner
            if child is not self.experts[position] or child._step != route.generation:
                raise RuntimeError("nested expert changed since forward pass")
            child._check_forward()

    @staticmethod
    def _expert_bindings(network, defer_models, moments=()):
        records, models = network._cpu_bindings(1.0, defer_models=defer_models, moments=moments)
        if not defer_models and not models:
            models = [layer._model(1.0) for layer in network._layers]
        return records, models

    def _expert_buffers(self, network, defer_models, moments=()):
        records, models = self._expert_bindings(network, defer_models, moments)
        width = size = 0
        for layer in network._layers:
            width += layer.outputs
        for record in records:
            size += len(record["weights"]) + len(record["bias"])
        return records, models, width, size

    def _refresh_experts(self, change, moments):
        """Keep offsets and scratch storage only when edited experts still fit."""
        previous = self._bound_at
        depths = self._team["depths"]
        updates = []
        for place, network in self._networks.items():
            for layer in network._layers:
                if layer._revision > previous:
                    if moments:
                        network._start_moments(moments)
                        # These allocations are included in the records below.
                        change = _latest_change[0]
                    records, models, width, size = self._expert_buffers(network, self._models is None)
                    if (width != self._widths[place] or len(records) != depths[place]
                            or size != self._offsets[place + 1] - self._offsets[place]):
                        # The full rebuild must also initialize later experts.
                        if moments:
                            for member in self._networks.values():
                                member._start_moments(moments)
                        return _latest_change[0]
                    _, _, start = self._parts[place]
                    updates.append((place, start, records, models))
                    break
        # Publish only after every changed network has validated.
        if updates:
            route_binding = refresh_route_binding(self, updates)
            records = self._records.copy()
            models = None if self._models is None else self._models.copy()
            buffers = self._moment_buffers
            for place, start, own, configuration in updates:
                if self._moment_names and any(
                    record[name] is not records[start + index][name]
                    for index, record in enumerate(own) for name in self._moment_names
                ):
                    # Copy once and replace only the edited experts' spans.
                    if buffers is self._moment_buffers:
                        buffers = buffers.copy()
                    stride = len(self._moment_names)
                    buffers[start * stride:(start + len(own)) * stride] = [
                        record[name] for record in own for name in self._moment_names
                    ]
                records[start:start + len(own)] = own
                if models is not None:
                    models[start:start + len(own)] = configuration
                self._parts[place] = own, configuration, start
            self._records, self._models = records, models
            self._moment_buffers = buffers
            self._compact[0].clear()
            self._compact[1].clear()
            self._selected = None
            self._route_binding = route_binding
        self._bound_at = change
        return change

    def _bound(self, moments=(), *, defer_models=False):
        """Prepare optimizer buffers before collecting the native layer records."""
        # Replacing a buffer changes the layer revision. Clearing one in place
        # leaves the revision unchanged, so check the bound arrays as well.
        initialize = moments and self._moment_names != moments
        cold_moments = moments if initialize and self._bound_at is None else ()
        if initialize and not cold_moments:
            for network in self._networks.values():
                network._start_moments(moments)
        elif moments and self._moment_buffers is not self._unclearable_moments:
            if not all(self._moment_buffers):
                restore_cleared_moments(self, moments)
            elif all(type(buffer) is memoryview for buffer in self._moment_buffers):
                # A memoryview's length is fixed, so these buffers cannot be emptied in place.
                self._unclearable_moments = self._moment_buffers
        change = _latest_change[0]
        if self._bound_at is not None and self._bound_at != change:
            revision = self._expert_binding_revision
            if revision is not None and revision.mark <= self._bound_at:
                self._bound_at = change
            else:
                change = self._refresh_experts(change, () if initialize else moments)
        if self._bound_at != change:
            records, models = [], None if defer_models else []
            widths = array("I", [0]) * len(self.experts)
            self._selected = None
            depths = array("I", [0]) * len(self.experts)
            parts = {}
            offsets = array("Q", [0])
            for place in range(len(self.experts)):
                network = self._networks.get(place)
                if network is None:
                    offsets.append(offsets[-1])
                    continue
                own, own_models, widths[place], size = self._expert_buffers(network, defer_models, cold_moments)
                parts[place] = own, own_models, len(records)
                records += own
                if models is not None:
                    models += own_models
                depths[place] = len(own)
                offsets.append(offsets[-1] + size)
            size = offsets[-1]
            self._parts, self._offsets = parts, offsets
            if self._gradients is not None and len(self._gradients) != size:
                self._gradients = None
            self._records, self._models = records, models
            self._route_binding = None
            self._widths = widths
            self._widest = max(widths)
            self._team = dict(depths=depths, starts=self._starts, threads=self.router._threads)
            self._compact = [], [], dict(self._team, depths=array("I", [0]) * len(depths))
            self._moment_names, self._moment_buffers = (), []
            self._bound_at = _latest_change[0] if cold_moments else change
        if self._gradients is None:
            self._gradients = zeros(self._offsets[-1])
        if moments and self._moment_names != moments:
            self._moment_buffers = [record[name] for record in self._records for name in moments]
            self._moment_names = moments
        if self._models is None and not defer_models:
            # Upgrade an activation-only binding atomically after all models validate.
            parts, models = {}, []
            for place, network in self._networks.items():
                _, configuration = self._expert_bindings(network, defer_models=False)
                own, _, start = self._parts[place]
                parts[place] = own, configuration, start
                models.extend(configuration)
            self._parts, self._models = parts, models
        return self._records, self._models, self._team

    def _selected_bindings(self):
        full = self._bound()
        if len(self._ran) == len(self.experts):
            return full
        if self._selected is None:
            records, models, team = self._compact
            self._pack_layers(self._ran, records, team, models)
            self._selected = self._compact
        return self._selected

    def _pack_layers(self, active, records, team, models=None):
        records.clear()
        if models is not None:
            models.clear()
        depths = team["depths"]
        depths[:] = self._empty_depths
        for place in active:
            if place in self._parts:
                own, configurations, _ = self._parts[place]
                depths[place] = len(own)
                records.extend(own)
                if models is not None:
                    models.extend(configurations)

    def _part(self, values, expert):
        """One expert's part of something that every place has its share of."""
        width = len(values) // self._starts[-1]
        return values[self._starts[expert] * width:self._starts[expert + 1] * width]

    def backward(self, signals=None, *, input_signals=False, over=None):
        """Add the gradient for the signals at the answers without moving a weight yet, as RowTrainer.backward()."""
        self._check_forward()
        return self._backward(signals, input_signals=input_signals, over=over)

    def _backward(self, signals, *, input_signals, over):
        backend, kept = _cpu_backend(), self._choice["kept"]
        signals = self.signals if signals is None else flat(signals, "signals")
        if len(signals) != len(self.signals):
            raise ValueError("signals must match the rows' answers")
        rows = len(signals) // self._outputs
        self._over = rows if over is None else over
        worth = self._kept.take("worth", rows * kept)
        backend.credit_expert(signals, self._own_answers, self._places, self._choice["shares"], kept,
                              self._own_signals, worth)
        below = self._teach_experts(rows if input_signals else 0)
        if kept > 1:
            backend.credit_shares(self._choice, worth, self.router.signals, len(self.experts))
            asked = self._teach_router(input_signals)
            if input_signals:
                backend.add_scaled(below, asked, 1.0)
        return below if input_signals else None

    def _teach_experts(self, rows=0):
        """Take in what the experts' own answers are asked for, and return what so many rows of inputs are."""
        backend, kept = _cpu_backend(), self._choice["kept"]
        own_below = zeros(rows * kept * self._inputs)
        for position in self._inner_ran:
            child = self._children[position].owner
            asked = child._backward(self._part(self._own_signals, position),
                                    input_signals=bool(rows), over=self._over)
            if rows:
                self._part(memoryview(own_below), position)[:] = asked
        if self._rates:
            bindings = self._selected_bindings()
            if self._selected is None:
                accepted = backend.reverse_team(*bindings, self._own_inputs, self._rates, self._own_signals,
                                                1.0 / self._over, self._gradients, own_below)
            else:
                accepted = backend.reverse_sparse_team(*bindings, self._own_inputs, self._rates, self._own_signals,
                                                       1.0 / self._over, self._gradients, own_below, self._offsets)
            if not accepted:
                raise ValueError("the experts must keep the shape they had when they answered")
        self._taught = True
        below = zeros(rows * self._inputs)
        if rows:
            backend.put_back_rows(own_below, self._places, kept, array("f"), below)
        return below

    def _teach_router(self, input_signals=False):
        """Take in what the router's scores are asked for by now."""
        asked = self.router.backward(input_signals=input_signals, over=self._over)
        _cpu_backend().fill_values(self.router.signals, 0.0)
        self._router_taught = True
        return asked

    def reward(self, rewards):
        """Teach the router from a reward for each of the latest rows, which it explored, and return their mean.

        Call it after backward().
        """
        self._check_forward()
        return self._reward(flat(rewards, "rewards"))

    def _reward(self, rewards):
        lesson = dict(awake=self._awake, costs=self._costs, baseline=self._baseline, entropy=self._entropy)
        earned = _cpu_backend().credit_rewards(self._scores, self._choice, rewards, lesson, self.router.signals)
        if earned != earned:
            raise ValueError("rewards must be numbers, one for each row")
        self._earned += 1
        self._baseline += max(0.05, 1.0 / self._earned) * (earned - self._baseline)
        self._teach_router()
        for position in self._inner_ran:
            places = self._part(self._places, position)
            own = self._kept.take("rewards", len(places))
            _cpu_backend().gather_rows(rewards, places, self._choice["kept"], own)
            child = self._children[position].owner
            child._reward(own)
        self._rewarded = bool(self._inner_ran)
        return earned

    def _remember_updates(self):
        if self._pending is None:
            self._pending = _PendingUpdates(len(self.experts))
        self._pending.remember(self._team, self._taught)
        self._taught = self._rewarded = False

    def step(self, eta):
        """Apply accumulated gradients once to each participating expert and the trained router."""
        rate = _finite_fp32(eta, "eta")
        pending = self._pending
        accumulated = pending is not None and pending.counts is not None
        if not (self._router_taught or self._taught or accumulated):
            return
        self._forward_valid = False
        if self._router_taught:
            self.router.step(eta)
            self._router_taught = False
        if accumulated:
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
        if accumulated:
            pending.counts = None
        self._taught = self._rewarded = False

    def _step_experts(self, eta, active, pending):
        momentum, nesterov, adam = _descent(*self.router._descent, 0)
        moments = _wanted_moments(momentum, adam)
        if moments:
            for position in active:
                network = self._networks.get(position)
                if network is not None:
                    network._start_moments(moments)
                    if adam["stepping"]:
                        self._taken[position] = min(network._adam_steps, _ADAM_STEP_LIMIT)
        if pending is not None and pending.counts is not None:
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
        if records is self._records:
            moved = _cpu_backend().step_team(records, team, self._gradients, self._taken, eta,
                                             keep, momentum, nesterov, adam)
        else:
            moved = _cpu_backend().step_sparse_team(records, team, self._gradients, self._taken, eta,
                                                    keep, momentum, nesterov, adam, self._offsets)
        if not moved:
            raise ValueError("the experts must keep the shape they had when they answered")
        if adam["stepping"]:
            for position in active:
                if position in self._networks:
                    self._networks[position]._adam_steps += 1

    def learn(self, eta, signals=None, *, rewards=None):
        """Learn from the signals at the latest answers and, if given, the rows' rewards."""
        self.backward(signals)
        if rewards is not None:
            self.reward(rewards)
        self.step(eta)
