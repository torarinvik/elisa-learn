"""Several objectives at once, and the ways to teach a network from them."""

from __future__ import annotations

from array import array

from .._credit import SignalTrainer
from .._credit._buffers import copied, flat
from .._descent import _descent
from .._layers import _cpu_backend
from ._objective import Block, Objective
from ._outcomes import ChoiceLikelihood, MixtureLikelihood, NormalLikelihood, QuantileError, SquaredError, YesNoLikelihood
from ._representations import (_NO_ORDER, CosineContrast, Decorrelation, DistanceContrast, Invariance, Recognition,
                               Sparsity, TripletContrast, VarianceFloor)

_BUILTINS = {SquaredError: 0, Sparsity: 1, VarianceFloor: 2, Decorrelation: 3, Invariance: 4,
             NormalLikelihood: 5, MixtureLikelihood: 6, ChoiceLikelihood: 7, YesNoLikelihood: 8, QuantileError: 9,
             TripletContrast: 10, Recognition: 11, DistanceContrast: 12, CosineContrast: 13}
_EMPTY = array("f")


class _Batch:
    """Bindings for a single native call, in the order the user supplied."""

    def __init__(self, objectives):
        names = (name for name, member in objectives.items() if type(member) in _BUILTINS)
        slots = {name: i for i, name in enumerate(names)}
        self.members = tuple(objectives[name] for name in slots)
        self.order = bytes(_BUILTINS[type(member)] for member in self.members)
        self.bindings = tuple(enumerate(self.members))
        self.reports = tuple((slots.get(name), name) for name in objectives)
        self.errors = tuple(member for member in self.members if type(member) is SquaredError)
        self.groups = tuple(member for member in self.members if type(member) is Decorrelation)
        self.paired = tuple(member for member in self.members if type(member) in
                            (Invariance, TripletContrast, Recognition, DistanceContrast, CosineContrast))

        def indexed(*types):
            return tuple((i, member) for i, member in self.bindings if type(member) in types)

        self.spreads = indexed(VarianceFloor, NormalLikelihood, MixtureLikelihood)
        self.marked = indexed(DistanceContrast, CosineContrast)
        self.configured = len(self.errors) > 1 or len(self.groups) > 1 or bool(self.marked)
        self.triplets = indexed(TripletContrast)
        self.recognitions = indexed(Recognition)
        self.normals = indexed(NormalLikelihood)
        self.mixtures = indexed(MixtureLikelihood)
        self.quantiles = indexed(QuantileError)
        self.choices = indexed(ChoiceLikelihood)
        self.targets = indexed(NormalLikelihood, MixtureLikelihood, YesNoLikelihood, QuantileError)
        self.scales = array("f", [0.0]) * len(self.members)
        self.powers = self.scales[:]
        self.counts = array("Q", [0]) * len(self.members)
        if self.configured or self.groups:
            self.precisions = [dict(values=_EMPTY) for _ in self.errors]
            self.precision_bindings = tuple(zip(self.errors, self.precisions))
            for slot, (index, _) in enumerate(indexed(SquaredError)):
                self.counts[index] = slot
            # Two names may refer to one generator. Borrow its state once and
            # let each active occurrence draw in declaration order.
            slots = {}
            self.samplers = []
            bindings = []
            self.permutation = array("I")
            for index, member in indexed(Decorrelation):
                key = id(member)
                if key not in slots:
                    slots[key] = len(self.samplers)
                    record = {"state": member._state, "group": member.group}
                    self.samplers.append(record)
                    bindings.append((member, record))
                self.counts[index] = slots[key]
            self.group_bindings = tuple(bindings)
        self.weights = array("d", [0.0]) * len(self.members)
        self.losses = self.weights[:]
        self.sizes = self.weights[:]

    def add(self, collection, rates, signals, inputs):
        for index, member in self.bindings:
            self.weights[index] = member.weight
        if not any(self.weights):
            for name in collection:
                collection.losses[name] = collection.sizes[name] = 0.0
            return 0.0
        block = Block(rates, inputs)
        sampling = bool(self.groups) and (
            self.configured or (self.groups[0].weight and 0 < self.groups[0].group < block.width)
        )
        targets = precision = _EMPTY
        for error in self.errors:
            if error.weight:
                targets = block.input("targets")
                if not self.configured and not sampling:
                    precision = error._precision(block)
                break
        for member in self.paired:
            if member.weight and block.batch % member.parts:
                raise ValueError(f"{type(member).__name__} splits each step's batch into {member.parts} equal parts")
        marks = _EMPTY
        for index, member in self.marked:
            if member.weight:
                if marks is _EMPTY:
                    marks = block.input("alike")
                self.scales[index] = member.margin
        for index, member in self.triplets:
            if member.weight:
                self.scales[index] = member.margin
        for index, member in self.recognitions:
            if member.weight:
                self.scales[index] = member.temperature
        if targets is _EMPTY:
            for _, member in self.targets:
                if member.weight:
                    targets = block.input("targets")
                    break
        for index, member in self.spreads:
            if member.weight:
                self.scales[index] = member.floor
        for index, member in self.normals:
            if member.weight:
                self.powers[index] = member.even
        for index, member in self.mixtures:
            if member.weight:
                self.counts[index] = member.parts
        for index, member in self.quantiles:
            if member.weight:
                self.counts[index] = member.quantiles
                self.scales[index] = member.knee
        answers = _EMPTY
        for index, member in self.choices:
            if member.weight:
                if answers is _EMPTY:
                    answers = block.input("answers")
                self.counts[index] = member.any_right
        if self.configured or sampling:
            try:
                for member, record in self.precision_bindings:
                    if member.weight:
                        record["values"] = member._precision(block)
                if sampling:
                    for member, record in self.group_bindings:
                        record["group"] = member.group if member.weight else 0
                        if 0 < record["group"] < block.width and len(self.permutation) != block.width:
                            self.permutation = array("I", [0]) * block.width
                    total = _cpu_backend().add_sampled_objectives(
                        self.order, self.weights, block.rates, block.width, block.batch, targets, self.precisions,
                        self.scales, self.powers, self.counts, answers, marks, self.samplers, self.permutation,
                        signals, collection._room, self.losses, self.sizes)
                elif self.marked:
                    total = _cpu_backend().add_marked_objectives(
                        self.order, self.weights, block.rates, block.width, block.batch, targets, self.precisions,
                        self.scales, self.powers, self.counts, answers, marks, (),
                        signals, collection._room, self.losses, self.sizes)
                else:
                    total = _cpu_backend().add_configured_objectives(
                        self.order, self.weights, block.rates, block.width, block.batch, targets, self.precisions,
                        self.scales, self.powers, self.counts, answers, (),
                        signals, collection._room, self.losses, self.sizes)
            finally:
                # Reuse the descriptors, but never keep a caller's buffer exported.
                for record in self.precisions:
                    record["values"] = _EMPTY
        else:
            total = _cpu_backend().add_objectives(
                self.order, self.weights, block.rates, block.width, block.batch, targets, precision,
                self.scales, self.powers, self.counts, answers, _NO_ORDER, 0,
                signals, collection._room, self.losses, self.sizes)
        for index, name in self.reports:
            if index is None:
                collection.losses[name] = collection.sizes[name] = 0.0
                continue
            loss = self.losses[index]
            if loss != loss:
                raise ValueError(f"{type(self.members[index]).__name__} cannot read buffers of these sizes")
            collection.losses[name] = loss
            collection.sizes[name] = self.sizes[index]
        if total != total:
            raise ValueError("objectives cannot read buffers of these sizes")
        return total


class Objectives:
    """Named objectives whose signals add up.

    After add(), `losses` holds each one's loss and `sizes` the root mean
    square of its signals, so each can be judged alone. Set an objective's
    weight to zero, as in objectives["variance"].weight = 0, to turn it off.
    """

    def __init__(self, **objectives: Objective):
        if not objectives or not all(isinstance(objective, Objective) for objective in objectives.values()):
            raise TypeError("Objectives takes named objectives")
        self._objectives = objectives
        self.losses: dict[str, float] = {}
        self.sizes: dict[str, float] = {}
        self._room = array("f")
        self._custom = tuple(member for member in objectives.values() if type(member) not in _BUILTINS)
        self._batch = _Batch(objectives) if len(self._custom) < len(objectives) else None

    @property
    def native_batch(self) -> bool:
        """Whether add evaluates active objectives together in one native call."""
        return self._batch is not None and not any(member.weight for member in self._custom)

    def __getitem__(self, name: str) -> Objective:
        return self._objectives[name]

    def __iter__(self):
        return iter(self._objectives)

    def add(self, rates, signals, **inputs) -> float:
        """Add every objective's signals for `rates` to `signals` and return the sum of their weighted losses."""
        signals = flat(signals, "signals")
        size = len(signals)
        if len(self._room) != size:
            self._room = array("f", [0.0]) * size
        if self._batch is not None and (not self._custom or self.native_batch):
            return self._batch.add(self, rates, signals, inputs)
        backend, total = _cpu_backend(), 0.0
        for name, objective in self._objectives.items():
            if not objective.weight:
                self.losses[name] = self.sizes[name] = 0.0
                continue
            backend.fill_values(self._room, 0.0)
            self.losses[name] = objective.add(rates, self._room, **inputs)
            self.sizes[name] = backend.add_signals(signals, self._room)
            total += objective.weight * self.losses[name]
        return total


METHODS = ("reverse", "traces", "forward", "dynamics")


def teach(network, inputs, objectives, *, eta, dt, tau_m, tau_r, method="reverse", **buffers) -> float:
    """Teach a CPU network one block of objectives by any way it can learn, and return their loss.

    "reverse" and "traces" teach as SignalTrainer does with that credit, and
    "forward" carries each weight's effect forward instead, for one hidden layer
    beneath an instantaneous linear one. These start the block from rest.
    "dynamics" goes on from where the network is and lets its own error neurons
    carry the signals, as run() does, so backward weights and time constants of
    the layers' own work too. Objectives find their other buffers, such as
    targets, among the keywords.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}")
    timing = dict(dt=dt, tau_m=tau_m, tau_r=tau_r)
    trainer = SignalTrainer(network, **timing, credit="traces" if method == "traces" else "reverse")
    if method in ("reverse", "traces"):
        loss = objectives.add(trainer.forward(inputs), trainer.signals, **buffers)
        trainer.learn(eta)
        return loss
    started = [(buffer, buffer[:]) for layer in network.layers for buffer in (layer.soma, layer.rates)]
    rates = trainer.forward(inputs, fresh=method == "forward")
    loss = objectives.add(rates, trainer.signals, **buffers)
    if method == "dynamics":
        for buffer, values in started:
            buffer[:] = values
        network.run(inputs, memoryview(trainer.signals).cast("B").cast("f", rates.shape), eta=eta, **timing)
    else:
        _teach_forward(network, trainer, rates, eta, timing)
    return loss


def _teach_forward(network, trainer, rates, eta, timing):
    """Teach by forward sensitivity, which takes targets: each rate and what its signal asks beyond it."""
    steps, batch, _ = rates.shape
    targets = copied(rates)
    _cpu_backend().add_signals(targets, trainer.signals)
    network.reset_state()
    momentum, _, adam = _descent("sgd", 0.0, False, None, None, 0)
    loss = _cpu_backend().train_forward_prediction_block(
        *network._cpu_bindings(timing["dt"]), trainer._frames, targets, array("I", [1]) * (steps * batch), array("f"),
        batch, steps, *trainer._timing.values(), eta, momentum, adam)
    if loss == -1.0:
        raise ValueError("method='forward' needs one hidden layer beneath a linear layer whose tau_m and tau_r are dt")
