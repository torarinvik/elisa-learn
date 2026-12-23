"""Several objectives at once, and the ways to teach a network from them."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, Final, Literal, TypedDict, Union

from .._credit import SignalTrainer
from .._credit._buffers import copied, flat
from .._descent import _descent
from .._layers import _cpu_backend
from ._objective import Block, Objective
from ._outcomes import ChoiceLikelihood, MixtureLikelihood, NormalLikelihood, QuantileError, SquaredError, YesNoLikelihood
from ._representations import (_NO_ORDER, CosineContrast, Decorrelation, DistanceContrast, Invariance, Recognition,
                               Sparsity, TripletContrast, VarianceFloor)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

    from typing_extensions import Buffer

    from .._network import MultilayerGLE
    from .._types import Dynamics, Floats, Lent, NetworkFrames, Numbers

    Paired = Union[Invariance, TripletContrast, Recognition, DistanceContrast, CosineContrast]

_BUILTINS: dict[type[Objective], int] = {SquaredError: 0, Sparsity: 1, VarianceFloor: 2, Decorrelation: 3, Invariance: 4,
             NormalLikelihood: 5, MixtureLikelihood: 6, ChoiceLikelihood: 7, YesNoLikelihood: 8, QuantileError: 9,
             TripletContrast: 10, Recognition: 11, DistanceContrast: 12, CosineContrast: 13}
# What the native code has to know of an objective besides its weight, as attributes: a scale, a power and a count.
_SETTINGS: dict[type[Objective], tuple[str | None, str | None, str | None]] = {VarianceFloor: ("floor", None, None), NormalLikelihood: ("floor", "even", None),
             MixtureLikelihood: ("floor", None, "parts"), QuantileError: ("knee", None, "quantiles"),
             ChoiceLikelihood: (None, None, "any_right"), Recognition: ("temperature", None, None),
             **dict.fromkeys((TripletContrast, DistanceContrast, CosineContrast), ("margin", None, None))}
_PAIRED = Invariance, TripletContrast, Recognition, DistanceContrast, CosineContrast
_EMPTY = array("f")


class _Precision(TypedDict):
    """What weighs the errors of one squared error."""
    values: Lent


class _Sampler(TypedDict):
    """A generator that draws the groups of a decorrelation, and how many neurons each group has."""
    state: Lent
    group: int


class _Batch:
    """Bindings for a single native call, in the order the user supplied."""

    def __init__(self, objectives: Mapping[str, Objective]) -> None:
        names = (name for name, member in objectives.items() if type(member) in _BUILTINS)
        slots = {name: i for i, name in enumerate(names)}
        self.members = tuple(objectives[name] for name in slots)
        self.order = bytes(_BUILTINS[type(member)] for member in self.members)
        self.bindings = tuple(enumerate(self.members))
        self.reports = tuple((slots.get(name), name) for name in objectives)
        self.errors = tuple(member for member in self.members if type(member) is SquaredError)
        self.groups = tuple(member for member in self.members if type(member) is Decorrelation)
        self.paired: tuple[Paired, ...] = tuple(
            member for member in self.members if type(member) in _PAIRED)  # type: ignore[misc]  # as the line says
        self.marked = tuple(member for member in self.members if type(member) in (DistanceContrast, CosineContrast))
        self.choices = tuple(member for member in self.members if type(member) is ChoiceLikelihood)
        self.targets = tuple(member for member in self.members if type(member) in
                             (NormalLikelihood, MixtureLikelihood, YesNoLikelihood, QuantileError))
        self.configured = len(self.errors) > 1 or len(self.groups) > 1 or bool(self.marked)
        self.scales = array("f", [0.0]) * len(self.members)
        self.powers = self.scales[:]
        self.counts = array("Q", [0]) * len(self.members)
        # The user may change a setting between two blocks, so each is read again for each.
        self.settings = tuple(
            (member, name, table, index) for index, member in self.bindings
            for name, table in zip(_SETTINGS.get(type(member), ()), (self.scales, self.powers, self.counts)) if name)
        if self.configured or self.groups:
            self.precisions: list[_Precision] = [{"values": _EMPTY} for _ in self.errors]
            self.precision_bindings = tuple(zip(self.errors, self.precisions))
            for slot, index in enumerate(index for index, member in self.bindings if type(member) is SquaredError):
                self.counts[index] = slot
            self._share_generators()
        self.weights = array("d", [0.0]) * len(self.members)
        self.losses = self.weights[:]
        self.sizes = self.weights[:]

    def _share_generators(self) -> None:
        """Two names may refer to one generator. Borrow its state once and let each active one draw in declaration order."""
        slots: dict[int, int] = {}
        self.samplers: list[_Sampler] = []
        bindings: list[tuple[Decorrelation, _Sampler]] = []
        self.permutation = array("I")
        for index, member in self.bindings:
            if type(member) is not Decorrelation:
                continue
            key = id(member)
            if key not in slots:
                slots[key] = len(self.samplers)
                record: _Sampler = {"state": member._state, "group": member.group}
                self.samplers.append(record)
                bindings.append((member, record))
            self.counts[index] = slots[key]
        self.group_bindings = tuple(bindings)

    def add(self, collection: Objectives, rates: Buffer, signals: Floats, inputs: Mapping[str, Numbers]) -> float:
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
        marks = _wanted(block, self.marked, "alike")
        if targets is _EMPTY:
            targets = _wanted(block, self.targets, "targets")
        answers = _wanted(block, self.choices, "answers")
        for member, name, table, index in self.settings:
            if member.weight:
                table[index] = getattr(member, name)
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
                raise ValueError(f"{type(self.members[index]).__name__} cannot read buffers of these sizes, or a rate that "
                                 "is not a number")
            collection.losses[name] = loss
            collection.sizes[name] = self.sizes[index]
        if total != total:
            raise ValueError("objectives cannot read buffers of these sizes, or a rate that is not a number")
        return total


def _wanted(block: Block, members: Iterable[Objective], name: str) -> Floats:
    """The block's buffer of this name, if any of these objectives has a weight and so needs it."""
    return block.input(name) if any(member.weight for member in members) else _EMPTY


class Objectives:
    """Named objectives whose signals add up.

    After add(), `losses` holds each one's loss and `sizes` the root mean
    square of its signals, so each can be judged alone. Set an objective's
    weight to zero, as in objectives["variance"].weight = 0, to turn it off.
    """

    def __init__(self, **objectives: Objective) -> None:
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

    def __iter__(self) -> Iterator[str]:
        return iter(self._objectives)

    def add(self, rates: Buffer, signals: Numbers, **inputs: Numbers) -> float:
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


METHODS: Final = ("reverse", "traces", "forward", "dynamics")


def teach(network: MultilayerGLE, inputs: NetworkFrames, objectives: Objectives | Objective, *, eta: float, dt: float,
          tau_m: float, tau_r: float, method: Literal["reverse", "traces", "forward", "dynamics"] = "reverse",
          **buffers: Numbers) -> float:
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
    timing: Dynamics = {"dt": dt, "tau_m": tau_m, "tau_r": tau_r}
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
            buffer[:] = values  # type: ignore[assignment]  # its own values from before
        signals = memoryview(trainer.signals).cast("B").cast("f", rates.shape or ())
        network.run(inputs, signals, eta=eta, **timing)
    else:
        _teach_forward(network, trainer, rates, eta, timing)
    return loss


def _teach_forward(network: MultilayerGLE, trainer: SignalTrainer, rates: memoryview[float], eta: float,
                   timing: Dynamics) -> None:
    """Teach by forward sensitivity, which takes targets: each rate and what its signal asks beyond it."""
    steps, batch, _ = rates.shape  # type: ignore[misc]  # every view has a shape
    targets = copied(rates)
    _cpu_backend().add_signals(targets, trainer.signals)
    network.reset_state()
    own, (momentum, _, adam) = trainer._timing, _descent("sgd", 0.0, False, None, None, 0)
    loss = _cpu_backend().train_forward_prediction_block(
        *network._cpu_bindings(timing["dt"]), trainer._frames, targets, array("I", [1]) * (steps * batch), array("f"),
        batch, steps, own["dt"], own["tau_m"], own["tau_r"], eta, momentum, adam)
    if loss == -1.0:
        raise ValueError("method='forward' needs one hidden layer beneath a linear layer whose tau_m and tau_r are dt")
