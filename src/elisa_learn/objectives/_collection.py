"""Several objectives at once, and the ways to teach a network from them."""

from __future__ import annotations

from array import array
from ctypes import addressof
from math import nan
from typing import TYPE_CHECKING, Final, Literal, NoReturn

from .._credit import SignalTrainer
from .._credit._buffers import copied, flat
from .._descent import _descent
from .._layers import _cpu_backend
from ._objective import Block, Objective
from ._records import ASKED, INPUTS, OwnObjectives, Record

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping

    from typing_extensions import Buffer

    from .._network import MultilayerGLE
    from .._types import Dynamics, Floats, NetworkFrames, Numbers

# What stands for an input that nobody reads.
_NONE: Final = array("f")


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
        self._table = _Table(tuple(objectives.values()))

    @property
    def losses(self) -> dict[str, float]:
        """What add() found of each objective by itself, before its weight."""
        return self._table.told(self._objectives, self._table.losses)

    @property
    def sizes(self) -> dict[str, float]:
        """How large each objective's signals were in the latest add(): the root of their mean square."""
        return self._table.told(self._objectives, self._table.sizes)

    def __getitem__(self, name: str) -> Objective:
        return self._objectives[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._objectives)

    def __reduce__(self) -> tuple[Callable[..., Objectives], tuple[dict[str, Objective]]]:
        """Copy the objectives, and leave the report of the latest add() behind."""
        return _of, (self._objectives,)

    def add(self, rates: Buffer, signals: Numbers, **inputs: Numbers) -> float:
        """Add every objective's signals for `rates` to `signals` and return the sum of their weighted losses."""
        return self._table.add(rates, flat(signals, "signals"), inputs)


def _of(objectives: dict[str, Objective]) -> Objectives:
    return Objectives(**objectives)


class _Table:
    """The records of several objectives, side by side as the library reads them, and room for what it answers."""

    def __init__(self, members: tuple[Objective, ...]) -> None:
        self._members, self._records = members, (Record * len(members))()
        ready = [(member, record) for member, record in zip(members, self._records) if member._record.kind]
        # The objectives whose records are not all that the library needs of them, and those that a call changes.
        self._lenders = tuple(pair for pair in ready if type(pair[0])._lend is not Objective._lend)
        self._drawers = tuple(pair for pair in ready if type(pair[0])._took is not Objective._took)
        # Every input, and whether any of the objectives reads it.
        self._reads = tuple((name, any(name in member._reads for member, _ in ready)) for name in INPUTS)
        self.losses, self.sizes = array("d", bytes(8 * len(members))), array("d", bytes(8 * len(members)))
        self._failed, self._scratch = array("Q", bytes(8)), array("f")
        self._own = OwnObjectives(None, ASKED(self._ask))
        self._head = memoryview(self._records).cast("B"), addressof(self._own)
        self._call: tuple[Buffer, Mapping[str, Numbers]] | None = None
        self._error: BaseException | None = None

    def told(self, names: Iterable[str], numbers: array[float]) -> dict[str, float]:
        """The library's latest numbers by the names of the objectives, or none before the first."""
        return {} if self._call is None else dict(zip(names, numbers))

    def add(self, rates: Buffer, signals: Floats, inputs: Mapping[str, Numbers]) -> float:
        """Let the library add up the signals of all objectives that have a weight."""
        block = Block(rates, inputs)
        held: list[object] = []
        if len(self._scratch) != len(signals):
            self._scratch = array("f", bytes(4 * len(signals)))
        for place, member in enumerate(self._members):
            self._records[place] = member._record
        for member, record in self._lenders:
            member._lend(record, held)
        self._call = rates, inputs
        total = _cpu_backend().add_objectives(
            *self._head, block.rates, block.width, block.batch,
            *[flat(inputs[name], name) if read and name in inputs else _NONE for name, read in self._reads],
            signals, self._scratch, self.losses, self.sizes, self._failed)
        self._call = b"", {}
        for member, record in self._drawers:
            member._took(record)
        if total != total:
            self._refuse(block)
        return total

    def _ask(self, _: int | None, place: int, *__: object) -> float:
        """Let one of the caller's own objectives fill the scratch. What it raises ends the call."""
        try:
            rates, inputs = self._call  # type: ignore[misc]  # the library asks during a call only
            return self._members[place].add(rates, self._scratch, **inputs)
        except BaseException as error:  # noqa: BLE001 - raised again once the library has returned
            self._error = error
            return nan

    def _refuse(self, block: Block) -> NoReturn:
        """Say why the library gave up, and about which objective."""
        error, self._error = self._error, None
        if error is not None:
            raise error
        if self._failed[0] < len(self._members):
            raise self._members[self._failed[0]]._refused(block)
        raise ValueError("objectives cannot read buffers of these sizes, or a rate that is not a number")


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
