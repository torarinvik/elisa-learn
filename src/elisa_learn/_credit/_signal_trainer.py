"""Exact credit over a block of steps for any signal at a network's output."""

from __future__ import annotations

from array import array
from operator import index
from typing import TYPE_CHECKING, Any

from .._callers import Uncopied, sharing
from .._arguments import _finite_fp32, _step_parameters, _thread_count, _weight_keep
from .._descent import _ADAM_STEP_LIMIT, _descent, _wanted_moments
from .._layers import DenseGLE, _cpu_backend, _latest_change, _sequence_buffer
from .._history import _min_delta, _patience
from ._buffers import Workspace, _PackedGates, flat, frames_view, zeros
from .._live import as_view

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from typing import SupportsIndex

    from typing_extensions import Self

    from .._network import MultilayerGLE
    from .._types import (AdamRule, BlockPractice, BlockTiming, Credit, Dynamics, Floats, Gates, Goal, LayerModel,
                          LayerRecord, LentRecord, NetworkFrames, Optimizer, Pace, PaceRule)
    from ..objectives._objective import Objective

CREDITS = ("reverse", "traces")
_OPEN, _NOTHING, _UNREAD = array("f", [1.0]), array("f"), array("I")
# What an attribute that a block fills holds until one has run. It is declared as what the block leaves in it, as everything
# but the checks for None reads it after one.
_NOT_RUN: Any = None


def _frames_of(values: NetworkFrames, rows: int, columns: int, name: str) -> Floats:
    """Frames of rows as one flat buffer: the caller's own, if it holds FP32 values in that order."""
    if type(values) is array:
        fits = values.typecode == "f" and len(values) % (rows * columns) == 0
        return values if fits else _sequence_buffer(values, rows, columns, name)
    if type(values) is not memoryview:
        try:
            values = as_view(values)  # type: ignore[arg-type]  # a TypeError says that it is no buffer
        except TypeError:
            return _sequence_buffer(values, rows, columns, name)
    if values.format == "f" and values.c_contiguous and values.nbytes:
        if values.ndim == 1 and len(values) % (rows * columns) == 0:
            return values  # type: ignore[return-value]  # FP32, as its format says
        if values.ndim == 3 and values.shape[1:] == (rows, columns):  # type: ignore[index]  # every view has a shape
            return values.cast("B").cast("f")
    return _sequence_buffer(values, rows, columns, name)


def named_pace(eta: float, weight_keep: float, momentum: float, nesterov: bool, adam: AdamRule) -> Pace:
    """What `_pace` gives, by the names that a native step takes."""
    return {"eta": eta, "weight_keep": weight_keep, "momentum": momentum, "nesterov": nesterov, "adam": adam}


class SignalTrainer(Uncopied):
    """Teach a network from any signals at its output, a block of steps at a time.

    forward() runs the network over a block and returns the rates of its last
    layer. A signal is how much better the block would have been for a little
    more of one of those rates, such as target less rate for half the squared
    error. learn() then moves every weight by its exact share of the signals,
    summed over the block's steps and averaged over the batch, as
    train_blocks() does with targets.

    On the CPU, credit="traces" teaches from fading traces instead of
    reversing the block; trace_decay is what they keep from step to step, one
    number or one for each neuron, the first layer's first. On a GPU a block
    always starts from rest, and learn() runs it a second time.

    threads is how many CPU threads large blocks may share, as many as
    DenseGLE.train() takes by default. It never changes the results.
    """

    _own_copy = "its on(network.copy())"

    _gateable = True
    # What the native loop takes as its partners: this trainer's network reads none of its outputs.
    _partners = _UNREAD
    network: MultilayerGLE
    signals: array[float]
    keeps_signals: bool
    _frames: Floats
    _rates: Floats
    _answers: memoryview[float]
    _shown: memoryview[float]
    _block: BlockTiming

    def __init__(self, network: MultilayerGLE, *, dt: float, tau_m: float, tau_r: float, optimizer: Optimizer = "sgd",
                 momentum: float = 0.0, nesterov: bool = False, betas: tuple[float, float] | None = None,
                 epsilon: float | None = None, weight_decay: float = 0.0, credit: Credit = "reverse",
                 trace_decay: float | Iterable[float] = 0.9, threads: SupportsIndex | None = None) -> None:
        _, dt, tau_m, tau_r, _ = _step_parameters(1, dt, tau_m, tau_r, 0.0)
        self.network = network
        self._timing: Dynamics = {"dt": dt, "tau_m": tau_m, "tau_r": tau_r}
        self._descent = optimizer, momentum, nesterov, betas, epsilon
        self._rule = _descent(*self._descent, 0)
        self._weight_decay = weight_decay
        if credit not in CREDITS:
            raise ValueError(f"credit must be one of {', '.join(CREDITS)}")
        if credit == "traces" and network.device != "cpu":
            raise ValueError("credit by traces runs on the CPU")
        self._credit = credit
        self._threads = _thread_count(threads)
        # Whether credit by traces notes what it asks of every layer's rates, which layer_signals() returns.
        self.keeps_signals = False
        self._start_over()
        self.trace_decays = trace_decay

    def _start_over(self) -> None:
        """Set up for the network, with no block run yet."""
        first, last = self.network._layers[0], self.network._layers[-1]
        self._batch, self._inputs, self._outputs = first.batch, first.inputs, last.outputs
        self._gradients: array[float] | None = None
        self._frames = self._rates = self.signals = _NOT_RUN
        # How many steps the latest block has, and how many rows each of them.
        self._shape: tuple[int, int] = (0, self._batch)
        # The latest block's settings, and its last layer's rates, flat and in their shape.
        self._block = self._answers = self._shown = _NOT_RUN
        self._kept = Workspace()
        # The change after which step() last made sure that every layer keeps the moments it needs.
        self._moments_at: int | None = None
        self._moment_layers: Sequence[DenseGLE] | None = None
        self._moment_buffers: tuple[Floats | None, ...] = ()
        self._neurons = sum(layer.outputs for layer in self.network._layers)
        self._remembers = self._has_memory()
        self._gate_signals, self._asked = array("f"), array("f")

    def _has_memory(self) -> bool:
        """Whether a step's rates can depend on the steps before it."""
        timing = self._timing
        return timing["dt"] < timing["tau_m"] or timing["tau_r"] != timing["tau_m"] or any(
            layer.tau_m is not None or layer.tau_r is not None for layer in self.network._layers)

    def on(self, network: MultilayerGLE) -> Self:
        """A trainer set up as this one is, of another network on the same kind of device."""
        if (network.device == "cpu") != (self.network.device == "cpu"):
            raise ValueError("the other network must run on the same kind of device")
        trainer = sharing(self)
        trainer.network = network
        trainer.refit()
        return trainer

    def refit(self) -> None:
        """Set up again after the network's layers have changed. What the latest block left is gone."""
        self._start_over()
        decays = self._trace_decays
        if len(decays) not in (1, self._neurons):
            self.trace_decays = sum(decays) / len(decays)

    @property
    def trace_decays(self) -> array[float]:
        """What traces keep from step to step: one number, or one for each neuron, the first layer's first."""
        return self._trace_decays

    @trace_decays.setter
    def trace_decays(self, decays: float | Iterable[float]) -> None:
        values = array("f", [decays]) if isinstance(decays, (int, float)) else array("f", decays)
        if len(values) not in (1, self._neurons) or not all(0.0 <= value < 1.0 or value == 1.0 for value in values):
            raise ValueError(f"trace_decay must be in [0, 1]: one number, or one for each of {self._neurons} neurons")
        self._trace_decays = values

    @property
    def steps(self) -> int:
        """How many steps the latest block has."""
        return self._shape[0]

    def forward(self, inputs: NetworkFrames, *, fresh: bool = True, elapsed: Iterable[float] | None = None,
                gates: Gates | None = None) -> memoryview[float]:
        """Run a block and return the last layer's rates, a live view of shape (steps, batch, outputs).

        inputs have shape (steps, batch, inputs), or are a flat FP32 array laid
        out that way. An array's values are read in place, so they must stay as
        they are until backward() is done. With fresh=False the block goes on
        from where the network was. elapsed gives how long each step lasts
        where steps differ. `signals` becomes a buffer of zeros to fill.

        gates maps layers to how much of each value they read: a number for
        each of their inputs, or for each one in each row. Gates on layer 0
        so choose among the block's inputs, and gates on a later layer scale
        the activity of the neurons beneath it. gate_signals() then says what
        the signals ask of them. CPU only.
        """
        self._run_block(inputs, fresh, elapsed, gates)
        return self._shown

    def _run_block(self, inputs: NetworkFrames, fresh: bool, elapsed: Iterable[float] | None, gates: Gates | None) -> None:
        """Run a block and clear the signals."""
        self._frames, shape = self._framed(inputs)
        if shape != self._shape:
            self._make_room(shape)
        if self.network.device == "cpu":
            self._forward_on_cpu(fresh, elapsed, gates)
        else:
            if gates:
                raise ValueError("gates run on the CPU")
            self._forward_on_gpu(fresh, elapsed)
        _cpu_backend().fill_values(self.signals, 0.0)

    def _take_up(self, frames: Floats, shape: tuple[int, int], rates: memoryview[float]) -> None:
        """Take up a block whose steps ran one at a time, with every layer's rates where run_block() leaves them."""
        self._frames = frames
        if shape != self._shape:
            self._make_room(shape)
        self._show(rates)
        self._block["elapsed"] = self._block["gates"] = _NOTHING
        _cpu_backend().fill_values(self.signals, 0.0)

    def _show(self, rates: memoryview[float]) -> None:
        """Take `rates` as every layer's over the block."""
        self._rates, self._answers = rates, rates[len(rates) - len(self.signals):]
        self._shown = frames_view(self._answers, (*self._shape, self._outputs))

    def _make_room(self, shape: tuple[int, int]) -> None:
        """Get ready for blocks of so many steps of so many rows."""
        self._shape, (steps, rows) = shape, shape
        self.signals = zeros(steps * rows * self._outputs)
        if self.network.device == "cpu":
            self._show(self._kept.take("rates", self._neurons * steps * rows))
            self._block = {**self._timing, "batch": rows, "steps": steps, "elapsed": _NOTHING, "gates": _NOTHING,
                           "threads": self._threads, "fresh": False}

    def _framed(self, inputs: NetworkFrames) -> tuple[Floats, tuple[int, int]]:
        """The inputs as one flat buffer, and how many steps of how many rows they are."""
        frames = _frames_of(inputs, self._batch, self._inputs, "inputs")
        if not len(frames):
            raise ValueError("inputs must contain at least one frame")
        return frames, (len(frames) // (self._batch * self._inputs), self._batch)

    def _packed_gates(self, gates: Gates) -> Floats:
        """Every layer's gates in turn, one row of them or as many as the block has."""
        if not self._gateable or self._credit != "reverse":
            raise ValueError("only a SignalTrainer or RowTrainer that reverses its blocks takes gates")
        layers, rows = self.network._layers, self._shape[0] * self._shape[1]
        if isinstance(gates, _PackedGates):
            if gates.trainer is not self or gates.rows != rows:
                raise ValueError("packed gates must match the trainer and its row count")
            return gates.values
        given = {range(len(layers))[layer]: flat(values) for layer, values in gates.items()}
        copies = 1 if all(len(values) == layers[position].inputs for position, values in given.items()) else rows
        packed = array("f")
        for position, layer in enumerate(layers):
            values = given.get(position, _OPEN)
            if len(values) in (1, layer.inputs):
                values = array("f", values) * (copies * layer.inputs // len(values))
            if len(values) != copies * layer.inputs:
                raise ValueError(f"gates on layer {position} must number {layer.inputs}, or that many for each row")
            packed.extend(values)
        return packed

    def _forward_on_cpu(self, fresh: bool, elapsed: Iterable[float] | None, gates: Gates | None) -> None:
        network, block, steps = self.network, self._block, self._shape[0]
        lengths = _NOTHING if elapsed is None else array("f", elapsed)
        if elapsed is not None and (
                len(lengths) != steps or not all(0.0 < length < float("inf") for length in lengths)):
            raise ValueError("elapsed must give every step a positive length")
        block["elapsed"], block["gates"] = lengths, self._packed_gates(gates) if gates else _NOTHING
        # Where nothing is remembered, there is nothing to forget first.
        block["fresh"] = fresh = fresh and (self._remembers or elapsed is not None)
        if fresh:
            network._block_learner.continues = False
        if not self._run(*network._cpu_bindings(self._timing["dt"])):
            raise ValueError("inputs must match the network's dimensions")
        network._steps += steps
        network._block_learner.continues = False

    def _run(self, records: list[LayerRecord], models: list[LayerModel]) -> bool:
        return _cpu_backend().run_block(records, models, self._frames, self._rates, self._block)

    def _reverse(self, records: list[LayerRecord], models: list[LayerModel], signals: Floats,
                 input_signals: Floats) -> bool:
        assert self._gradients is not None  # backward() has made room for them
        block = records, models, self._frames, self._rates, signals, self._gradients
        if self._credit == "reverse":
            gates = self._block["gates"]
            if len(gates) != len(self._gate_signals):
                self._gate_signals = zeros(len(gates))
            return _cpu_backend().reverse_block(*block, input_signals, self._gate_signals, self._block)
        if input_signals:
            raise ValueError("credit by traces ends at the network's first layer")
        if self.keeps_signals and len(self._asked) != len(self._rates):
            self._asked = zeros(len(self._rates))
        return _cpu_backend().trace_block(*block, self._trace_decays, self._asked, self._block)

    def _forward_on_gpu(self, fresh: bool, elapsed: Iterable[float] | None) -> None:
        if not fresh or elapsed is not None:
            raise ValueError("on a GPU every block starts from rest and its steps last equally long")
        self.network.reset_state()
        rates = self.network.run_blocks(frames_view(self._frames, (*self._shape, self._inputs)),
                                        block=self.steps, **self._timing)
        kept = array("f")
        kept.frombytes(memoryview(rates).cast("B"))
        self._show(memoryview(kept))

    def rates(self, layer: int = -1) -> memoryview[float]:
        """A layer's rates over the latest block, a live view of shape (steps, batch, width)."""
        if self._rates is None:
            raise RuntimeError("run forward() first")
        layers = self.network._layers
        position = range(len(layers))[layer]
        if self.network.device != "cpu":
            if position != len(layers) - 1:
                raise ValueError("on a GPU only the last layer's rates are kept")
            return self._shown
        return self._layer_view(self._rates, position)

    def layer_signals(self, layer: int) -> memoryview[float]:
        """What the latest backward() asked of a layer's rates, if credit is by traces and keeps_signals was set."""
        if not self._asked:
            raise RuntimeError("set keeps_signals on a trainer with credit by traces, and run a block backward, first")
        return self._layer_view(self._asked, range(len(self.network._layers))[layer])

    def _layer_view(self, values: Floats, position: int) -> memoryview[float]:
        layers, (steps, rows) = self.network._layers, self._shape
        first = sum(below.outputs for below in layers[:position])
        return frames_view(values, (steps, rows, layers[position].outputs), offset=first * steps * rows)

    def backward(self, signals: NetworkFrames | None = None, *, input_signals: bool | Floats = False) -> Floats | None:
        """Add the block's gradient for `signals`, the trainer's own by default, without moving a weight yet.

        With input_signals=True, return what the signals ask of the block's
        inputs, as an array of shape (steps, batch, inputs) laid out flat, so
        that whatever made the inputs can learn too. Give a flat FP32 buffer
        of that size instead to have it filled in and returned.
        """
        if self.network.device != "cpu":
            raise ValueError("backward() runs on the CPU; on a GPU call learn()")
        asked = self._taken(signals)
        if self._gradients is None:
            self._gradients = zeros(sum((layer.inputs + 1) * layer.outputs for layer in self.network._layers))
        below = input_signals
        if isinstance(below, bool):
            below = zeros(len(self._frames) if input_signals else 0)
        elif len(below) != len(self._frames):
            raise ValueError("input_signals must hold a value for each of the block's inputs")
        if not self._reverse(*self.network._cpu_bindings(self._timing["dt"]), asked, below):
            raise ValueError("signals must match the block's rates")
        return None if input_signals is False else below

    @property
    def _gate_signal_scale(self) -> float:
        return 1.0

    def gate_signals(self, layer: int) -> array[float]:
        """What the latest backward()'s signals ask of the gates on a layer, laid out as they were given."""
        layers = self.network._layers
        position, row = range(len(layers))[layer], sum(own.inputs for own in layers)
        if not self._gate_signals:
            raise RuntimeError("run forward() with gates, and then backward(), first")
        rows = len(self._gate_signals) // row
        first = rows * sum(own.inputs for own in layers[:position])
        return self._gate_signals[first:first + rows * layers[position].inputs]

    def _taken(self, signals: NetworkFrames | None) -> Floats:
        """A buffer of signals the reverse may overwrite."""
        if self._rates is None:
            raise RuntimeError("run forward() first")
        if signals is None or signals is self.signals:
            return self.signals
        signals = _frames_of(signals, self._shape[1], self._outputs, "signals")
        own = self._kept.take("signals", len(signals))
        own[:] = signals
        return own

    def step(self, eta: float) -> None:
        """Move every weight along the gradient added since the last step, and clear it."""
        if self._gradients is None:
            raise RuntimeError("run backward() first")
        network, pace = self.network, self._pace(eta)
        if not _cpu_backend().step_block(network._cpu_bindings(self._timing["dt"])[0], self._gradients, self._batch,
                                         *pace):
            raise ValueError("the network's layers must keep the shape they had when the block ran")
        network._adam_steps += pace[-1]["stepping"]

    def _pace(self, eta: float) -> PaceRule:
        """How a step moves the weights, for a network that keeps the moments it needs: eta, what decay leaves of a
        weight, the momentum, Nesterov's flag and Adam's settings."""
        eta, (momentum, nesterov, adam) = _finite_fp32(eta, "eta"), self._rule
        # Clearing an array in place leaves the layer revision unchanged.
        # Retain the required CPU buffers so an empty one restarts from zero.
        change = _latest_change[0]
        if self._moments_at != change or not all(self._moment_buffers):
            names = _wanted_moments(momentum, adam)
            if names:
                network, previous = self.network, self._moments_at
                layers = network._layers
                # Changes to other networks do not invalidate these buffers.
                if not (layers is self._moment_layers and previous is not None and all(self._moment_buffers)
                        and all(layer._revision <= previous for layer in layers)):
                    network._start_moments(names)
                    if network.device == "cpu":
                        layers = network._layers
                        self._moment_buffers = tuple(getattr(layer, name) for layer in layers for name in names)
                        self._moment_layers = layers if all(type(layer) is DenseGLE for layer in layers) else None
                    change = _latest_change[0]
            self._moments_at = change
        if adam["stepping"]:
            adam["first_step"] = min(self.network._adam_steps, _ADAM_STEP_LIMIT)
        return eta, _weight_keep(eta, self._weight_decay) if self._weight_decay else 1.0, momentum, nesterov, adam

    def fit(self, inputs: NetworkFrames, targets: NetworkFrames, objective: Objective, *,
            eta: float, block: SupportsIndex, epochs: SupportsIndex = 1, fresh: bool = True,
            patience: SupportsIndex | None = None, min_delta: float = 0.0) -> array[float]:
        """Learn from many blocks of steps in one native call, and return each epoch's mean loss.

        It is what forward(), objective.add() and learn() do for every block
        of `block` steps in turn. inputs and targets have a frame for each
        step, and the last block of an epoch takes the steps that are left.
        With fresh=False every block goes on from where the one before it
        ended. objective is one of elisa_learn.objectives that compares
        outputs with what they should have been. Stop after `patience`
        epochs without improving the best loss by more than `min_delta`.
        Ctrl-C ends it between two blocks, and what was learned by then
        stays. On a GPU every block starts from rest.
        """
        goal, epochs, block = objective._goal(), index(epochs), index(block)
        patience, min_delta = _patience(patience) or 0, _min_delta(min_delta)
        if min(epochs, block) < 1:
            raise ValueError("epochs and block must be at least 1")
        frames, wanted = _frames_of(inputs, self._batch, self._inputs, "inputs"), flat(targets, "targets")
        on_cpu = self.network.device == "cpu"
        if not on_cpu and not fresh:
            raise ValueError("on a GPU every block starts from rest")
        # The moments that the optimizer needs are there once the pace is known.
        pace = self._pace(eta)
        if on_cpu:
            taught = self._practise(frames, wanted, epochs, named_pace(*pace), block=block, goal=goal,
                                    fresh=fresh, patience=patience, margin=min_delta)
        else:
            from .._gpu_training._live_signals import Practice, practise
            eta, _, momentum, nesterov, adam = pace
            taught = practise(self.network, Practice(block, goal, self._timing, eta, self._weight_decay, momentum, nesterov,
                                                     adam, patience, min_delta), frames, wanted, epochs)
        if taught is None:
            raise ValueError("inputs and targets must be whole steps that match the network and the objective, and every "
                             "loss a number")
        return taught

    def _practise(self, frames: Floats, wanted: Floats, epochs: int, pace: Pace, *, block: int, goal: Goal, fresh: bool,
                  patience: int, margin: float) -> array[float] | None:
        """Take the blocks of fit() on the CPU, and return the losses, or None where something does not fit."""
        network = self.network
        layers, models = network._cpu_bindings(self._timing["dt"])
        taken, losses = array("Q", (network._steps, network._adam_steps)), array("d", bytes(8 * epochs))
        practice: BlockPractice = {"goal": goal, "pace": pace,
                    "timing": {**self._timing, "batch": self._batch, "steps": block, "elapsed": _NOTHING,
                               "gates": _NOTHING, "threads": self._threads, "fresh": fresh and self._remembers},
                    "decays": self._trace_decays if self._credit == "traces" else _NOTHING,
                    "partners": self._partners}
        lessons: LentRecord = {"inputs": frames, "targets": wanted}
        try:
            completed = _cpu_backend().practise_blocks({"layers": layers, "models": models, "taken": taken}, practice,
                                                       lessons, losses, patience, margin)
        finally:
            network._steps, network._adam_steps = taken
            network._block_learner.continues = False
        return None if completed is None else losses[:completed]

    def learn(self, eta: float, signals: NetworkFrames | None = None) -> None:
        """Move every weight by its share of the block's signals, the trainer's own by default."""
        if self.network.device == "cpu":
            self.backward(signals)
            self.step(eta)
            return
        asked, targets = self._taken(signals), array("f", self._rates)
        add = getattr(_cpu_backend(), "add_signals")
        add(targets, asked)
        self.network.reset_state()
        optimizer, momentum, nesterov, betas, epsilon = self._descent
        self.network.train_blocks(frames_view(self._frames, (*self._shape, self._inputs)),
                                  frames_view(targets, (*self._shape, self._outputs)), block=self.steps,
                                  boundary="zero", eta=eta, optimizer=optimizer, momentum=momentum, nesterov=nesterov,
                                  betas=betas, epsilon=epsilon, weight_decay=self._weight_decay, **self._timing)
