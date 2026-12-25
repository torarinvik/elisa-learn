"""Chains of dense latent-equilibrium layers."""

from __future__ import annotations

from array import array
from operator import index
from typing import TYPE_CHECKING, Any, NoReturn, SupportsIndex, overload

from ._callers import Uncopied
from ._arguments import (_ZERO, _alignment, _buffer, _check_time_constants, _eta_scale, _finite_fp32,
                         _step_parameters, _thread_count, _weight_keep)
from ._descent import (_check_moments, _descent, _restore_moments, _wanted_moments)
from ._devices import _check_device
from ._gpu_training._block_methods import BlockMethods
from ._gpu_training._blocks import BlockLearner
from ._network_rule import network_rule
from ._owned import ADAM_STEPS, MOMENTS, STEPS, OwnedNetwork, at_home, belong_together
from ._layers import (DenseGLE, _STATE_FIELDS, _host_parts, _latest_change,
                      _layer_checkpoint, _model_options, _sequence_buffer, _templates)
from ._workflow import NetworkWorkflow

if TYPE_CHECKING:
    from .networks._dense_network import Rule
    from collections.abc import Callable, Iterable

    from typing_extensions import Self, Unpack

    from ._gpu_training._gpu import GPUTraining
    from ._types import (AdamCount, AlignmentChoice, AlignmentRule, Checkpoint, DescentChoice, DescentRule, Device,
                         DeviceMetrics, Floats, Integration, NetworkFrames, Optimizer,
                         RunResult, RunSettings, StateBuffers, TrainingSettings)


class _CpuBinding:
    """What pickles written before the library owned networks name. They can be read, and nothing of it is kept."""


class MultilayerGLE(Uncopied, NetworkWorkflow, BlockMethods):
    """A chain of dense layers with staggered, one-step feedback at each connection."""

    _own_copy = "its copy()"

    # The library's network that holds the layers, which all networks of the same layers have together. One on a GPU has none.
    _owned: OwnedNetwork | None = None

    def __init__(self, layers: Iterable[DenseGLE], *, device: Device = "cpu") -> None:
        self._layers = tuple(layers)
        if not self._layers:
            raise ValueError("layers must contain at least one DenseGLE")
        _check_device(device)
        self._device = device
        self._gpu = None
        # How many steps the network has taken, which picks the noise Phaseless Alignment Learning draws.
        self._steps = 0
        # How many of them stepped by Adam, which sets Adam's bias corrections.
        self._adam_steps = 0
        self._block_learner = BlockLearner(self)
        self._validated_state()
        if any(layer.activation == "softmax" for layer in self._layers[:-1]):
            raise ValueError("softmax is an activation for the last layer")
        if device == "cpu":
            self._take_in(own=True)
        else:
            from ._gpu_training._gpu import GPUTraining
            self._gpu = GPUTraining(device, [self._layers])
            # Only these private templates remain on the host: shapes and what never changes.
            self._layers = _templates(self._layers)

    @property
    def _home(self) -> OwnedNetwork | GPUTraining | None:
        """What keeps the library's count of the network's steps, or None where only Python has it."""
        return self._owned if self._gpu is None else self._gpu

    @property
    def _steps(self) -> int:
        home = self._home
        return self.__dict__["_steps"] if home is None else home.counts[STEPS]

    @_steps.setter
    def _steps(self, value: int) -> None:
        home = self._home
        if home is None:
            self.__dict__["_steps"] = value
        else:
            home.counts[STEPS] = value

    @property
    def _adam_clock(self) -> memoryview[Any] | None:
        """Where a mixture that the network belongs to counts its Adam steps."""
        return None if self._owned is None else self._owned.clock

    @_adam_clock.setter
    def _adam_clock(self, clock: memoryview[Any] | None) -> None:
        assert self._owned is not None  # a network on the CPU has one
        self._owned.clock = clock

    @property
    def _adam_steps(self) -> int:
        clock, home = self._adam_clock, self._home
        if clock is not None:
            return int(clock[0])
        return self.__dict__["_adam_steps"] if home is None else home.counts[ADAM_STEPS]

    @_adam_steps.setter
    def _adam_steps(self, value: int) -> None:
        if self._adam_clock is not None:
            self._adam_clock[0] = value
        elif self._home is not None:
            self._home.counts[ADAM_STEPS] = value
        else:
            self.__dict__["_adam_steps"] = value

    def _take_in(self, *, own: bool = False, moments: int = 0) -> None:
        """Move the layers into a network of the library, with at least so many moments.

        Layers that make up such a network already stay in it, and it goes on for everybody who has them. own=True
        refuses layers that belong to another network: each belongs to one. A mixture that has them takes them in again
        at its next call.
        """
        clock, steps = self._adam_clock, (self._steps, self._adam_steps)
        home = belong_together(self._layers) if own or self._owned is None else self._owned
        if home is None or not home.consists_of(self._layers):
            self._owned = OwnedNetwork(self._layers, steps, moments)
        else:
            self._layers, self._owned = home._layers, home
            if clock is not None:
                home.counts[ADAM_STEPS] = steps[1]
            if home.holds(home._layers):
                home.remember(moments)
            else:
                home.renew(moments)
        self._stay_at_home(clock)

    def _stay_at_home(self, clock: memoryview[Any] | None) -> None:
        """Count Adam's steps here again, and let the mixture whose `clock` did so see that the network has changed."""
        if clock is not None:
            self._adam_clock = None
            _latest_change[1] = _latest_change[0]

    def _duplicate(self) -> Self | None:
        """A copy that the library makes of its own memory, or None where the layers lie elsewhere."""
        owned = self._owned
        if owned is None or type(self) is not MultilayerGLE or not owned.holds(self._layers):
            return None
        self._validated_state()
        network = type(self).__new__(type(self))
        network._layers = tuple(layer._sharing() for layer in self._layers)
        network._device, network._gpu = self._device, None
        network._owned = owned.duplicate(network._layers)
        network._steps, network._adam_steps = self._steps, self._adam_steps
        network._block_learner = BlockLearner(network)
        return network

    def __getstate__(self) -> dict[str, Any]:
        """What a deep or pickled copy keeps, which belongs to no mixture and gets memory of its own."""
        state = {**self.__dict__, "_steps": self._steps, "_adam_steps": self._adam_steps}
        for name in ("_adam_clock", "_owned"):
            state.pop(name, None)
        return state

    def __setstate__(self, state: dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]) -> None:
        # Those written before the library owned networks may also carry a cache of what native calls took.
        kept = state[0] if isinstance(state, tuple) else state
        self.__dict__.update((name, value) for name, value in kept.items() if name not in ("_bound", "_initial_layout"))
        if self._gpu is None:
            self._take_in(own=True)

    @property
    def device(self) -> Device:
        return self._device

    @property
    def device_metrics(self) -> DeviceMetrics | None:
        """GPU execution time and phase times for the last call, and the device memory the network's buffers hold
        now, block learning's and Gauss-Newton's included. The phases of a chunk or a fit that was `timed` are the forward
        pass, what the layers hear from above, and learning. Of a fit they are the times of all passes together, and
        `seconds` that of the last chunk. Without `timed` they are None, and on CUDA and ROCm also for layers whose
        phases these cannot take apart, such as softmax."""
        return None if self._gpu is None else self._gpu.metrics()

    @property
    def layers(self) -> tuple[DenseGLE, ...]:
        """Live CPU layers or detached snapshots of the GPU layers."""
        if self._gpu is None:
            return self._layers
        return self.from_state_dict(self.state_dict()).layers

    def memory(self, *, moments: SupportsIndex = 0) -> tuple[memoryview[int], memoryview[float]]:
        """The network's own counts and cells, live, for native code of yours that takes a `DenseNetwork`.

        Such code may run and teach the network, as `src/credit/signal_trainer.elisa`
        does, and the network goes on from there. Ask for the moments that
        its descent keeps: 1 with momentum and 2 with Adam. Ask again for
        each call, as a layer that gets another part moves the memory.
        """
        moments = index(moments)
        if not 0 <= moments <= 2:
            raise ValueError("moments must be 0, 1 or 2")
        if self._gpu is not None:
            raise ValueError("a network on a GPU has no memory that the CPU can use")
        owned = at_home(self, moments)
        owned.scaled()
        self._block_learner.continues = False
        return owned.counts, owned._cells

    def reset_state(self) -> None:
        """Start a new trajectory with the current weights and biases."""
        if self._gpu is not None:
            self._gpu.reset()
        else:
            for layer in self._layers:
                layer.reset_state()
        self._block_learner.continues = False

    def _check(self, dt: float) -> None:
        """Refuse buffers, moments and time constants that a step of `dt` cannot take."""
        self._validated_state()
        for layer in self._layers:
            _check_time_constants(layer, dt)

    def _validated_state(self) -> list[StateBuffers]:
        states: list[StateBuffers] = []
        seen: set[int] = set()
        batch = self._layers[0].batch
        width = self._layers[0].inputs
        for position, layer in enumerate(self._layers):
            if layer.batch != batch or layer.inputs != width or min(batch, width, layer.outputs) < 1:
                raise ValueError(f"layers[{position}] dimensions must match the preceding connection")
            state = layer._state_buffers(seen, position)
            _check_moments(layer, position)
            states.append(state)
            width = layer.outputs
        return states

    @overload
    def run(self, inputs: NetworkFrames, signals: NetworkFrames, *, record_layer: None = None,
            **settings: Unpack[RunSettings]) -> None: ...
    @overload
    def run(self, inputs: NetworkFrames, signals: NetworkFrames, *, record_layer: SupportsIndex,
            **settings: Unpack[RunSettings]) -> memoryview[float]: ...
    def run(self, inputs: NetworkFrames, signals: NetworkFrames, *, dt: float, tau_m: float, tau_r: float, eta: float,
            eta_backward: float = 0.0, weight_decay: float = 0.0, momentum: float = 0.0, nesterov: bool = False,
            optimizer: Optimizer = "sgd", betas: tuple[float, float] | None = None, epsilon: float | None = None,
            pal_noise: float = 0.0, pal_rate: float = 0.0, pal_decay: float | None = None, pal_seed: SupportsIndex = 0,
            eta_tau: float = 0.0, record_layer: SupportsIndex | None = None,
            threads: SupportsIndex | None = None, timed: bool = False) -> RunResult:
        """Train on paired sequences of batch matrices, taking one step per pair.

        With record_layer set, return a read-only FP32 snapshot with shape
        (steps, batch, selected width). An empty chunk returns an empty view
        without initializing optimizer buffers.
        Negative indices select layers from the end of the chain. On the CPU,
        threads caps how many threads wide layers spread over; the result
        does not depend on it. eta_backward is the learning rate of the
        layers' backward weights. weight_decay shrinks every forward weight
        by eta times its value at each step, before the gradient is added;
        biases and backward weights do not decay.

        A momentum between zero and one gives every forward weight and bias
        a velocity: each step multiplies it by momentum and adds the
        gradient, and the parameter moves along the velocity instead of the
        gradient. The velocities start at zero, stay with the network from
        call to call, and are kept in checkpoints. Where the network has
        trained by Adam since, they start at zero again, as Adam's averages
        do after momentum. Backward and aligned
        weights learn without momentum. nesterov=True looks one step ahead:
        the parameter moves along the new velocity times momentum plus the
        gradient.

        optimizer="adam" moves every forward weight and bias by Adam instead:
        its velocity becomes the average of its batch-mean gradients, decaying
        by betas[0], its second moment the average of their squares, decaying
        by betas[1], and it moves by eta times the first average over the
        root of the second, both corrected for starting at zero, with epsilon
        added to the root. betas default to (0.9, 0.999) and epsilon to 1e-8.
        Weight decay stays decoupled from the gradient, as in AdamW. The
        network counts its Adam steps for the corrections, and checkpoints
        keep the count and both moments.

        A positive pal_noise turns on Phaseless Alignment Learning: neurons
        below a layer with backward weights receive uniform noise of that
        standard deviation at every step, the layer's aligned weights learn
        from it at pal_rate and decay by pal_decay, and eta_backward then
        trains the backward weights against the aligned weights instead of
        the forward weights. pal_decay defaults to pal_noise squared. The
        noise depends on pal_seed and the network's step count, so a run
        repeats.

        A positive eta_tau moves the time constants of every layer built with
        learns_time_constants=True, as docs/layers.md describes: each step,
        Adam moves the logarithm of each neuron's tau_m and tau_r by about
        eta_tau along an online estimate of how the loss falls, and no time
        constant falls below dt.

        With timed=True, a GPU takes each phase of a step apart, which is
        slower and comes to the same up to rounding, and `device_metrics`
        says how long each took. The CPU refuses it.
        """
        return self._run(inputs, signals, "signals", dt, tau_m, tau_r, eta, record_layer,
                         threads=threads, eta_backward=eta_backward, weight_decay=weight_decay,
                         descent=(optimizer, momentum, nesterov, betas, epsilon),
                         alignment=(pal_noise, pal_rate, pal_decay, pal_seed), eta_tau=eta_tau, timed=timed)

    @overload
    def train(self, inputs: NetworkFrames, targets: NetworkFrames, *, record_layer: None = None,
              **settings: Unpack[TrainingSettings]) -> float: ...
    @overload
    def train(self, inputs: NetworkFrames, targets: NetworkFrames, *, record_layer: SupportsIndex,
              **settings: Unpack[TrainingSettings]) -> tuple[float, memoryview[float]]: ...
    def train(self, inputs: NetworkFrames, targets: NetworkFrames, *, dt: float, tau_m: float, tau_r: float, eta: float,
              eta_backward: float = 0.0, weight_decay: float = 0.0, momentum: float = 0.0, nesterov: bool = False,
              optimizer: Optimizer = "sgd", betas: tuple[float, float] | None = None, epsilon: float | None = None,
              pal_noise: float = 0.0, pal_rate: float = 0.0, pal_decay: float | None = None,
              pal_seed: SupportsIndex = 0, eta_tau: float = 0.0, record_layer: SupportsIndex | None = None,
              vectorized: bool = False, threads: SupportsIndex | None = None, timed: bool = False) -> RunResult:
        """Train on targets and return pre-update mean squared error.

        With record_layer set, return (mean_loss, trajectory). An empty
        chunk raises ValueError. Set eta=0 to evaluate with frozen weights.
        With vectorized=True, wide projections may reassociate FP32
        arithmetic. Use it when all projection arithmetic stays finite.
        On the CPU, threads caps how many threads wide layers spread over;
        the result does not depend on it. eta_backward is the learning rate
        of the layers' backward weights, weight_decay shrinks the forward
        weights, momentum and nesterov carry their steps on and
        optimizer="adam" moves them by Adam as run() describes, the pal_ settings turn on
        Phaseless Alignment Learning and eta_tau moves learned time constants as run() describes,
        as it does timed=True.
        The loss is the mean squared distance between rates and targets for every activation.
        """
        return self._run(inputs, targets, "targets", dt, tau_m, tau_r, eta, record_layer,
                         vectorized=vectorized, threads=threads, eta_backward=eta_backward,
                         weight_decay=weight_decay, descent=(optimizer, momentum, nesterov, betas, epsilon),
                         alignment=(pal_noise, pal_rate, pal_decay, pal_seed), eta_tau=eta_tau, timed=timed)

    def _settled(self, dt: float, tau_m: float, tau_r: float, eta: float, eta_backward: float, weight_decay: float,
                 descent: DescentChoice, alignment: AlignmentChoice,
                 eta_tau: float) -> tuple[Integration, AlignmentRule, DescentRule, float]:
        """What a call's settings come to, once they are known to be sound: the numbers that every step takes, the
        settings of alignment and of descent, and the rate of the time constants."""
        _, dt, tau_m, tau_r, eta = _step_parameters(1, dt, tau_m, tau_r, eta)
        eta_tau = _eta_scale(eta_tau, "eta_tau")
        eta_backward = _finite_fp32(eta_backward, "eta_backward")
        integration = dt, tau_m, tau_r, eta, eta_backward, _weight_keep(eta, weight_decay)
        rule = _descent(*descent, self._adam_steps)
        noise = _alignment(*alignment, self._steps)
        if self._gpu is not None:
            for layer in self._layers:
                _check_time_constants(layer, dt)
        return integration, noise, rule, eta_tau

    def _run(self, inputs: NetworkFrames, values: NetworkFrames, values_name: str, dt: float, tau_m: float,
             tau_r: float, eta: float, record_layer: SupportsIndex | None, *, vectorized: bool = False,
             threads: SupportsIndex | None = None, eta_backward: float = 0.0, weight_decay: float = 0.0,
             descent: DescentChoice = ("sgd", 0.0, False, None, None), alignment: AlignmentChoice = (0.0, 0.0, None, 0),
             eta_tau: float = 0.0, timed: bool = False) -> RunResult:
        supervised = values_name == "targets"
        if timed and self._gpu is None:
            raise ValueError("timed needs a network on a GPU, whose phases it times")
        rule = settled = None
        if self._gpu is None:
            optimizer, momentum, nesterov, betas, epsilon = descent
            rule = network_rule(betas, dt, tau_m, tau_r, eta, eta_backward, weight_decay, optimizer, momentum, nesterov, epsilon,
                                *alignment, eta_tau, _thread_count(threads))
        else:
            settled = self._settled(dt, tau_m, tau_r, eta, eta_backward, weight_decay, descent, alignment, eta_tau)
        layer_count = len(self._layers)
        recorded_index = layer_count
        if record_layer is not None:
            recorded_index = index(record_layer)
            if recorded_index < 0:
                recorded_index += layer_count
            if not 0 <= recorded_index < layer_count:
                raise IndexError("record_layer is out of range")
        first, last = self._layers[0], self._layers[-1]
        batch = first.batch
        # A device keeps the networks apart from anything a caller lends, and reads it before the call returns.
        lent = self._gpu is not None
        frames = _sequence_buffer(inputs, batch, first.inputs, "inputs", borrow=lent)
        incoming = _sequence_buffer(values, batch, last.outputs, values_name, borrow=lent)
        steps = len(frames) // (batch * first.inputs)
        if len(incoming) != steps * batch * last.outputs:
            raise ValueError(f"inputs and {values_name} must contain the same number of frames")
        if steps == 0:
            if self._gpu is None:
                self._validated_state()
            if supervised:
                raise ValueError("targets must contain at least one frame")
            nothing = memoryview(array("f")).toreadonly()
            return None if record_layer is None else nothing  # type: ignore[return-value]  # FP32, as its array

        recorded_width = 0 if record_layer is None else self._layers[recorded_index].outputs
        stride = batch * recorded_width
        trajectory = _ZERO * (steps * stride)
        # Empty chunks and rejected sequence shapes must leave moments untouched.
        loss: float | None
        if settled is None:
            assert rule is not None  # one of the two is there
            # The network is looked at after the inputs, whose iteration can edit layer buffers.
            loss = self._run_at_home(rule, frames, incoming, supervised, 0 if record_layer is None else recorded_index + 1,
                                     trajectory, vectorized)
        else:
            integration, noise, rates, time_rate = settled
            self._start_moments(_wanted_moments(rates[0], rates[2]))
            loss = self._gpu.run(frames, incoming, trajectory, recorded_index, supervised, integration, weight_decay,  # type: ignore[assignment]  # one network has one loss
                                 noise, rates, time_rate, timed)
        self._block_learner.continues = False
        if record_layer is None:
            return loss  # type: ignore[return-value]  # one network has one loss
        captured = memoryview(trajectory).toreadonly().cast("B").cast(
            "f", (steps, batch, recorded_width))
        return (loss, captured) if supervised else captured  # type: ignore[return-value]  # one network has one loss

    def _run_at_home(self, rule: Rule, frames: Floats, heard: Floats, supervised: bool, recorded: int, rates: array[float],
                     vectorized: bool) -> float | None:
        """Take a chunk of steps in the library's own memory of the network, which counts them."""
        owned = at_home(self)
        moments = 2 if rule.adam else 1 if rule.momentum else 0
        if owned.counts[MOMENTS] < moments:
            # A call that is refused leaves the network without them.
            self._check(rule.dt)
            owned.remember(moments)
        taken, loss = owned.run(rule, frames, heard, supervised, recorded, rates, vectorized)
        if not taken:
            self._refused(rule.dt)
        return loss if supervised else None

    def _refused(self, dt: float) -> NoReturn:
        """Say what is wrong with a layer that the library refused."""
        self._check(dt)
        raise ValueError("every layer needs finite tau_m and tau_r of at least dt, and a finite eta_scale and plasticity "
                         "that are not negative")

    def _replace_cpu_layers(self, other: MultilayerGLE) -> None:
        # Both caches own the previous layers. Only the incoming constructor
        # checks can be reused, subject to the usual revision and size checks.
        self._layers, clock = other._layers, self._adam_clock
        # The other network goes, and leaves its memory and its layers to this one.
        self._owned = other._owned
        # The layers may be older than what a mixture has last seen of this network.
        self._layers[0]._bindings_changed()
        self._stay_at_home(clock)

    def _take_over(self, other: MultilayerGLE) -> None:
        """Become the CPU network `other`, whose layers may have other widths."""
        steps, adam_steps = other._steps, other._adam_steps
        self._replace_cpu_layers(other)
        self._steps, self._adam_steps = steps, adam_steps
        self._block_learner = BlockLearner(self)

    def _start_moments(self, names: tuple[str, ...]) -> None:
        """Give every layer zero moments `names` where the network keeps none yet."""
        if not names:
            return
        if self._gpu is None:
            if all(len(getattr(layer, name)) for layer in self._layers for name in names):
                return
            wanted = len(names)
            self._validated_state()
            if self._owned is not None and self._owned.holds(self._layers):
                self._owned.remember(wanted)
            else:
                self._take_in(moments=wanted)
            return
        self._gpu.remember(len(names))

    def state_dict(self) -> Checkpoint:
        """Return detached Python data containing parameters and all dynamic state."""
        return self._checkpoint(list)

    def _checkpoint(self, detach: Callable[[Floats], object]) -> Checkpoint:
        """The parameters and state, each buffer detached by `detach` as `_layer_checkpoint` describes."""
        if self._gpu is not None:
            parts = self._gpu.snapshot()
        else:
            parts = (_host_parts(layer, state) for layer, state in zip(self._layers, self._validated_state()))
        return {"version": 1, "steps": self._steps, **_adam_count(self._adam_steps),
                "layers": [_layer_checkpoint(layer, state, detach) for layer, state in zip(self._layers, parts)]}

    @classmethod
    def from_state_dict(cls, checkpoint: Checkpoint, *, device: Device = "cpu") -> Self:
        """Create an independent network from a checkpoint produced by state_dict."""
        if checkpoint["version"] != 1:
            raise ValueError("unsupported checkpoint version")
        layers = []
        for position, state in enumerate(checkpoint["layers"]):
            layer = DenseGLE(state["batch"], state["inputs"], state["outputs"],
                             state["weights"], bias=state["bias"], **_model_options(state))
            for name in (*_STATE_FIELDS[2:], *(("error_slope",) if "error_slope" in state else ()),
                         *(("time_state",) if "time_state" in state else ())):
                buffer = getattr(layer, name)
                buffer[:] = _buffer(state[name], len(buffer), f"layers[{position}].{name}")
            _restore_moments(layer, state, position)
            layers.append(layer)
        network = cls(layers, device=device)
        network._steps = index(checkpoint.get("steps", 0))
        network._adam_steps = index(checkpoint.get("adam_steps", 0))
        return network


def _adam_count(adam_steps: int) -> AdamCount:
    """A checkpoint's count of Adam steps, which it lists only once the network has taken some."""
    return {"adam_steps": adam_steps} if adam_steps else {}
