"""Chains of dense latent-equilibrium layers."""

from array import array
from dataclasses import dataclass
from operator import index
from types import SimpleNamespace
from typing import Optional
from weakref import ref

from ._arguments import (_alignment, _buffer, _check_time_constants, _eta_scale, _finite_fp32, _step_parameters,
                         _thread_count, _weight_keep)
from ._descent import (_ADAM_STEP_LIMIT, _MOMENTS, _VELOCITY, _check_moments, _descent, _restore_moments, _start_entry_moments,
                       _start_layer_moments, _wanted_moments)
from ._devices import _check_device
from ._gpu_training._block_methods import BlockMethods
from ._gpu_training._blocks import BlockLearner
from ._layers import (DenseGLE, _ACTIVATIONS, _MODEL_FIELDS, _STATE_FIELDS, _borrowed, _cpu_backend,
                      _host_parts, _latest_change, _layer_checkpoint, _record, _sequence_buffer)
from ._workflow import NetworkWorkflow


def _recheck_buffers(layer, position):
    """Check for resized state or moments on a previously validated dense layer."""
    inputs, outputs, batch = layer.inputs, layer.outputs, layer.batch
    weights, bias = layer.weights, layer.bias
    soma, error_state = layer.soma, layer.error_state
    rates, errors, feedback = layer.rates, layer.errors, layer.feedback
    weight_count, rows = inputs * outputs, batch * outputs
    # Keep the full validator for field-specific diagnostics on a resize.
    if (len(weights) != weight_count or len(bias) != outputs
            or len(soma) != rows or len(error_state) != rows or len(rates) != rows
            or len(errors) != rows or len(feedback) != batch * inputs):
        layer._state_buffers(position=position)
    # A replacement changes the layout revision. The only other source
    # of new buffers here is the paired FP32 allocator for Adam.
    velocity, second = layer.velocity, layer.second_moment
    if velocity or second:
        expected = weight_count + outputs
        if (velocity and len(velocity) != expected) or (second and len(second) != expected):
            _check_moments(layer, position)
    return weights, bias, soma, error_state, rates, errors, feedback


@dataclass(eq=False, repr=False)
class _CpuBinding:
    """Validated layer owners and their native arguments at one step duration."""

    __slots__ = ("change", "dt", "layers", "arguments")

    change: int
    dt: float
    layers: tuple[DenseGLE, ...]
    arguments: tuple[list[dict], Optional[list[dict]]]

    def prepare_moments(self, adam):
        """Lend fresh buffers only to this call until native shape validation succeeds."""
        records = prepared = self.arguments[0]
        for position, record in enumerate(records):
            velocity = not record["velocity"]
            second = adam and not record["second_moment"]
            if velocity or second:
                if prepared is records:
                    prepared = records.copy()
                entry = prepared[position] = record.copy()
                size = len(record["weights"]) + len(record["bias"])
                entry["velocity"], entry["second_moment"] = self.layers[position]._moment_buffers(
                    size, velocity, second)
        return prepared

    def install_moments(self, prepared):
        """Publish only the records that gained optimizer storage."""
        records = self.arguments[0]
        for position, entry in enumerate(prepared):
            if entry is not records[position]:
                layer = self.layers[position]
                layer._install_moments(entry["velocity"], entry["second_moment"])
                records[position] = entry
                # Other networks sharing this layer still need to rebind.
                if layer._revision == self.change + 1:
                    self.change = layer._revision


# What `train` takes and a pass on a GPU can be told.
_PASS_SETTINGS = frozenset({
    "dt", "tau_m", "tau_r", "eta", "eta_backward", "weight_decay", "momentum", "nesterov", "optimizer", "betas", "epsilon",
    "pal_noise", "pal_rate", "pal_decay", "pal_seed", "eta_tau", "vectorized", "threads"})


class MultilayerGLE(NetworkWorkflow, BlockMethods):
    """A chain of dense layers with staggered, one-step feedback at each connection."""

    __slots__ = ("_expert_binding_watchers",)

    _bound: Optional[_CpuBinding] = None
    _initial_layout = None
    _adam_clock = None

    def __init__(self, layers, *, device="cpu"):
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
        states = self._validated_state()
        if any(layer.activation == "softmax" for layer in self._layers[:-1]):
            raise ValueError("softmax is an activation for the last layer")
        if device == "cpu":
            self._initial_layout = self._layers, _latest_change[0]
        else:
            from ._gpu_training._gpu import GPUTraining, device_state
            self._gpu = GPUTraining(device, self._layers,
                                    [device_state(layer, state) for layer, state in zip(self._layers, states)],
                                    [_ACTIVATIONS.index(layer.activation) for layer in self._layers])
            # Only these private templates remain on the host: shapes and what never changes.
            self._layers = tuple(SimpleNamespace(batch=layer.batch, inputs=layer.inputs,
                                                 outputs=layer.outputs, activation=layer.activation,
                                                 tau_m=layer.tau_m, tau_r=layer.tau_r, eta_scale=layer.eta_scale)
                                 for layer in self._layers)

    @property
    def _adam_steps(self):
        binding = self._adam_clock
        if binding is None:
            return self.__dict__["_adam_steps"]
        column, position = binding
        return column.values[position]

    @_adam_steps.setter
    def _adam_steps(self, value):
        binding = self._adam_clock
        if binding is not None:
            column, position = binding
            if type(value) is int and 0 <= value <= _ADAM_STEP_LIMIT:
                column.write(position, value)
                return
            column.valid = False
            self._adam_clock = None
        self.__dict__["_adam_steps"] = value

    def _bind_adam_clock(self, column, position):
        if self._adam_clock is not None:
            self._adam_clock[0].valid = False
        self._adam_clock = column, position

    @property
    def device(self):
        return self._device

    @property
    def device_metrics(self):
        """GPU execution time and phase times for the last chunk, and the device memory the network's buffers hold
        now, block learning's and Gauss-Newton's included."""
        if self._gpu is None:
            return None
        return {"seconds": self._gpu.seconds, "allocated_bytes": self._gpu.held_bytes,
                "phase_seconds": self._gpu.phase_seconds}

    @property
    def layers(self):
        """Live CPU layers or detached snapshots of the GPU layers."""
        if self._gpu is None:
            return self._layers
        return self.from_state_dict(self.state_dict()).layers

    def reset_state(self):
        """Start a new trajectory with the current weights and biases."""
        self._block_learner.continues = False
        if self._gpu is not None:
            self._gpu.reset()
        else:
            for layer in self._layers:
                layer.reset_state()

    def _cpu_records(self, moments=()):
        # Return the records and the last revision covered by their validation.
        # Unchanged layers still have the constructor's dimensions, independent
        # storage and FP32 moment types. In-place resizing needs a fresh check.
        initial = self._initial_layout
        self._initial_layout = None
        if initial is not None and initial[0] is self._layers and moments in ((), _VELOCITY, _MOMENTS):
            change = _latest_change[0]
            records = []
            for position, layer in enumerate(self._layers):
                if type(layer) is not DenseGLE or layer._layout_revision > initial[1]:
                    break
                state = _recheck_buffers(layer, position)
                if moments:
                    first = not layer.velocity
                    second = moments == _MOMENTS and not layer.second_moment
                    if first or second:
                        layer._allocate_moments(len(state[0]) + len(state[1]), first, second)
                        # A gap may include a change outside this binding.
                        if layer._revision == change + 1:
                            change = layer._revision
                records.append(_record(layer, state))
            else:
                return records, change
        if moments:
            self._start_moments(moments)
        change = _latest_change[0]
        return [_record(layer, state) for layer, state in zip(self._layers, self._validated_state())], change

    def _validated_state(self):
        states = []
        seen = set()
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

    def run(self, inputs, signals, *, dt, tau_m, tau_r, eta, eta_backward=0.0, weight_decay=0.0, momentum=0.0,
            nesterov=False, optimizer="sgd", betas=None, epsilon=None, pal_noise=0.0, pal_rate=0.0, pal_decay=None,
            pal_seed=0, eta_tau=0.0, record_layer=None, threads=None):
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
        call to call, and are kept in checkpoints. Backward and aligned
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
        """
        return self._run(inputs, signals, "signals", dt, tau_m, tau_r, eta, record_layer,
                         threads=threads, eta_backward=eta_backward, weight_decay=weight_decay,
                         descent=(optimizer, momentum, nesterov, betas, epsilon),
                         alignment=(pal_noise, pal_rate, pal_decay, pal_seed), eta_tau=eta_tau)

    def train(self, inputs, targets, *, dt, tau_m, tau_r, eta, eta_backward=0.0, weight_decay=0.0, momentum=0.0,
              nesterov=False, optimizer="sgd", betas=None, epsilon=None, pal_noise=0.0, pal_rate=0.0,
              pal_decay=None, pal_seed=0, eta_tau=0.0, record_layer=None, vectorized=False, threads=None):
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
        Phaseless Alignment Learning and eta_tau moves learned time constants as run() describes.
        The loss is the mean squared distance between rates and targets for every activation.
        """
        return self._run(inputs, targets, "targets", dt, tau_m, tau_r, eta, record_layer,
                         vectorized=vectorized, threads=threads, eta_backward=eta_backward,
                         weight_decay=weight_decay, descent=(optimizer, momentum, nesterov, betas, epsilon),
                         alignment=(pal_noise, pal_rate, pal_decay, pal_seed), eta_tau=eta_tau)

    def _models(self, dt, eta_tau=0.0):
        """One model per layer for the CPU backend, or none when every layer is plain."""
        return ([] if all(layer.is_plain for layer in self._layers)
                else [layer._model(dt, eta_tau) for layer in self._layers])

    def _cpu_bindings(self, dt, *, defer_models=False, recheck=False, moments=()):
        """The layer records and models a native call borrows, refreshed on buffer or setting changes.

        A change elsewhere only requires checking each layer's revision.
        Native calls still validate shapes for buffers resized in place.
        Sequence calls also recheck sizes and time constants for diagnostics.
        Activation-only trainers can defer model dictionaries. None means
        pending, while an empty list represents a validated plain network.
        """
        if moments and self._initial_layout is None:
            self._start_moments(moments)
            moments = ()
        layers, change = self._layers, _latest_change[0]
        cached = self._bound
        if cached is not None and cached.layers is layers:
            previous = cached.change
            if previous == change or all(layer._revision <= previous for layer in layers):
                if recheck or cached.dt != dt:
                    return self._retime_bindings(cached, change, dt, defer_models)
                if not defer_models and cached.arguments[1] is None:
                    cached.arguments = cached.arguments[0], self._models(dt)
                cached.change = change
                return cached.arguments
        records, change = self._cpu_records(moments)
        bound = records, None if defer_models else self._models(dt)
        self._bound = _CpuBinding(change, dt, layers, bound)
        return bound

    def _retime_bindings(self, cached, change, dt, defer_models):
        # Dense records contain no step duration. Recheck resizable buffers
        # and time constants before publishing a new validated duration.
        records, models = cached.arguments
        for position, layer in enumerate(self._layers):
            if type(layer) is not DenseGLE:
                records, change = self._cpu_records()
                models = None
                break
            _recheck_buffers(layer, position)
            if models and not defer_models:
                _check_time_constants(layer, dt)
        if defer_models:
            models = None
        elif models is None:
            models = self._models(dt)
        if cached.dt == dt and records is cached.arguments[0] and models is cached.arguments[1]:
            cached.change = change
            return cached.arguments
        bound = records, models
        self._bound = _CpuBinding(change, dt, self._layers, bound)
        return bound

    def _settled(self, dt, tau_m, tau_r, eta, eta_backward, weight_decay, descent, alignment, eta_tau):
        """What a call's settings come to, once they are known to be sound: the numbers that every step takes, the
        settings of alignment and of descent, and the rate of the time constants."""
        _, *integration = _step_parameters(1, dt, tau_m, tau_r, eta)
        eta_tau = _eta_scale(eta_tau, "eta_tau")
        integration.append(_finite_fp32(eta_backward, "eta_backward"))
        integration.append(_weight_keep(integration[3], weight_decay))
        descent = _descent(*descent, self._adam_steps)
        alignment = _alignment(*alignment, self._steps)
        if self._gpu is not None:
            for layer in self._layers:
                _check_time_constants(layer, integration[0])
        return integration, alignment, descent, eta_tau

    def _train_pass(self, inputs, targets, steps, length, repeat, settings, *, order=None, hold=1):
        """The mean loss of a pass, which a GPU takes in one call unless `train` has to take its chunks."""
        losses = None
        if self._gpu is not None and self._fits_natively() and settings.keys() <= _PASS_SETTINGS:
            losses = self._pass_on_gpu(inputs, targets, steps, length, repeat, order, hold, **settings)
        if losses is None:
            return super()._train_pass(inputs, targets, steps, length, repeat, settings, order=order, hold=hold)
        return losses[0]

    def _pass_on_gpu(self, inputs, targets, steps, length, repeat, order, hold, *, dt, tau_m, tau_r, eta,
                     eta_backward=0.0, weight_decay=0.0, momentum=0.0, nesterov=False, optimizer="sgd", betas=None,
                     epsilon=None, pal_noise=0.0, pal_rate=0.0, pal_decay=None, pal_seed=0, eta_tau=0.0,
                     vectorized=False, threads=None):
        from ._gpu_training._passes import Course, whole_pass
        integration, alignment, descent, eta_tau = self._settled(
            dt, tau_m, tau_r, eta, eta_backward, weight_decay, (optimizer, momentum, nesterov, betas, epsilon),
            (pal_noise, pal_rate, pal_decay, pal_seed), eta_tau)
        self._start_moments(_wanted_moments(descent[0], descent[2]))
        first, last = self._layers[0], self._layers[-1]
        course = Course([(inputs, targets)], first.batch, (first.inputs, last.outputs), steps, length, repeat, hold, order)
        losses = whole_pass(self, course, integration, alignment, descent, eta_tau)
        self._block_learner.continues = False
        return losses

    def _run(self, inputs, values, values_name, dt, tau_m, tau_r, eta, record_layer, *, vectorized=False,
             threads=None, eta_backward=0.0, weight_decay=0.0, descent=("sgd", 0.0, False, None, None),
             alignment=(0.0, 0.0, None, 0), eta_tau=0.0):
        supervised = values_name == "targets"
        integration, alignment, (momentum, nesterov, adam), eta_tau = self._settled(
            dt, tau_m, tau_r, eta, eta_backward, weight_decay, descent, alignment, eta_tau)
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
        frames = _sequence_buffer(inputs, batch, first.inputs, "inputs")
        incoming = _sequence_buffer(values, batch, last.outputs, values_name)
        steps = len(frames) // (batch * first.inputs)
        if len(incoming) != steps * batch * last.outputs:
            raise ValueError(f"inputs and {values_name} must contain the same number of frames")
        if steps == 0:
            if self._gpu is None:
                self._validated_state()
            if supervised:
                raise ValueError("targets must contain at least one frame")
            return None if record_layer is None else memoryview(array("f")).toreadonly()

        recorded_width = 0 if record_layer is None else self._layers[recorded_index].outputs
        stride = batch * recorded_width
        trajectory = array("f", [0]) * (steps * stride)
        # Empty chunks and rejected sequence shapes must leave moments untouched.
        moments = _wanted_moments(momentum, adam)
        if self._gpu is not None:
            self._start_moments(moments)
            loss = self._gpu.run(frames, incoming, trajectory, recorded_index, batch, steps,
                                 supervised, integration, alignment, (momentum, nesterov, adam), eta_tau)
        else:
            _cpu = _cpu_backend()
            workers = _thread_count(threads)
            # Binding follows input iteration, which can edit layer buffers.
            # Learned time rates belong to a call, never to the shared binding.
            records, models = self._cpu_bindings(integration[0], defer_models=bool(eta_tau), recheck=True)
            if eta_tau:
                models = self._models(integration[0], eta_tau)
            binding = self._bound
            prepared = binding.prepare_moments(adam["stepping"]) if moments else records
            arguments = (prepared, models, frames, incoming, trajectory, recorded_index,
                         batch, steps, *integration, momentum, nesterov, adam, alignment)
            if supervised:
                loss = _cpu.train_sequence(*arguments, vectorized, workers)
                valid = loss != -1.0
            else:
                loss = None
                valid = _cpu.advance_sequence(*arguments, workers)
            if not valid:
                raise ValueError("state and sequence buffers must match layer dimensions")
            if prepared is not records:
                binding.install_moments(prepared)
        self._steps += steps
        self._adam_steps += steps if adam["stepping"] else 0
        self._block_learner.continues = False
        if record_layer is None:
            return loss
        captured = memoryview(trajectory).toreadonly().cast("B").cast(
            "f", (steps, batch, recorded_width))
        return (loss, captured) if supervised else captured

    def __setattr__(self, name, value):
        if name == "_layers" and getattr(self, "_expert_binding_watchers", None) is not None:
            for layer in self._layers:
                layer._unwatch_network_bindings(self)
            object.__setattr__(self, name, value)
            for layer in value:
                layer._watch_network_bindings(self)
            # Incoming layers may predate the current team binding.
            value[0]._bindings_changed()
        else:
            object.__setattr__(self, name, value)

    def _watch_expert_bindings(self, revision):
        watchers = getattr(self, "_expert_binding_watchers", None)
        target = ref(revision)
        if watchers is None:
            self._expert_binding_watchers = (target,)
            for layer in self._layers:
                layer._watch_network_bindings(self)
            return
        watchers = tuple(live for live in watchers if live() is not None)
        self._expert_binding_watchers = watchers if target in watchers else (*watchers, target)

    def _publish_expert_binding_change(self, change):
        for watcher in self._expert_binding_watchers:
            revision = watcher()
            if revision is not None:
                revision.mark = change

    def _replace_cpu_layers(self, other):
        # Both caches own the previous layers. Only the incoming constructor
        # checks can be reused, subject to the usual revision and size checks.
        watched = getattr(self, "_expert_binding_watchers", None) is not None
        self._layers = other._layers
        self._initial_layout = other._initial_layout
        self._bound = None
        if not watched:
            self._layers[0]._bindings_changed()

    def _take_over(self, other):
        """Become the CPU network `other`, whose layers may have other widths."""
        self._replace_cpu_layers(other)
        self._steps, self._adam_steps = other._steps, other._adam_steps
        self._block_learner = BlockLearner(self)

    def _start_moments(self, names):
        """Give every layer zero moments `names` where the network keeps none yet."""
        if not names:
            return
        if self._gpu is None:
            for layer in self._layers:
                _start_layer_moments(layer, names)
            return
        if all(self._gpu.keeps(name) for name in names):
            return
        checkpoint = self._checkpoint(_borrowed)
        for entry in checkpoint["layers"]:
            _start_entry_moments(entry, names)
        restored = type(self).from_state_dict(checkpoint, device=self._device)
        self._layers, self._gpu = restored._layers, restored._gpu

    def state_dict(self):
        """Return detached Python data containing parameters and all dynamic state."""
        return self._checkpoint(list)

    def _checkpoint(self, detach):
        """The parameters and state, each buffer detached by `detach` as `_layer_checkpoint` describes."""
        if self._gpu is not None:
            parts = self._gpu.snapshot()
        else:
            parts = (_host_parts(layer, state) for layer, state in zip(self._layers, self._validated_state()))
        return {"version": 1, "steps": self._steps, **_adam_count(self._adam_steps),
                "layers": [_layer_checkpoint(layer, state, detach) for layer, state in zip(self._layers, parts)]}

    @classmethod
    def from_state_dict(cls, checkpoint, *, device="cpu"):
        """Create an independent network from a checkpoint produced by state_dict."""
        if checkpoint["version"] != 1:
            raise ValueError("unsupported checkpoint version")
        layers = []
        for position, state in enumerate(checkpoint["layers"]):
            layer = DenseGLE(state["batch"], state["inputs"], state["outputs"],
                             state["weights"], bias=state["bias"],
                             **{name: state[name] for name in _MODEL_FIELDS if name in state})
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


def _adam_count(adam_steps):
    """A checkpoint's count of Adam steps, which it lists only once the network has taken some."""
    return {"adam_steps": adam_steps} if adam_steps else {}
