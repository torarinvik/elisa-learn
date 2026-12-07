"""Dense FP32 latent-equilibrium reference operations."""

from array import array
from itertools import chain
from operator import attrgetter, index
from types import SimpleNamespace

from ._gpu_training._blocks import BlockLearner
from ._gpu_training._block_methods import BlockMethods
from ._gpu_training._examples import DeviceExamples
from ._gpu_training._pause import BlockMemory, BlockPause
from ._gpu_training._prediction_replay import ReplayBatches, SuccessorReplay
from ._actor_critic import ActionDecision, ActorCritic
from ._actor_batch import BatchActorCritic
from ._arguments import (_alignment, _buffer, _check_time_constants, _eta_scale, _finite_fp32, _matrix,
                         _step_parameters, _thread_count, _time_constants, _weight_keep)
from ._descent import (_check_moments, _descent, _restore_moments, _start_entry_moments, _start_layer_moments,
                       _wanted_moments)
from ._build import build_fingerprint
from ._devices import _check_device, available_devices, device_count
from ._datasets import (final_rates, folds, mean_rates, present, rescale, sequence_batches, split, standardize,
                        unstandardize)
from ._initialization import InitializedLayer
from ._planning import PlannedSuccessor, SuccessorPlanner
from ._planning._contingent import (ContingentDecision, ContingentPlan, ContingentSuccessorPlanner,
                                    ObservationBranch, ObservationOutcome)
from ._outcome_successor import EncodedOutcomes, OutcomeReplay, OutcomeSuccessor, SuccessorEvent
from ._metrics import (accuracy, balanced_accuracy, class_scores, confusion_matrix, cross_entropy, one_hot,
                       predicted_labels, roc_auc, top_k_accuracy)
from ._regression_metrics import mean_absolute_error, mean_squared_error, r2_score
from ._tables import encode_labels, read_csv
from ._toy_datasets import spirals, two_moons
from ._schedules import (cosine_decay, cosine_restarts, exponential_decay, linear_decay, reduce_on_plateau,
                         step_decay, warmup)
from ._successor import SuccessorPredictor
from ._successor_adaptation import AdaptiveForecast, SuccessorAdapter, SuccessorSnapshot
from ._context_recognition import ContextBelief, SuccessorContextFilter
from ._workflow import FitHistory, NetworkWorkflow

_STATE_FIELDS = ("weights", "bias", "soma", "error_state", "rates", "errors", "feedback")
# The activations a layer can use, in the order the CPU backend numbers them.
_ACTIVATIONS = ("linear", "tanh", "logistic", "relu", "softmax", "leaky_relu", "elu", "softplus")


def _cpu_backend():
    # Importing the extension binds it in this module, so later calls only look it up.
    backend = globals().get("_cpu")
    if backend is None:
        try:
            from . import _cpu as backend
        except ImportError as error:
            raise RuntimeError("unable to load the CPU backend; build it with make") from error
    return backend



class DenseGLE(InitializedLayer):
    """One GLE layer with persistent FP32 state.

    Weights have shape (outputs, inputs) and bias has length outputs.
    The constructor copies both so each layer owns its parameters.

    A plain layer is linear, takes its time constants from each call, and
    sends errors to its inputs through its transposed weights. activation
    names another rate function: "tanh", "logistic", "relu", "leaky_relu",
    "elu", "softplus", or "softmax" for a last layer trained on targets. tau_m and tau_r give each neuron
    its own membrane and prospective time constant. backward_weights, of
    shape (inputs, outputs), carry the errors instead of the transposed
    weights, and learn to follow them when a call sets eta_backward.
    aligned_weights, of the same shape, are what Phaseless Alignment
    Learning aligns to the forward weights; they start as a copy of the
    backward weights unless given. eta_scale multiplies the learning rate
    and the weight decay of the layer's forward weights and bias; 0 freezes
    them. A layer trained with momentum keeps a velocity for each forward
    weight and bias in `velocity`, the weights' first; it is empty until then.
    Under Adam the velocities are the first moments, and `second_moment`
    holds the second moments in the same order.

    learns_time_constants=True lets a call's eta_tau move the layer's own
    tau_m and tau_r, which it then requires, toward a lower loss. The layer
    keeps what that learning needs in `time_state`, for each sample and
    neuron, and in `time_moments`, for each neuron; both are None otherwise.
    """

    def __init__(self, batch, inputs, outputs, weights, *, bias=None, activation="linear",
                 tau_m=None, tau_r=None, backward_weights=None, aligned_weights=None, eta_scale=1.0,
                 learns_time_constants=False):
        self.batch, self.inputs, self.outputs = map(index, (batch, inputs, outputs))
        if min(self.batch, self.inputs, self.outputs) < 1:
            raise ValueError("layer dimensions must be positive")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"unknown activation {activation!r}; choose one of {', '.join(_ACTIVATIONS)}")
        batch, inputs, outputs = self.batch, self.inputs, self.outputs
        self.weights = _matrix(weights, outputs, inputs, "weights")
        self.activation = activation
        self.eta_scale = _eta_scale(eta_scale)
        self.tau_m = None if tau_m is None else _time_constants(tau_m, outputs, "tau_m")
        self.tau_r = None if tau_r is None else _time_constants(tau_r, outputs, "tau_r")
        self.backward_weights = (None if backward_weights is None
                                 else array("f", _matrix(backward_weights, inputs, outputs, "backward_weights")))
        if aligned_weights is not None and backward_weights is None:
            raise ValueError("aligned_weights belong to a layer with backward_weights")
        self.aligned_weights = (None if backward_weights is None
                                else array("f", self.backward_weights) if aligned_weights is None
                                else array("f", _matrix(aligned_weights, inputs, outputs, "aligned_weights")))
        self.error_slope = None if backward_weights is None else array("f", [0]) * (batch * outputs)
        zeros = array("f", [0])
        if learns_time_constants and (self.tau_m is None or self.tau_r is None):
            raise ValueError("a layer that learns its time constants needs its own tau_m and tau_r")
        self.time_state = zeros * (_TIME_STATE_PARTS * batch * outputs) if learns_time_constants else None
        self.time_moments = zeros * (_TIME_MOMENT_PARTS * outputs) if learns_time_constants else None
        self.bias = zeros * outputs if bias is None else _buffer(bias, outputs, "bias")
        self.soma = zeros * (batch * outputs)
        self.error_state = zeros * (batch * outputs)
        self.rates = zeros * (batch * outputs)
        self.errors = zeros * (batch * outputs)
        self.feedback = zeros * (batch * inputs)
        self.velocity = array("f")
        self.second_moment = array("f")

    def __repr__(self):
        return (f"DenseGLE(batch={self.batch}, inputs={self.inputs}, outputs={self.outputs}, "
                f"activation={self.activation!r})")

    @property
    def is_plain(self):
        """Whether the layer is linear, shares the call's time constants, and has no backward weights."""
        return (self.activation == "linear" and self.tau_m is None and self.tau_r is None
                and self.backward_weights is None)

    @property
    def learns_time_constants(self):
        """Whether a call's eta_tau moves the layer's time constants."""
        return self.time_state is not None

    def _model(self, dt, eta_tau=0.0):
        """What sets the layer apart from a plain one, as the CPU backend takes it."""
        empty = array("f")
        _check_time_constants(self, dt)
        learns = self.time_state is not None
        return {"activation": _ACTIVATIONS.index(self.activation),
                "tau_m": empty if self.tau_m is None else self.tau_m,
                "tau_r": empty if self.tau_r is None else self.tau_r,
                "backward": empty if self.backward_weights is None else self.backward_weights,
                "error_slope": empty if self.error_slope is None else self.error_slope,
                "aligned": empty if self.aligned_weights is None else self.aligned_weights,
                "time_rate": eta_tau if learns else 0.0,
                "time_state": self.time_state if learns else empty,
                "time_moments": self.time_moments if learns else empty}

    @property
    def rates_view(self):
        """Live, read-only FP32 matrix of shape (batch, outputs)."""
        return memoryview(self.rates).cast("B").cast("f", (self.batch, self.outputs)).toreadonly()

    @property
    def feedback_view(self):
        """Live, read-only FP32 matrix of shape (batch, inputs)."""
        return memoryview(self.feedback).cast("B").cast("f", (self.batch, self.inputs)).toreadonly()

    def reset_state(self):
        """Start a new trajectory with the current weights and bias."""
        zeros = array("f", [0]) * (self.batch * self.outputs)
        for field in (self.soma, self.error_state, self.rates, self.errors):
            field[:] = zeros
        self.feedback[:] = zeros if self.inputs == self.outputs else array("f", [0]) * len(self.feedback)
        if self.error_slope is not None:
            self.error_slope[:] = zeros
        if self.time_state is not None:
            self.time_state[:] = array("f", [0]) * len(self.time_state)

    def _state_buffers(self):
        state = tuple(getattr(self, name) for name in _STATE_FIELDS)
        if len({id(x) for x in state}) != len(state) or any(
            type(x) is not array or x.typecode != "f" for x in state
        ):
            raise ValueError("state buffers must be independent FP32 arrays")
        return state

    def advance(self, inputs, signals, *, steps=1, dt, tau_m, tau_r, eta):
        """Advance with fixed inputs and incoming errors. Eta is the SGD gain per step.

        Inputs have shape (batch, inputs) and signals have shape (batch, outputs).
        Pass flat numeric iterables or two-dimensional native FP32 buffers.
        Contiguous FP32 views backed by independent Python arrays can be borrowed
        for this call. Inputs sharing layer state are snapshotted before stepping.
        """
        *timing, eta = _step_parameters(steps, dt, tau_m, tau_r, eta)
        parameters = (*timing, eta * self.eta_scale)
        b, i, o = self.batch, self.inputs, self.outputs
        state = self._state_buffers()
        input_values = _matrix(inputs, b, i, "inputs", state=state, borrow=True)
        signal_values = _matrix(signals, b, o, "signals", state=state, borrow=True)
        if not _cpu_backend().advance(*state, input_values, signal_values,
                            b, i, o, *parameters):
            raise ValueError("state buffers must match the layer dimensions")

def _sequence_buffer(values, rows, columns, name):
    """Normalize a sequence of matrices into one native FP32 buffer."""
    try:
        view = memoryview(values)
    except TypeError:
        view = None
    if view is not None and view.ndim == 3:
        if view.shape[1:] != (rows, columns):
            raise ValueError(f"{name} expects shape (steps, {rows}, {columns}), received {view.shape}")
        if view.format != "f":
            raise TypeError(f"{name} expects native FP32, received format {view.format!r}; convert to float32")
        if not view.nbytes:
            return array("f")
        if view.c_contiguous and type(view.obj) is bytes:
            return view.cast("B").cast("f")
        packed = array("f")
        packed.frombytes(view.cast("B") if view.c_contiguous else view.tobytes())
        return packed

    packed = array("f")
    for position, frame in enumerate(values):
        if type(frame) is array and frame.typecode == "f" and len(frame) == rows * columns:
            packed.extend(frame)
        else:
            matrix = _matrix(frame, rows, columns, f"{name}[{position}]", borrow=True)
            packed.frombytes(memoryview(matrix).cast("B"))
    return packed


def _frozen_rates(model, inputs, record_layer, **timing):
    """Record a layer with silent signals and bulk-packed inputs."""
    first, last = model._layers[0], model._layers[-1]
    frames = _sequence_buffer(inputs, first.batch, first.inputs, "inputs")
    steps = len(frames) // (first.batch * first.inputs)
    if not steps:
        raise ValueError("inputs must contain at least one frame")
    # Immutable backing lets run borrow both packed buffers without revisiting
    # their frames in Python.
    frames = memoryview(frames.tobytes()).cast("f", (steps, first.batch, first.inputs))
    silence = memoryview(bytes(4 * steps * first.batch * last.outputs)).cast(
        "f", (steps, first.batch, last.outputs))
    return model.run(frames, silence, eta=0.0, record_layer=record_layer, **timing)


_MODEL_FIELDS = ("activation", "tau_m", "tau_r", "backward_weights", "aligned_weights", "eta_scale",
                 "learns_time_constants")
# How many values a layer that learns its time constants keeps for each sample and neuron, and for each neuron.
_TIME_STATE_PARTS, _TIME_MOMENT_PARTS = 5, 6
# The parts of a layer's state that only some layers have, in the order checkpoints list them.
_MODEL_PARTS = ("tau_m", "tau_r", "backward_weights", "error_slope", "aligned_weights", "velocity", "second_moment",
                "time_state", "time_moments")
# What a CPU layer lends a native call. Any change to these names a different binding.
_LAYOUT = attrgetter("batch", "inputs", "outputs", "activation", "eta_scale")
_BOUND = attrgetter(*_STATE_FIELDS, *_MODEL_PARTS)


def _borrowed(buffer):
    """The buffer itself, for a checkpoint that a constructor, which copies every buffer, takes at once."""
    return buffer


def _layer_checkpoint(layer, parts, detach=list):
    """One layer's checkpoint entry from its buffers followed by its model parts, None where absent.

    detach turns each buffer into the entry's value: a list, the entry's
    own copy, for a checkpoint that may be kept or written out, or
    `_borrowed` for one that only builds another network.
    """
    entry = {"batch": layer.batch, "inputs": layer.inputs, "outputs": layer.outputs,
             **{name: detach(buffer) for name, buffer in zip(_STATE_FIELDS, parts)}}
    model = dict(zip(_MODEL_PARTS, parts[len(_STATE_FIELDS):]))
    # A plain layer adds nothing, so its checkpoint reads the same as before layers had models.
    if layer.activation != "linear" or any(part is not None for part in model.values()):
        entry["activation"] = layer.activation
        entry.update((name, detach(part)) for name, part in model.items() if part is not None)
    if layer.eta_scale != 1.0:
        entry["eta_scale"] = layer.eta_scale
    if model["time_state"] is not None:
        entry["learns_time_constants"] = True
    return entry


def _record(layer, state):
    """A CPU layer's buffers, learning-rate scale and moments, as the CPU backend takes them."""
    return {**dict(zip(_STATE_FIELDS, state)), "eta_scale": layer.eta_scale, "velocity": layer.velocity,
            "second_moment": layer.second_moment}


def _model_part(layer, name):
    """A layer's part `name` of _MODEL_PARTS, or None where it has none, as moments have until used."""
    part = getattr(layer, name)
    return None if part is None or not len(part) else part


def _host_parts(layer, state):
    """A CPU layer's buffers followed by its model parts."""
    return (*state, *(_model_part(layer, name) for name in _MODEL_PARTS))


class MultilayerGLE(NetworkWorkflow, BlockMethods):
    """A chain of dense layers with staggered, one-step feedback at each connection."""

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
        if device != "cpu":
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

    def _validated_state(self):
        states = []
        seen = set()
        batch = self._layers[0].batch
        width = self._layers[0].inputs
        for position, layer in enumerate(self._layers):
            if layer.batch != batch or layer.inputs != width or min(batch, width, layer.outputs) < 1:
                raise ValueError(f"layers[{position}] dimensions must match the preceding connection")
            state = layer._state_buffers()
            sizes = (width * layer.outputs, layer.outputs, *((batch * layer.outputs,) * 4), batch * width)
            for name, buffer, size in zip(_STATE_FIELDS, state, sizes):
                if len(buffer) != size:
                    raise ValueError(f"layers[{position}].{name} expects {size} values, received {len(buffer)}")
                if id(buffer) in seen:
                    raise ValueError(f"layers[{position}].{name} must have independent storage")
                seen.add(id(buffer))
            _check_moments(layer, position)
            states.append(state)
            width = layer.outputs
        return states

    def run(self, inputs, signals, *, dt, tau_m, tau_r, eta, eta_backward=0.0, weight_decay=0.0, momentum=0.0,
            nesterov=False, optimizer="sgd", betas=None, epsilon=None, pal_noise=0.0, pal_rate=0.0, pal_decay=None,
            pal_seed=0, eta_tau=0.0, record_layer=None, threads=None):
        """Train on paired sequences of batch matrices, taking one step per pair.

        With record_layer set, return a read-only FP32 snapshot with shape
        (steps, batch, selected width). An empty chunk returns an empty view.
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

    def _cpu_bindings(self, dt):
        """The layer records and models a native call borrows, checked again only when a buffer or setting changes.

        The cache holds the buffers themselves, so their identities stay unique while it lives. The native call
        still checks every shape, including buffers resized in place.
        """
        layers = self._layers
        signature = dt, tuple(map(_LAYOUT, layers)), tuple(map(id, chain.from_iterable(map(_BOUND, layers))))
        cached = self.__dict__.get("_bound")
        if cached is None or cached[0] != signature:
            records = [_record(layer, state) for layer, state in zip(self._layers, self._validated_state())]
            cached = self._bound = signature, records, self._models(dt)
        return cached[1], cached[2]

    def _run(self, inputs, values, values_name, dt, tau_m, tau_r, eta, record_layer, *, vectorized=False,
             threads=None, eta_backward=0.0, weight_decay=0.0, descent=("sgd", 0.0, False, None, None),
             alignment=(0.0, 0.0, None, 0), eta_tau=0.0):
        supervised = values_name == "targets"
        _, *integration = _step_parameters(1, dt, tau_m, tau_r, eta)
        eta_tau = _eta_scale(eta_tau, "eta_tau")
        integration.append(_finite_fp32(eta_backward, "eta_backward"))
        integration.append(_weight_keep(integration[3], weight_decay))
        momentum, nesterov, adam = _descent(*descent, self._adam_steps)
        alignment = _alignment(*alignment, self._steps)
        self._start_moments(_wanted_moments(momentum, adam))
        if self._gpu is not None:
            for layer in self._layers:
                _check_time_constants(layer, integration[0])
        states = self._validated_state() if self._gpu is None else None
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
            if supervised:
                raise ValueError("targets must contain at least one frame")
            return None if record_layer is None else memoryview(array("f")).toreadonly()

        recorded_width = 0 if record_layer is None else self._layers[recorded_index].outputs
        stride = batch * recorded_width
        trajectory = array("f", [0]) * (steps * stride)
        if self._gpu is not None:
            loss = self._gpu.run(frames, incoming, trajectory, recorded_index, batch, steps,
                                 supervised, integration, alignment, (momentum, nesterov, adam), eta_tau)
        else:
            _cpu = _cpu_backend()
            records = [_record(layer, state) for layer, state in zip(self._layers, states)]
            arguments = (records, self._models(integration[0], eta_tau), frames, incoming, trajectory, recorded_index,
                         batch, steps, *integration, momentum, nesterov, adam, alignment)
            if supervised:
                loss = _cpu.train_sequence(*arguments, vectorized, _thread_count(threads))
                valid = loss != -1.0
            else:
                loss = None
                valid = _cpu.advance_sequence(*arguments, _thread_count(threads))
            if not valid:
                raise ValueError("state and sequence buffers must match layer dimensions")
        self._steps += steps
        self._adam_steps += steps if adam["stepping"] else 0
        self._block_learner.continues = False
        if record_layer is None:
            return loss
        captured = memoryview(trajectory).toreadonly().cast("B").cast(
            "f", (steps, batch, recorded_width))
        return (loss, captured) if supervised else captured

    def _start_moments(self, names):
        """Give every layer zero moments `names` where the network keeps none yet."""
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


from ._population import DeviceChunk, GLEPopulation  # noqa: E402  (imports names defined above)
from ._population_fit import PopulationFitting  # noqa: E402  (imports names defined above)
from ._two_layer import TwoLayerGLE  # noqa: E402  (imports names defined above)

__all__ = ["ActionDecision", "ActorCritic", "BatchActorCritic", "ContingentDecision", "ContingentPlan", "ContingentSuccessorPlanner", "BlockMemory", "BlockPause", "DenseGLE", "DeviceChunk", "DeviceExamples", "FitHistory", "GLEPopulation",
           "MultilayerGLE", "ObservationBranch", "ObservationOutcome", "PlannedSuccessor", "PopulationFitting", "ReplayBatches", "SuccessorPlanner", "SuccessorPredictor", "SuccessorReplay", "SuccessorSnapshot", "SuccessorAdapter", "AdaptiveForecast", "ContextBelief", "SuccessorContextFilter", "TwoLayerGLE", "accuracy", "available_devices", "balanced_accuracy", "build_fingerprint",
           "EncodedOutcomes", "OutcomeReplay", "OutcomeSuccessor", "SuccessorEvent", "class_scores", "confusion_matrix", "cosine_decay", "cosine_restarts",
           "cross_entropy", "device_count", "encode_labels", "exponential_decay", "final_rates", "folds", "linear_decay",
           "mean_absolute_error", "mean_rates", "mean_squared_error", "one_hot", "predicted_labels", "present",
           "r2_score", "read_csv", "reduce_on_plateau", "rescale", "roc_auc", "sequence_batches", "spirals", "split",
           "standardize", "step_decay", "top_k_accuracy", "two_moons", "unstandardize", "warmup"]
