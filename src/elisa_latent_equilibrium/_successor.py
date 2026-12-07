"""Action-conditioned successor prediction with the exact EVLE block reverse."""

from array import array
from math import isfinite
from operator import index
from typing import NamedTuple

from ._arguments import _matrix, _step_parameters
from ._descent import _descent, _wanted_moments
from ._gpu_training._prediction import train_prediction


class _ForwardTargets(NamedTuple):
    actions: array
    catalog: array


class SuccessorPredictor:
    """Predict fixed observation features for each discrete action.

    A linear readout of the last hidden layer has a row group per action.
    With action_descriptors, one linear readout group per descriptor
    coordinate and a shared intercept compose the successor instead.
    Both forms learn from the executed action through EVLE's block reverse.
    """

    def __init__(self, batch, observation_width, hidden_widths, actions, feature_width, *,
                 dt, tau_m, tau_r, seed=0, device="cpu", action_descriptors=None):
        from . import DenseGLE, MultilayerGLE

        batch, observation_width, actions, feature_width = map(index, (batch, observation_width, actions, feature_width))
        hidden_widths = tuple(map(index, hidden_widths))
        if not hidden_widths or min(batch, observation_width, actions, feature_width, *hidden_widths) < 1:
            raise ValueError("predictor dimensions must be positive and include at least one hidden layer")
        _, dt, tau_m, tau_r, _ = _step_parameters(1, dt, tau_m, tau_r, 0.0)
        widths = (observation_width, *hidden_widths)
        layers = [DenseGLE.initialized(batch, inputs, outputs, activation="tanh", seed=seed + layer)
                  for layer, (inputs, outputs) in enumerate(zip(widths, widths[1:]))]
        coefficients = None if action_descriptors is None else _action_coefficients(action_descriptors)
        if coefficients is not None and len(coefficients) != actions:
            raise ValueError("action_descriptors must have one row per action")
        groups = actions if coefficients is None else len(coefficients[0])
        output_width = groups * feature_width
        immediate = (dt,) * output_width
        layers.append(DenseGLE.initialized(batch, widths[-1], output_width, seed=seed + len(layers),
                                           tau_m=immediate, tau_r=immediate, activation="linear"))
        self._network = MultilayerGLE(layers, device=device)
        self._timing = dict(dt=dt, tau_m=tau_m, tau_r=tau_r)
        self._actions = actions
        self._feature_width = feature_width
        self._coefficients = coefficients
        self._head = None

    @property
    def network(self):
        """The network supplying hidden activity, usable with ActorCritic's normal API."""
        return self._network

    @property
    def action_descriptors(self):
        """The action catalog as finite FP32 tuples, or None for independent heads."""
        return None if self._coefficients is None else tuple(row[1:] for row in self._coefficients)

    def reset_state(self):
        """Start fresh trajectories for all batch rows."""
        self._network.reset_state()

    def with_batch(self, batch, *, device=None):
        """Copy the learned parameters to a new batch starting from rest, optionally on a different device."""
        result = object.__new__(type(self))
        result._network = self._network.with_batch(batch, device=device)
        result._timing = self._timing.copy()
        result._actions = self._actions
        result._feature_width = self._feature_width
        result._coefficients = self._coefficients
        result._head = None
        return result

    def observe(self, observations):
        """Advance the predictor without allocating a hidden activity trajectory."""
        from . import _frozen_rates

        _frozen_rates(self._network, observations, None, **self._timing)

    def encode(self, observations):
        """Advance once per supplied observation and return the last hidden layer's rates."""
        from . import _frozen_rates

        return _frozen_rates(self._network, observations, -2, **self._timing)

    def predict(self, hidden, *, actions=None):
        """Read selected successors from one hidden vector without stepping the network.

        The return order follows actions, or all actions in index order when omitted.
        Use the predictor's training method to update its cached readout.
        """
        chosen = range(self._actions) if actions is None else tuple(map(index, actions))
        if any(not 0 <= action < self._actions for action in chosen):
            raise ValueError("actions contains an index outside the predictor")
        if self._coefficients is None:
            return self._readout(hidden, chosen)
        return self._compose(hidden, (self._coefficients[action] for action in chosen))

    def predict_descriptors(self, hidden, action_descriptors):
        """Compose effects for descriptors, including ones outside the training catalog."""
        if self._coefficients is None:
            raise ValueError("predict_descriptors requires a predictor with action_descriptors")
        return self._compose(hidden, _action_coefficients(action_descriptors, len(self._coefficients[0]) - 1))

    def _compose(self, hidden, coefficients):
        basis = self._readout(hidden, range(len(self._coefficients[0])))
        return self._combine_basis(basis, coefficients)

    def _effects_from_rates(self, rates, actions, coefficients=None):
        """Read forecasts that the observation's forward pass already computed."""
        width = self._feature_width
        catalog = self._coefficients if coefficients is None else coefficients
        if catalog is None:
            return tuple(rates[action * width:(action + 1) * width] for action in actions)
        basis = (rates[start:start + width] for start in range(0, len(rates), width))
        return self._combine_basis(basis, (catalog[action] for action in actions))

    @staticmethod
    def _combine_basis(basis, coefficients):
        features = tuple(zip(*basis))
        return tuple(tuple(sum(value * coefficient for value, coefficient in zip(feature, action))
                           for feature in features) for action in coefficients)

    def _readout(self, hidden, groups):
        width = self._network._layers[-1].inputs
        hidden = _matrix(hidden, 1, width, "hidden", borrow=True)
        if self._head is None:
            if self._network.device == "cpu":
                layer = self._network.layers[-1]
                self._head = layer.weights, layer.bias
            else:
                layer = self._network.state_dict()["layers"][-1]
                self._head = layer["weights"], layer["bias"]
        weights, bias = self._head
        return tuple(tuple(bias[row] + sum(weight * value
                                           for weight, value in zip(weights[row * width:(row + 1) * width], hidden))
                           for row in range(group * self._feature_width, (group + 1) * self._feature_width))
                     for group in groups)

    def action_features(self, hidden, actions):
        """Adapter for scoring the predictor's successor features with ActorCritic."""
        return self.predict(hidden, actions=actions)

    def train_blocks(self, observations, actions, next_features, *, block, eta, optimizer="adam",
                     matrix_precision="single", start=False, checkpoint_steps=None, temporal_credit="reverse"):
        """Train one update per EVLE block on aligned transitions.

        Each step has a batch of current observations, executed action indices,
        and fixed features of the next observation. Use None for an action row
        with no successor target. Set start=True for a fresh batch of episodes.
        A row may be padded without targets after its episode ends. Start a new
        batch to replace episodes so their state cannot cross a boundary.

        On CPU, checkpoint_steps limits the length of the rate tape while
        preserving every cross-checkpoint adjoint and the block's single update.
        Set temporal_credit="forward" on a shallow CPU predictor to compute
        the same derivative with a shared input sensitivity and no rate tape.
        """
        from . import _sequence_buffer

        if temporal_credit not in ("reverse", "forward"):
            raise ValueError("temporal_credit must be 'reverse' or 'forward'")
        forward = temporal_credit == "forward"
        if forward:
            self._check_forward_credit(checkpoint_steps)
        if checkpoint_steps is not None:
            checkpoint_steps = index(checkpoint_steps)
            if checkpoint_steps < 1 or self._network.device != "cpu":
                raise ValueError("checkpoint_steps must be positive and requires the CPU backend")
        first = self._network._layers[0]
        frames = _sequence_buffer(observations, first.batch, first.inputs, "observations")
        features = _sequence_buffer(next_features, first.batch, self._feature_width, "next_features")
        steps = len(frames) // (first.batch * first.inputs)
        if not steps or len(features) != steps * first.batch * self._feature_width:
            raise ValueError("observations and next_features must have the same positive number of steps")
        if forward:
            targets, mix = features, None
            compact, count = self._forward_targets(actions, features, steps, first.batch)
        else:
            targets, mix, count = self._targets(actions, features, steps, first.batch)
            compact = None
        block = index(block)
        if block < 1:
            raise ValueError("block expects a positive number of steps")
        if optimizer not in ("adam", "sgd"):
            raise ValueError("optimizer must be 'adam' or 'sgd'")
        if self._network.device == "cpu":
            if matrix_precision != "single":
                raise ValueError("CPU prediction training requires matrix_precision='single'")
            loss = _train_cpu(self._network, frames, targets, block, eta, optimizer, start, self._timing,
                              mix, checkpoint_steps, compact)
        else:
            if mix is not None:
                raise ValueError("training with action_descriptors requires the CPU backend")
            loss = train_prediction(self._network, frames, targets, block=block, eta=eta, optimizer=optimizer,
                                    matrix_precision=matrix_precision, start=start, **self._timing)
        self._head = None
        return loss * (len(targets) / (self._feature_width * count))

    def keep_replay(self, observations, actions, next_features):
        """Upload equal-length logged histories as compact GPU replay examples."""
        from ._gpu_training._prediction_replay import keep_replay

        return keep_replay(self, observations, actions, next_features)

    def train_replay(self, replay, batches, *, eta, optimizer="adam", matrix_precision="single", max_batches=32):
        """Replay indexed GPU histories, with one update per batch and a loss per batch."""
        from ._gpu_training._prediction_replay import train_replay

        return train_replay(self, replay, batches, eta, optimizer, matrix_precision, max_batches)

    def _check_forward_credit(self, checkpoint_steps):
        layers = self._network._layers
        if self._network.device != "cpu" or len(layers) != 2 or checkpoint_steps is not None:
            raise ValueError("forward temporal credit needs one hidden layer on CPU and no checkpoint_steps")
        hidden, head = layers
        dt = self._timing["dt"]
        times = ((head.tau_m, self._timing["tau_m"]), (head.tau_r, self._timing["tau_r"]))
        if (hidden.tau_m is not None or hidden.tau_r is not None or hidden.activation == "softmax"
                or head.activation != "linear" or any(layer.backward_weights is not None for layer in layers)
                or any(any(time != dt for time in (values if values is not None else (default,)))
                       for values, default in times)):
            raise ValueError("forward temporal credit requires shared hidden timing and an instantaneous linear readout")

    def _targets(self, actions, features, steps, batch):
        width = self._feature_width
        groups = self._actions if self._coefficients is None else 1
        targets = array("f", [float("nan")]) * (steps * batch * groups * width)
        basis = 0 if self._coefficients is None else len(self._coefficients[0])
        mix = array("f", [0.0]) * (steps * batch * basis) if basis else None
        count = 0
        for position, action, actual in self._observed_targets(actions, features, steps, batch):
            start = (position * groups + (action if mix is None else 0)) * width
            targets[start:start + width] = actual
            if mix is not None:
                offset = position * basis
                mix[offset:offset + basis] = array("f", self._coefficients[action])
            count += 1
        return targets, mix, count

    def _forward_targets(self, actions, features, steps, batch):
        executed = array("I", [0]) * (steps * batch)
        catalog = array("f", (value for descriptor in (self._coefficients or ()) for value in descriptor))
        count = 0
        for position, action, _ in self._observed_targets(actions, features, steps, batch):
            executed[position] = action + 1
            count += 1
        return _ForwardTargets(executed, catalog), count

    def _observed_targets(self, actions, features, steps, batch):
        """Validate alignment and visit just the rows with known successors."""
        action_frames = iter(actions)
        width = self._feature_width
        count = 0
        for step in range(steps):
            frame = next(action_frames, None)
            chosen = () if frame is None else tuple(frame)
            if len(chosen) != batch:
                raise ValueError("actions must have one batch of action indices per step")
            for row, action in enumerate(chosen):
                if action is None:
                    continue
                action = index(action)
                if not 0 <= action < self._actions:
                    raise ValueError("actions contains an index outside the predictor")
                position = step * batch + row
                target = features[position * width:(position + 1) * width]
                if not all(map(isfinite, target)):
                    raise ValueError("observed successor features must be finite")
                count += 1
                yield position, action, target
        for _ in action_frames:
            raise ValueError("actions must have one batch of action indices per step")
        if not count:
            raise ValueError("a training chunk must contain an observed successor")


def _action_coefficients(descriptors, width=None):
    """Prepare FP32 coefficients with a shared intercept at position zero."""
    rows = tuple(array("f", row) for row in descriptors)
    if width is None:
        width = len(rows[0]) if rows else 0
    if not width or any(len(row) != width for row in rows):
        raise ValueError("action_descriptors must contain vectors of the same positive width")
    if not all(all(map(isfinite, row)) for row in rows):
        raise ValueError("action_descriptors must contain finite FP32 values")
    return tuple((1.0, *row) for row in rows)


def _train_cpu(model, inputs, targets, block, eta, optimizer, start, timing, mix, checkpoint_steps, compact):
    """Run the same masked block objective in the CPU extension."""
    from . import _cpu_backend, _record

    backend = _cpu_backend()
    if compact is not None:
        entry_name = "train_forward_prediction_block"
    else:
        entry_name = "train_prediction_block" if mix is None else "train_composed_prediction_block"
    operation = getattr(backend, entry_name, None)
    if operation is None:
        raise RuntimeError("rebuild the CPU backend for this predictive block objective")
    first = model._layers[0]
    input_stride = first.batch * first.inputs
    steps = len(inputs) // input_stride
    checkpointed = None
    if checkpoint_steps is not None and checkpoint_steps < min(steps, block):
        checkpointed = getattr(backend, "train_checkpointed_prediction_block", None)
        if checkpointed is None:
            raise RuntimeError("rebuild the CPU backend for checkpointed prediction")
    _, dt, tau_m, tau_r, eta = _step_parameters(1, **timing, eta=eta)
    momentum, _, adam = _descent(optimizer, 0.0, False, None, None, model._adam_steps)
    model._start_moments(_wanted_moments(momentum, adam))
    if start:
        model.reset_state()
    states = model._validated_state()
    layers = [_record(layer, state) for layer, state in zip(model._layers, states)]
    models = model._models(dt)
    output_stride = len(targets) // steps
    mix_stride = 0 if mix is None else len(mix) // steps
    inputs, targets = memoryview(inputs), memoryview(targets)
    mix = None if mix is None else memoryview(mix)
    executed = None if compact is None else memoryview(compact.actions)
    total = 0.0
    for first_step in range(0, steps, block):
        stop = min(first_step + block, steps)
        _, _, adam = _descent(optimizer, 0.0, False, None, None, model._adam_steps)
        count = stop - first_step
        input_block = inputs[first_step * input_stride:stop * input_stride]
        target_block = targets[first_step * output_stride:stop * output_stride]
        coefficients = () if mix is None else (mix[first_step * mix_stride:stop * mix_stride],)
        if compact is not None:
            selected = executed[first_step * first.batch:stop * first.batch]
            loss = operation(layers, models, input_block, target_block, selected, compact.catalog,
                             first.batch, count, dt, tau_m, tau_r, eta, momentum, adam)
        elif checkpointed is not None and checkpoint_steps < count:
            mix_block = coefficients[0] if coefficients else inputs[:0]
            loss = checkpointed(layers, models, input_block, target_block, mix_block, first.batch,
                                count, checkpoint_steps, dt, tau_m, tau_r, eta, momentum, adam)
        else:
            loss = operation(layers, models, input_block, target_block, *coefficients, first.batch,
                             count, dt, tau_m, tau_r, eta, momentum, adam)
        if loss < 0.0:
            if compact is not None:
                raise ValueError("forward temporal credit requires shared hidden timing and an instantaneous linear readout")
            raise ValueError("state and sequence buffers must match the predictor dimensions")
        model._steps += count
        model._adam_steps += int(adam["stepping"])
        total += loss * count
    model._block_learner.continues = False
    return total / steps
