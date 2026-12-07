"""Action-conditioned successor prediction with the exact EVLE block reverse."""

from array import array
from math import isfinite
from operator import index

from ._arguments import _matrix, _step_parameters
from ._descent import _descent, _wanted_moments
from ._gpu_training._prediction import train_prediction


class SuccessorPredictor:
    """Predict fixed observation features for each discrete action.

    A linear readout of the last hidden layer has a row group per action.
    Training uses targets for the executed action only. The hidden layers
    receive the error through EVLE's usual block reverse.
    """

    def __init__(self, batch, observation_width, hidden_widths, actions, feature_width, *,
                 dt, tau_m, tau_r, seed=0, device="cpu"):
        from . import DenseGLE, MultilayerGLE

        batch, observation_width, actions, feature_width = map(index, (batch, observation_width, actions, feature_width))
        hidden_widths = tuple(map(index, hidden_widths))
        if not hidden_widths or min(batch, observation_width, actions, feature_width, *hidden_widths) < 1:
            raise ValueError("predictor dimensions must be positive and include at least one hidden layer")
        _, dt, tau_m, tau_r, _ = _step_parameters(1, dt, tau_m, tau_r, 0.0)
        widths = (observation_width, *hidden_widths)
        layers = [DenseGLE.initialized(batch, inputs, outputs, activation="tanh", seed=seed + layer)
                  for layer, (inputs, outputs) in enumerate(zip(widths, widths[1:]))]
        output_width = actions * feature_width
        immediate = (dt,) * output_width
        layers.append(DenseGLE.initialized(batch, widths[-1], output_width, seed=seed + len(layers),
                                           tau_m=immediate, tau_r=immediate, activation="linear"))
        self._network = MultilayerGLE(layers, device=device)
        self._timing = dict(dt=dt, tau_m=tau_m, tau_r=tau_r)
        self._actions = actions
        self._feature_width = feature_width
        self._head = None

    @property
    def network(self):
        """The network supplying hidden activity, usable with ActorCritic's normal API."""
        return self._network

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
        result._head = None
        return result

    def encode(self, observations):
        """Advance once per supplied observation and return the last hidden layer's rates."""
        from . import _frozen_rates

        return _frozen_rates(self._network, observations, -2, **self._timing)

    def predict(self, hidden, *, actions=None):
        """Read selected successors from one hidden vector without stepping the network.

        The return order follows actions, or all actions in index order when omitted.
        Use the predictor's training method to update its cached readout.
        """
        width = self._network._layers[-1].inputs
        hidden = _matrix(hidden, 1, width, "hidden", borrow=True)
        chosen = range(self._actions) if actions is None else tuple(map(index, actions))
        if any(not 0 <= action < self._actions for action in chosen):
            raise ValueError("actions contains an index outside the predictor")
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
                           for row in range(action * self._feature_width, (action + 1) * self._feature_width))
                     for action in chosen)

    def action_features(self, hidden, actions):
        """Adapter for scoring the predictor's successor features with ActorCritic."""
        return self.predict(hidden, actions=actions)

    def train_blocks(self, observations, actions, next_features, *, block, eta, optimizer="adam",
                     matrix_precision="single", start=False):
        """Train one update per EVLE block on aligned transitions.

        Each step has a batch of current observations, executed action indices,
        and fixed features of the next observation. Use None for an action row
        with no successor target. Set start=True for a fresh batch of episodes.
        A row may be padded without targets after its episode ends. Start a new
        batch to replace episodes so their state cannot cross a boundary.
        """
        from . import _sequence_buffer

        first = self._network._layers[0]
        frames = _sequence_buffer(observations, first.batch, first.inputs, "observations")
        features = _sequence_buffer(next_features, first.batch, self._feature_width, "next_features")
        steps = len(frames) // (first.batch * first.inputs)
        if not steps or len(features) != steps * first.batch * self._feature_width:
            raise ValueError("observations and next_features must have the same positive number of steps")
        targets, count = self._targets(actions, features, steps, first.batch)
        block = index(block)
        if block < 1:
            raise ValueError("block expects a positive number of steps")
        if optimizer not in ("adam", "sgd"):
            raise ValueError("optimizer must be 'adam' or 'sgd'")
        if self._network.device == "cpu":
            if matrix_precision != "single":
                raise ValueError("CPU prediction training requires matrix_precision='single'")
            loss = _train_cpu(self._network, frames, targets, block, eta, optimizer, start, self._timing)
        else:
            loss = train_prediction(self._network, frames, targets, block=block, eta=eta, optimizer=optimizer,
                                    matrix_precision=matrix_precision, start=start, **self._timing)
        self._head = None
        return loss * (steps * first.batch * self._actions / count)

    def _targets(self, actions, features, steps, batch):
        width = self._feature_width
        targets = array("f", [float("nan")]) * (steps * batch * self._actions * width)
        action_frames = tuple(tuple(frame) for frame in actions)
        if len(action_frames) != steps or any(len(frame) != batch for frame in action_frames):
            raise ValueError("actions must have one batch of action indices per step")
        count = 0
        for step, step_actions in enumerate(action_frames):
            for row, action in enumerate(step_actions):
                if action is None:
                    continue
                action = index(action)
                if not 0 <= action < self._actions:
                    raise ValueError("actions contains an index outside the predictor")
                position = step * batch + row
                actual = features[position * width:(position + 1) * width]
                if not all(map(isfinite, actual)):
                    raise ValueError("observed successor features must be finite")
                start = (position * self._actions + action) * width
                targets[start:start + width] = actual
                count += 1
        if not count:
            raise ValueError("a training chunk must contain an observed successor")
        return targets, count


def _train_cpu(model, inputs, targets, block, eta, optimizer, start, timing):
    """Run the same masked block objective in the CPU extension."""
    from . import _cpu_backend, _record

    backend = _cpu_backend()
    if not hasattr(backend, "train_prediction_block"):
        raise RuntimeError("rebuild the CPU backend for predictive block training")
    _, dt, tau_m, tau_r, eta = _step_parameters(1, **timing, eta=eta)
    momentum, _, adam = _descent(optimizer, 0.0, False, None, None, model._adam_steps)
    model._start_moments(_wanted_moments(momentum, adam))
    if start:
        model.reset_state()
    states = model._validated_state()
    layers = [_record(layer, state) for layer, state in zip(model._layers, states)]
    models = model._models(dt)
    first, last = model._layers[0], model._layers[-1]
    input_stride, output_stride = first.batch * first.inputs, first.batch * last.outputs
    inputs, targets = memoryview(inputs), memoryview(targets)
    steps = len(inputs) // input_stride
    total = 0.0
    for start in range(0, steps, block):
        stop = min(start + block, steps)
        _, _, adam = _descent(optimizer, 0.0, False, None, None, model._adam_steps)
        loss = backend.train_prediction_block(
            layers, models, inputs[start * input_stride:stop * input_stride],
            targets[start * output_stride:stop * output_stride], first.batch, stop - start,
            dt, tau_m, tau_r, eta, momentum, adam,
        )
        if loss < 0.0:
            raise ValueError("state and sequence buffers must match the predictor dimensions")
        model._steps += stop - start
        model._adam_steps += int(adam["stepping"])
        total += loss * (stop - start)
    model._block_learner.continues = False
    return total / steps
