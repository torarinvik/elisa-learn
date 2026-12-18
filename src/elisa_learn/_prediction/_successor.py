"""Action-conditioned successor prediction with the exact EVLE block reverse."""

from array import array
from math import isfinite
from operator import index

from .._arguments import _matrix, _step_parameters
from .._gpu_training._prediction import train_prediction
from .._gpu_training._prediction_replay import keep_replay, release_targets, replay_batches, target_buffer, train_replay
from .._layers import DenseGLE, _cpu_backend, _frozen_rates, _sequence_buffer
from .._network import MultilayerGLE
from ._indexed_training import _executed_actions, train_indexed


class SuccessorPredictor:
    """Predict fixed observation features for each discrete action.

    A linear readout of the last hidden layer has a row group per action.
    With action_descriptors, one linear readout group per descriptor
    coordinate and a shared intercept compose the successor instead.
    Both forms learn from the executed action through EVLE's block reverse.
    """

    def __init__(self, batch, observation_width, hidden_widths, actions, feature_width, *,
                 dt, tau_m, tau_r, seed=0, device="cpu", action_descriptors=None):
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
        self._catalog = array("f", (value for row in coefficients or () for value in row))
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
        result._catalog = self._catalog
        result._head = None
        return result

    def observe(self, observations):
        """Advance the predictor without allocating a hidden activity trajectory."""
        _frozen_rates(self._network, observations, None, **self._timing)

    def encode(self, observations):
        """Advance once per supplied observation and return the last hidden layer's rates."""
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
                     matrix_precision="single", start=False, checkpoint_steps=None, temporal_credit="reverse",
                     reset_each_block=False, passes=1, precision=None, encoded_actions=False):
        """Train one update per EVLE block on aligned transitions.

        Each step has a batch of current observations, executed action indices,
        and fixed features of the next observation. Use None for an action row
        with no successor target. Set start=True for a fresh batch of episodes.
        A row may be padded without targets after its episode ends. Start a new
        batch to replace episodes so their state cannot cross a boundary.
        On CPU, reset_each_block=True starts each block at rest so adjacent
        blocks can hold independent batches of equal-length episodes.
        On CPU and GPU, encoded_actions=True takes contiguous native uint32 codes
        shaped (steps, batch), with zero for missing and action index plus one otherwise.
        CPU passes repeat the ordered blocks in one call and return the
        mean loss over their observed targets.

        On CPU, checkpoint_steps limits the length of the rate tape while
        preserving every cross-checkpoint adjoint and the block's single update.
        Set temporal_credit="forward" on a shallow CPU predictor to compute
        the same derivative with a shared input sensitivity and no rate tape.

        precision weighs each feature's errors by how far to trust them, one
        number per feature, such as one over the variance of its noise. The
        loss returned stays the plain mean squared error. On a GPU it takes
        one block that starts at rest and a predictor without descriptors.
        """
        return self._train_blocks(observations, actions, next_features, None, block=block, eta=eta,
                                  optimizer=optimizer, matrix_precision=matrix_precision, start=start,
                                  checkpoint_steps=checkpoint_steps, temporal_credit=temporal_credit,
                                  reset_each_block=reset_each_block, passes=passes, precision=precision,
                                  encoded_actions=encoded_actions)

    def _train_blocks(self, observations, actions, next_features, events, *, block, eta, optimizer,
                      matrix_precision, start, checkpoint_steps, temporal_credit, reset_each_block, passes,
                      precision=None, encoded_actions=False, event_schema=None):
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
        features = (array("f") if events is not None else
                    _sequence_buffer(next_features, first.batch, self._feature_width, "next_features"))
        steps = len(frames) // (first.batch * first.inputs)
        if not steps or (len(events) != steps * first.batch if events is not None
                         else len(features) != steps * first.batch * self._feature_width):
            raise ValueError("observations and targets must have the same positive number of steps")
        block = index(block)
        if block < 1:
            raise ValueError("block expects a positive number of steps")
        passes = index(passes)
        if passes < 1:
            raise ValueError("passes must be positive")
        precision = self._feature_precision(precision)
        if optimizer not in ("adam", "sgd"):
            raise ValueError("optimizer must be 'adam' or 'sgd'")
        if self._network.device == "cpu":
            if matrix_precision != "single":
                raise ValueError("CPU prediction training requires matrix_precision='single'")
            loss = train_indexed(self, frames, actions, features, events, block=block, eta=eta,
                                 optimizer=optimizer, start=start, checkpoint_steps=checkpoint_steps,
                                 forward=forward, reset_each_block=reset_each_block, passes=passes, precision=precision,
                                 encoded_actions=encoded_actions, event_schema=event_schema)
        else:
            if reset_each_block or passes != 1:
                raise ValueError("reset_each_block and multiple passes require CPU training; use kept replay on GPU")
            scratch = self.__dict__.pop("_replay_staging", None)
            targets, count = self._targets(actions, features, steps, first.batch, encoded_actions, scratch, events,
                                           event_schema=event_schema)
            if precision:
                loss = self._train_trusted(frames, targets, count, precision, steps, block, eta, optimizer,
                                           matrix_precision, start)
            else:
                loss = train_prediction(self._network, frames, targets, block=block, eta=eta, optimizer=optimizer,
                                        matrix_precision=matrix_precision, start=start, composed=self._coefficients is not None,
                                        features=self._feature_width, **self._timing)
                groups = self._actions if self._coefficients is None else 1
                loss *= (steps * first.batch * groups) / count
            release_targets(self, scratch, targets)
        self._head = None
        return loss

    def _feature_precision(self, precision):
        values = array("f", () if precision is None else precision)
        if precision is not None and (len(values) != self._feature_width
                                      or not all(isfinite(value) and value >= 0.0 for value in values)):
            raise ValueError("precision must give every feature a finite weight of at least zero")
        return values

    def _train_trusted(self, frames, targets, count, precision, steps, block, eta, optimizer, matrix_precision,
                       start):
        """On a GPU, aim each output at its rate plus its trusted share of the error."""
        if not start or steps > block or self._coefficients is not None:
            raise ValueError("precision on a GPU needs one block with start=True and no action_descriptors")
        layers = self._network._layers
        self._network.reset_state()
        shaped = memoryview(frames).cast("B").cast("f", (steps, layers[0].batch, layers[0].inputs))
        rates = memoryview(self._network.run_blocks(shaped, block=block, **self._timing)).cast("B").cast("f")
        squared = _cpu_backend().trust_targets(targets, rates, precision)
        train_prediction(self._network, frames, targets, block=block, eta=eta, optimizer=optimizer,
                         matrix_precision=matrix_precision, start=True, features=self._feature_width, **self._timing)
        self._head = None
        return squared / (self._feature_width * count)

    def keep_replay(self, observations, actions, next_features, *, encoded_actions=False):
        """Upload equal-length logged histories as compact GPU replay examples.

        With encoded_actions=True, supply a contiguous uint32 (examples, steps)
        buffer with zero for a missing action and action index plus one otherwise.
        """
        return keep_replay(self, observations, actions, next_features, encoded_actions=encoded_actions)

    def replay_batches(self, replay, batches):
        """Check replay batches once against a kept history, so training on them repeats no per-example work."""
        return replay_batches(self, replay, batches)

    def train_replay(self, replay, batches, *, eta, optimizer="adam", matrix_precision="single", max_batches=None):
        """Replay indexed GPU histories, with one update per batch and a loss per batch."""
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

    def _targets(self, actions, features, steps, batch, encoded_actions=False, scratch=None, events=None, *,
                 event_schema=None):
        """Write the final device layout directly, including any basis coefficients."""
        if events is None:
            codes = _executed_actions(actions, steps, batch, self._actions, encoded_actions=encoded_actions)
        elif len(actions) != len(events):
            raise ValueError("actions and events must have the same shape")
        stride = (self._feature_width * self._actions if self._coefficients is None
                  else self._feature_width + len(self._coefficients[0]))
        length = steps * batch * stride
        backend = _cpu_backend()
        try:
            if events is None and (scratch is None or len(scratch) < length):
                result = []
                count = backend.fresh_prediction_targets(codes, features, self._actions, self._catalog, length, result)
                return memoryview(result[0]).cast("f"), count
            targets = target_buffer(length, scratch)
            if events is None:
                count = backend.expand_prediction_targets(codes, features, self._actions, self._catalog, targets)
            elif event_schema is None:
                count = backend.prediction_event_codes(actions, events, self._actions, self._catalog,
                                                        self._feature_width, targets)
            else:
                count = backend.schema_prediction_event_codes(actions, events, self._actions, self._catalog,
                                                               self._feature_width, *event_schema, targets)
        except backend.ReplayTargetError as error:
            messages = {
                "Action": "actions contains an index outside the predictor",
                "Feature": "observed successor features must be finite",
                "Empty": "a training chunk must contain an observed successor",
                "Shape": "targets must match the predictor dimensions",
                "Schema": "observed event is outside the action's event schema",
            }
            raise ValueError(messages[error.variant]) from error
        return targets, count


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
