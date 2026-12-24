"""Action-conditioned successor prediction with the exact EVLE block reverse."""

from __future__ import annotations

from array import array
from math import isfinite
from operator import index
from struct import iter_unpack
from typing import TYPE_CHECKING, Literal, SupportsIndex

from .._arguments import _matrix, _step_parameters
from .._gpu_training._prediction import train_prediction
from .._gpu_training._prediction_replay import keep_replay, release_targets, replay_batches, target_buffer, train_replay
from .._layers import DenseGLE, _cpu_backend, _frozen_rates, _sequence_buffer
from .._network import MultilayerGLE
from ._indexed_training import _executed_actions, train_indexed
from ._learning_rules import LearningRules
from ._successor_files import loaded, save, take_over

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from typing_extensions import Self

    from .._gpu_training._prediction_replay import ReplayBatches, SuccessorReplay
    from .._types import (Actions, Batches, Codes, Device, Dynamics, EventSchema, Examples, FilePath, Floats, Matrix,
                          MatrixPrecision, NetworkFrames, Optimizer)

# The library's status for an action there is none of.
_NO_ACTION = 24


class SuccessorPredictor:
    """Predict fixed observation features for each discrete action.

    A linear readout of the last hidden layer has a row group per action.
    With action_descriptors, one linear readout group per descriptor
    coordinate and a shared intercept compose the successor instead.
    Both forms learn from the executed action through EVLE's block reverse.
    """

    # The rate of the last training call with its step in FP32, for the next one.
    _stepped: tuple[float, tuple[float, ...]]

    def __init__(self, batch: SupportsIndex, observation_width: SupportsIndex, hidden_widths: Iterable[SupportsIndex],
                 actions: SupportsIndex, feature_width: SupportsIndex, *, dt: float, tau_m: float, tau_r: float,
                 seed: int = 0, device: Device = "cpu",
                 action_descriptors: Iterable[Iterable[float]] | None = None) -> None:
        batch, observation_width, actions, feature_width = map(index, (batch, observation_width, actions, feature_width))
        hidden = tuple(map(index, hidden_widths))
        if not hidden or min(batch, observation_width, actions, feature_width, *hidden) < 1:
            raise ValueError("predictor dimensions must be positive and include at least one hidden layer")
        _, dt, tau_m, tau_r, _ = _step_parameters(1, dt, tau_m, tau_r, 0.0)
        widths = (observation_width, *hidden)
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
        self._timing: Dynamics = {"dt": dt, "tau_m": tau_m, "tau_r": tau_r}
        self._rules = LearningRules()
        self._actions = actions
        self._feature_width = feature_width
        self._coefficients = coefficients
        self._catalog = array("f", (value for row in coefficients or () for value in row))
        self._wide_catalog = array("d", self._catalog)
        # The readout's weights and biases, once a forecast has asked for them.
        self._head: tuple[Floats, Floats] | None = None
        # Buffers that uploads leave for the next one.
        self._replay_staging: Floats
        self._replay_input_staging: list[bytearray | None]

    @property
    def network(self) -> MultilayerGLE:
        """The network supplying hidden activity, usable with ActorCritic's normal API."""
        return self._network

    @property
    def action_descriptors(self) -> tuple[tuple[float, ...], ...] | None:
        """The action catalog as finite FP32 tuples, or None for independent heads."""
        return None if self._coefficients is None else tuple(row[1:] for row in self._coefficients)

    def reset_state(self) -> None:
        """Start fresh trajectories for all batch rows."""
        self._network.reset_state()

    def with_batch(self, batch: SupportsIndex, *, device: Device | None = None) -> Self:
        """Copy the learned parameters to a new batch starting from rest, optionally on a different device."""
        result = object.__new__(type(self))
        result._network = self._network.with_batch(batch, device=device)
        result._timing = self._timing.copy()
        result._rules = self._rules.copy()
        result._actions = self._actions
        result._feature_width = self._feature_width
        result._coefficients = self._coefficients
        result._catalog = self._catalog
        result._wide_catalog = self._wide_catalog
        result._head = None
        return result

    def save(self, path: FilePath, *, optimizer: Optimizer | None = None) -> None:
        """Keep the predictor in a file, in the middle of its histories too. Elisa and C programs load it as well.

        The file says which optimizer such a program goes on learning by, and its settings: those of the training calls,
        or Adam with its default settings if there were none. Where calls used different optimizers, or the network
        took steps of Adam without the predictor, `optimizer` has to name one. Name it too after plain descent on
        `network` itself, which leaves no trace.
        """
        save(self, path, optimizer)

    @classmethod
    def load(cls, path: FilePath, *, device: Device = "cpu") -> Self:
        """The predictor that `save`, or a program in Elisa or C, wrote.

        Training calls name their optimizer anew. The one that the file names keeps the file's settings, such as Adam's
        decays; a GPU refuses to train with others than the default ones.
        """
        model, settings, learning = loaded(path)
        predictor = cls(**settings)
        take_over(predictor, model, learning)
        if device != "cpu":
            predictor._network = predictor._network.copy(device=device)
        return predictor

    def observe(self, observations: NetworkFrames) -> None:
        """Advance the predictor without allocating a hidden activity trajectory."""
        _frozen_rates(self._network, observations, None, **self._timing)

    def encode(self, observations: NetworkFrames) -> memoryview[float]:
        """Advance once per supplied observation and return the last hidden layer's rates."""
        return _frozen_rates(self._network, observations, -2, **self._timing)

    def predict(self, hidden: Matrix, *,
                actions: Iterable[SupportsIndex] | None = None) -> tuple[tuple[float, ...], ...]:
        """Read selected successors from one hidden vector without stepping the network.

        The return order follows actions, or all actions in index order when omitted.
        Use the predictor's training method to update its cached readout.
        """
        chosen = range(self._actions) if actions is None else tuple(map(index, actions))
        return self._readout(hidden, chosen, self._wide_catalog)

    def predict_descriptors(self, hidden: Matrix,
                            action_descriptors: Iterable[Iterable[float]]) -> tuple[tuple[float, ...], ...]:
        """Compose effects for descriptors, including ones outside the training catalog."""
        if self._coefficients is None:
            raise ValueError("predict_descriptors requires a predictor with action_descriptors")
        rows = _action_coefficients(action_descriptors, len(self._coefficients[0]) - 1)
        return self._readout(hidden, range(len(rows)), array("d", (value for row in rows for value in row)))

    def _effects_from_rates(self, rates: Sequence[float] | Floats, actions: Sequence[int],
                            catalog: array[float] | None = None) -> tuple[tuple[float, ...], ...]:
        """Read forecasts that the observation's forward pass already computed."""
        width = self._feature_width
        catalog = self._wide_catalog if catalog is None else catalog
        if not catalog:
            return tuple(tuple(rates[action * width:(action + 1) * width]) for action in actions)
        effects = array("d", bytes(8 * width * len(actions)))
        _read(_cpu_backend().successor_effects(rates, catalog, width, _menu(actions), effects))
        return tuple(iter_unpack(f"={width}d", effects))

    def _readout(self, hidden: Matrix, actions: Sequence[int], catalog: array[float]) -> tuple[tuple[float, ...], ...]:
        hidden = _matrix(hidden, 1, self._network._layers[-1].inputs, "hidden", borrow=True)
        if self._head is None:
            if self._network.device == "cpu":
                layer = self._network.layers[-1]
                self._head = layer.weights, layer.bias
            else:
                layer = self._network.state_dict()["layers"][-1]
                self._head = array("f", layer["weights"]), array("f", layer["bias"])
        width = self._feature_width
        effects = array("d", bytes(8 * width * len(actions)))
        _read(_cpu_backend().successor_read(*self._head, hidden, catalog, width, _menu(actions), effects))
        return tuple(iter_unpack(f"={width}d", effects))

    def action_features(self, hidden: Matrix, actions: Iterable[SupportsIndex]) -> tuple[tuple[float, ...], ...]:
        """Adapter for scoring the predictor's successor features with ActorCritic."""
        return self.predict(hidden, actions=actions)

    def train_blocks(self, observations: NetworkFrames, actions: Actions, next_features: NetworkFrames, *,
                     block: SupportsIndex, eta: float, optimizer: Optimizer = "adam",
                     matrix_precision: MatrixPrecision = "single", start: bool = False,
                     checkpoint_steps: SupportsIndex | None = None,
                     temporal_credit: Literal["reverse", "forward"] = "reverse", reset_each_block: bool = False,
                     passes: SupportsIndex = 1, precision: Iterable[float] | None = None,
                     encoded_actions: bool = False) -> float:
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

    def _train_blocks(self, observations: NetworkFrames, actions: Actions, next_features: NetworkFrames,
                      events: Codes | None, *, block: SupportsIndex, eta: float, optimizer: str,
                      matrix_precision: MatrixPrecision, start: bool, checkpoint_steps: SupportsIndex | None,
                      temporal_credit: str, reset_each_block: bool, passes: SupportsIndex,
                      precision: Iterable[float] | None = None, encoded_actions: bool = False,
                      event_schema: EventSchema | None = None) -> float:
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
        rule, before = self._rules.rule(optimizer), self._network._adam_steps
        if self._network.device == "cpu":
            if matrix_precision != "single":
                raise ValueError("CPU prediction training requires matrix_precision='single'")
            loss = train_indexed(self, frames, actions, features, events, block=block, eta=eta,
                                 rule=rule, start=start, checkpoint_steps=checkpoint_steps,
                                 forward=forward, reset_each_block=reset_each_block, passes=passes, precision=precision,
                                 encoded_actions=encoded_actions, event_schema=event_schema)
        else:
            if reset_each_block or passes != 1:
                raise ValueError("reset_each_block and multiple passes require CPU training; use kept replay on GPU")
            self._rules.check_device(optimizer)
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
        self._rules.learned(optimizer, before, self._network._adam_steps)
        self._head = None
        return loss

    def _feature_precision(self, precision: Iterable[float] | None) -> array[float]:
        values = array("f", () if precision is None else precision)
        if precision is not None and (len(values) != self._feature_width
                                      or not all(isfinite(value) and value >= 0.0 for value in values)):
            raise ValueError("precision must give every feature a finite weight of at least zero")
        return values

    def _train_trusted(self, frames: Floats, targets: Floats, count: int, precision: array[float],
                       steps: int, block: int, eta: float, optimizer: Optimizer, matrix_precision: MatrixPrecision,
                       start: bool) -> float:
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

    def keep_replay(self, observations: Examples, actions: Actions, next_features: Examples, *,
                    encoded_actions: bool = False) -> SuccessorReplay:
        """Upload equal-length logged histories as compact GPU replay examples.

        With encoded_actions=True, supply a contiguous uint32 (examples, steps)
        buffer with zero for a missing action and action index plus one otherwise.
        """
        return keep_replay(self, observations, actions, next_features, encoded_actions=encoded_actions)

    def replay_batches(self, replay: SuccessorReplay, batches: Batches) -> ReplayBatches:
        """Check replay batches once against a kept history, so training on them repeats no per-example work."""
        return replay_batches(self, replay, batches)

    def train_replay(self, replay: SuccessorReplay, batches: Batches | ReplayBatches, *, eta: float,
                     optimizer: Optimizer = "adam", matrix_precision: MatrixPrecision = "single",
                     max_batches: SupportsIndex | None = None) -> tuple[float, ...]:
        """Replay indexed GPU histories, with one update per batch and a loss per batch."""
        self._rules.check_device(optimizer)
        before = self._network._adam_steps
        losses = train_replay(self, replay, batches, eta, optimizer, matrix_precision, max_batches)
        self._rules.learned(optimizer, before, self._network._adam_steps)
        return losses

    def _check_forward_credit(self, checkpoint_steps: SupportsIndex | None) -> None:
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

    def _targets(self, actions: Actions, features: Floats, steps: int, batch: int, encoded_actions: bool = False,
                 scratch: Floats | None = None, events: Codes | None = None, *,
                 event_schema: EventSchema | None = None) -> tuple[Floats, int]:
        """Write the final device layout directly, including any basis coefficients."""
        if events is None:
            codes = _executed_actions(actions, steps, batch, self._actions, encoded_actions=encoded_actions)
        else:
            codes: Codes = actions  # type: ignore[assignment]  # codes come with codes
            if len(codes) != len(events):
                raise ValueError("actions and events must have the same shape")
        stride = (self._feature_width * self._actions if self._coefficients is None
                  else self._feature_width + len(self._coefficients[0]))
        length = steps * batch * stride
        backend = _cpu_backend()
        try:
            if events is None and (scratch is None or len(scratch) < length):
                result: list[bytearray] = []
                count = backend.fresh_prediction_targets(codes, features, self._actions, self._catalog, length, result)
                return memoryview(result[0]).cast("f"), count
            targets = target_buffer(length, scratch)
            if events is None:
                count = backend.expand_prediction_targets(codes, features, self._actions, self._catalog, targets)
            elif event_schema is None:
                count = backend.prediction_event_codes(codes, events, self._actions, self._catalog,
                                                        self._feature_width, targets)
            else:
                count = backend.schema_prediction_event_codes(codes, events, self._actions, self._catalog,
                                                               self._feature_width, *event_schema, targets)
        except backend.ReplayTargetError as error:
            messages = {
                "Action": "actions contains an index outside the predictor",
                "Feature": "observed successor features must be finite",
                "Empty": "a training chunk must contain an observed successor",
                "Shape": "targets must match the predictor dimensions",
                "Schema": "observed event is outside the action's event schema",
            }
            raise ValueError(messages[error.variant]) from error  # type: ignore[index]  # each refusal says which it is
        return targets, count


def _menu(actions: Iterable[int]) -> array[int]:
    try:
        return array("Q", actions)
    except OverflowError as error:
        raise ValueError("actions contains an index outside the predictor") from error


def _read(status: int) -> None:
    if status:
        raise ValueError("actions contains an index outside the predictor" if status == _NO_ACTION
                         else "activity and descriptors must match the predictor")


def _action_coefficients(descriptors: Iterable[Iterable[float]],
                         width: int | None = None) -> tuple[tuple[float, ...], ...]:
    """Prepare FP32 coefficients with a shared intercept at position zero."""
    rows = tuple(array("f", row) for row in descriptors)
    if width is None:
        width = len(rows[0]) if rows else 0
    if not width or any(len(row) != width for row in rows):
        raise ValueError("action_descriptors must contain vectors of the same positive width")
    if not all(all(map(isfinite, row)) for row in rows):
        raise ValueError("action_descriptors must contain finite FP32 values")
    return tuple((1.0, *row) for row in rows)
