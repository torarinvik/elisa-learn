"""Learn finite distributions over the joint outcomes of executed actions."""

from __future__ import annotations

from array import array
from collections.abc import Iterable
from itertools import accumulate, zip_longest
from math import fsum, isfinite
from operator import index
from typing import NamedTuple, SupportsIndex

from .._gpu_training._prediction_replay import ReplayBatches, SuccessorReplay, keep_replay
from .._layers import _cpu_backend
from .._planning._contingent import ObservationOutcome
from ._successor import SuccessorPredictor


class SuccessorEvent(NamedTuple):
    """An observable successor together with its reward and episode boundary."""

    observation: tuple[float, ...]
    reward: float = 0.0
    terminal: bool = False


class EncodedOutcomes(NamedTuple):
    """Executed actions and events stored as compact indices for repeated training."""

    actions: memoryview
    events: memoryview
    action_events: tuple[tuple[SuccessorEvent, ...], ...]


def _stable_codes(value: memoryview, dimensions: int) -> memoryview:
    """A read-only view can still alias a writable array."""
    view = memoryview(value)
    if view.format != "I" or view.ndim != dimensions or not view.c_contiguous:
        raise ValueError("encoded transitions require contiguous uint32 buffers in the expected layout")
    if not view.nbytes:
        raise ValueError("encoded transitions require a nonempty event schema log")
    return view if type(view.obj) is bytes else memoryview(view.tobytes()).cast("I", view.shape)


class OutcomeReplay(NamedTuple):
    """A kept GPU history and the event schema that its targets represent."""

    replay: SuccessorReplay
    action_events: tuple[tuple[SuccessorEvent, ...], ...]

    @property
    def device_bytes(self) -> int:
        return self.replay.device_bytes


def _event(value: SuccessorEvent) -> SuccessorEvent:
    observation = tuple(map(float, value.observation))
    reward = float(value.reward)
    if not isfinite(reward) or not all(map(isfinite, observation)):
        raise ValueError("events require finite observations and rewards")
    return SuccessorEvent(observation, reward, bool(value.terminal))


def _probabilities(scores):
    # Euclidean projection onto the simplex is the feasible forecast closest
    # to the Brier-trained readout. Shift and bound the gaps before summing.
    if len(scores) == 1:
        return (1.0,)
    if len(scores) == 2:
        first = min(1.0, max(0.0, 0.5 + 0.5 * (scores[0] - scores[1])))
        return first, 1.0 - first
    greatest = max(scores)
    shifted = tuple(max(-1.0, score - greatest) for score in scores)
    total = 0.0
    threshold = -1.0
    for count, score in enumerate(sorted(shifted, reverse=True), 1):
        total += score
        updated = (total - 1.0) / count
        if score <= updated:
            break
        threshold = updated
    weights = tuple(max(0.0, score - threshold) for score in shifted)
    mass = fsum(weights)
    return tuple(weight / mass for weight in weights)


class OutcomeSuccessor:
    """Train EVLE on individual draws from finite action outcome sets.

    Each action has a set of possible events. An event includes its observed
    features, reward, and terminal flag, so correlated consequences are
    never split into independent marginal predictions.
    """

    def __init__(self, predictor: SuccessorPredictor, action_events: Iterable[Iterable[SuccessorEvent]]) -> None:
        events = tuple(tuple(map(_event, offered)) for offered in action_events)
        if len(events) != predictor._actions or any(not offered or len(set(offered)) != len(offered) for offered in events):
            raise ValueError("supply a nonempty set of distinct events for every action")
        catalog = tuple(dict.fromkeys(event for offered in events for event in offered))
        if len(catalog) != predictor._feature_width:
            raise ValueError("the predictor feature width must equal the number of distinct events")
        positions = {event: position for position, event in enumerate(catalog)}
        self._predictor = predictor
        self._events = events
        self._columns = tuple(tuple(positions[event] for event in offered) for offered in events)
        self._offsets = array("Q", accumulate(map(len, self._columns), initial=0))
        self._allowed = array("I", (column + 1 for offered in self._columns for column in sorted(offered)))
        self._observed = tuple({event: positions[event] for event in offered} for offered in events)
        self._positions = positions

    @classmethod
    def from_widths(cls, batch: SupportsIndex, observation_width: SupportsIndex, hidden_widths: Iterable[SupportsIndex],
                    action_events: Iterable[Iterable[SuccessorEvent]], *, dt: float, tau_m: float, tau_r: float,
                    device: str = "cpu", seed: SupportsIndex = 0,
                    action_descriptors: Iterable[Iterable[float]] | None = None) -> OutcomeSuccessor:
        """Build a predictor with one feature for each distinct event."""
        events = tuple(tuple(map(_event, offered)) for offered in action_events)
        count = len({event for offered in events for event in offered})
        predictor = SuccessorPredictor(batch, observation_width, hidden_widths, len(events), count,
                                       dt=dt, tau_m=tau_m, tau_r=tau_r, device=device, seed=index(seed),
                                       action_descriptors=action_descriptors)
        return cls(predictor, events)

    @property
    def predictor(self) -> SuccessorPredictor:
        """The underlying EVLE predictor, including its live activity and parameters."""
        return self._predictor

    @property
    def max_outcomes(self) -> int:
        """A suitable outcome limit for a contingent planner using this model."""
        return max(map(len, self._events))

    @property
    def action_events(self) -> tuple[tuple[SuccessorEvent, ...], ...]:
        """The ordered event schema. Keep it alongside the predictor weights."""
        return self._events

    def with_batch(self, batch: SupportsIndex, *, device: str | None = None) -> OutcomeSuccessor:
        """Copy the learned representation to a different batch or backend."""
        return OutcomeSuccessor(self._predictor.with_batch(batch, device=device), self._events)

    def encode(self, actions: Iterable[Iterable[SupportsIndex | None]],
               events: Iterable[Iterable[SuccessorEvent | None]], *, example_major: bool = False) -> EncodedOutcomes:
        """Index step-major training rows or example-major replay histories once."""
        batch = None if example_major else self._predictor.network._layers[0].batch
        executed, codes, rows = self._encode(actions, events, batch)
        if example_major and not rows:
            raise ValueError("replay needs at least one example")
        shape = (len(executed) // rows, rows) if example_major else None

        def freeze(values):
            data = memoryview(values.tobytes())
            return data.cast("I", shape) if shape else data.cast("I")

        return EncodedOutcomes(freeze(executed), freeze(codes), self._events)

    def _transitions(self, actions, events, batch=None):
        if type(actions) is not EncodedOutcomes:
            return self._encode(actions, events, batch)
        if events is not None or (actions.action_events is not self._events
                                  and actions.action_events != self._events):
            raise ValueError("encoded transitions carry their own events and must match the event schema")
        dimensions = 2 if batch is None else 1
        executed = _stable_codes(actions.actions, dimensions)
        codes = _stable_codes(actions.events, dimensions)
        if executed.shape != codes.shape:
            raise ValueError("encoded actions and events must have the same shape for the event schema")
        if batch is None:
            batch = executed.shape[1]
            executed = executed.cast("B").cast("I")
            codes = codes.cast("B").cast("I")
        if not _cpu_backend().valid_outcomes(executed, codes, self._offsets, self._allowed):
            raise ValueError("encoded transitions violate the action event schema")
        return executed, codes, batch

    def train_blocks(self, observations, actions: Iterable[Iterable[SupportsIndex | None]] | EncodedOutcomes,
                     events: Iterable[Iterable[SuccessorEvent | None]] | None = None, *, block: SupportsIndex,
                     eta: float, optimizer: str = "adam", matrix_precision: str = "single", start: bool = False,
                     checkpoint_steps: SupportsIndex | None = None, temporal_credit: str = "reverse",
                     reset_each_block: bool = False, passes: SupportsIndex = 1) -> float:
        """Fit outcomes from executed transitions in step-major order."""
        executed, codes, _ = self._transitions(actions, events, self._predictor.network._layers[0].batch)
        options = dict(block=block, eta=eta, optimizer=optimizer, matrix_precision=matrix_precision, start=start,
                       checkpoint_steps=checkpoint_steps, temporal_credit=temporal_credit,
                       reset_each_block=reset_each_block, passes=passes)
        if self._predictor.network.device == "cpu":
            return self._predictor._train_blocks(observations, executed, (), codes, **options)
        executed, targets = self._device_inputs(executed, codes, self._predictor.network._layers[0].batch)
        return self._predictor.train_blocks(observations, executed, targets, encoded_actions=True, **options)

    def _device_inputs(self, actions, events, rows):
        """Expand compact transitions in host Elisa before device target packing."""
        if not actions or len(actions) % rows or len(actions) != len(events):
            raise ValueError("actions and events must align with the batch or history shape")
        width = len(self._positions)
        features = memoryview(bytearray(4 * len(actions) * width)).cast("f")
        if not _cpu_backend().expand_outcomes(actions, events, len(self._events), features):
            raise ValueError("action and event indices must match the predictor's event schema")
        shape = len(actions) // rows, rows
        return (memoryview(actions).cast("B").cast("I", shape),
                features.cast("B").cast("f", (*shape, width)))

    def keep_replay(self, observations, actions: Iterable[Iterable[SupportsIndex | None]] | EncodedOutcomes,
                    events: Iterable[Iterable[SuccessorEvent | None]] | None = None) -> OutcomeReplay:
        """Upload equal-length example-major histories of executed actions and events."""
        executed, codes, steps = self._transitions(actions, events)
        if not steps:
            raise ValueError("replay needs at least one example")
        shape = (len(executed) // steps, steps)
        grouped = memoryview(executed).cast("B").cast("I", shape)
        replay = keep_replay(self._predictor, observations, grouped, None, encoded_actions=True, events=codes)
        return OutcomeReplay(replay, self._events)

    def replay_batches(self, replay: OutcomeReplay, batches: Iterable[Iterable[SupportsIndex]]) -> ReplayBatches:
        """Check replay batches once, so repeated training on them does no per-example Python work."""
        if replay.action_events != self._events:
            raise ValueError("replay must match the predictor's ordered event schema")
        return self._predictor.replay_batches(replay.replay, batches)

    def train_replay(self, replay: OutcomeReplay, batches: Iterable[Iterable[SupportsIndex]] | ReplayBatches, *,
                     eta: float, optimizer: str = "adam", matrix_precision: str = "single",
                     max_batches: SupportsIndex | None = None) -> tuple[float, ...]:
        """Train indexed replay batches using the history's original event schema."""
        if replay.action_events != self._events:
            raise ValueError("replay must match the predictor's ordered event schema")
        return self._predictor.train_replay(replay.replay, batches, eta=eta, optimizer=optimizer,
                                            matrix_precision=matrix_precision, max_batches=max_batches)

    def distribution(self, action: SupportsIndex, forecast: Iterable[float]) -> tuple[ObservationOutcome, ...]:
        """Decode one raw forecast into feasible joint outcomes for an action."""
        action = self._action(action)
        scores = tuple(map(float, forecast))
        if len(scores) != len(self._positions) or not all(map(isfinite, scores)):
            raise ValueError("forecast must supply one finite score per distinct event")
        probabilities = _probabilities(tuple(scores[column] for column in self._columns[action]))
        return tuple(ObservationOutcome(event.observation, mass, event.reward, event.terminal)
                     for event, mass in zip(self._events[action], probabilities) if mass > 0.0)

    def _action(self, action):
        action = index(action)
        if not 0 <= action < len(self._events):
            raise ValueError("action is outside the event schema")
        return action

    def _encode(self, actions, events, rows=None):
        executed, targets = array("I"), array("I")
        for action_row, event_row in zip_longest(actions, events):
            if action_row is None or event_row is None:
                raise ValueError("actions and events must have the same shape")
            chosen, wanted = tuple(action_row), tuple(event_row)
            rows = len(chosen) if rows is None else rows
            if rows < 1 or len(chosen) != rows or len(wanted) != rows:
                raise ValueError("actions and events must align with the batch or history shape")
            for action, event in zip(chosen, wanted):
                if action is None:
                    if event is not None:
                        raise ValueError("an event requires an executed action")
                    executed.append(0)
                    targets.append(0)
                else:
                    selected = self._action(action)
                    targets.append(self._target(selected, event) + 1)
                    executed.append(selected + 1)
        return executed, targets, rows

    def _target(self, action, event):
        if event is None:
            raise ValueError("an executed action requires an event")
        allowed = self._observed[action]
        try:
            column = allowed.get(event)
        except TypeError:
            column = None
        if column is None:
            column = allowed.get(_event(event))
        if column is None:
            raise ValueError("observed event is outside the action's event schema")
        return column
