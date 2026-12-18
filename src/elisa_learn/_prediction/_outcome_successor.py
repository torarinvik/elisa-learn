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
    # Keep identity only for fully normalized immutable schema values.
    if (type(value) is SuccessorEvent and type(value.observation) is tuple
            and all(type(x) is float for x in value.observation)
            and type(value.reward) is float and type(value.terminal) is bool):
        return value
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
        # Match the sorted code order in _allowed, retaining each action's own objects.
        self._offered = tuple(event for offered in events for event in sorted(offered, key=positions.__getitem__))
        self._codes = {event: position + 1 for event, position in positions.items()}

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

    def _transitions(self, actions, events, batch=None, *, validate=True):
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
        if validate:
            self._validate(executed, codes)
        return executed, codes, batch

    def _target_transitions(self, actions, events, batch=None):
        schema = (self._offsets, self._allowed) if type(actions) is EncodedOutcomes else None
        executed, codes, batch = self._transitions(actions, events, batch, validate=schema is None)
        return executed, codes, batch, schema

    def _validate(self, executed, codes):
        if not _cpu_backend().valid_outcomes(executed, codes, self._offsets, self._allowed):
            raise ValueError("observed event is outside the action's event schema")

    def train_blocks(self, observations, actions: Iterable[Iterable[SupportsIndex | None]] | EncodedOutcomes,
                     events: Iterable[Iterable[SuccessorEvent | None]] | None = None, *, block: SupportsIndex,
                     eta: float, optimizer: str = "adam", matrix_precision: str = "single", start: bool = False,
                     checkpoint_steps: SupportsIndex | None = None, temporal_credit: str = "reverse",
                     reset_each_block: bool = False, passes: SupportsIndex = 1) -> float:
        """Fit outcomes from executed transitions in step-major order."""
        network = self._predictor.network
        batch = network._layers[0].batch
        if network.device == "cpu":
            executed, codes, _ = self._transitions(actions, events, batch)
            schema = None
        else:
            executed, codes, _, schema = self._target_transitions(actions, events, batch)
        return self._predictor._train_blocks(
            observations, executed, (), codes, block=block, eta=eta, optimizer=optimizer,
            matrix_precision=matrix_precision, start=start, checkpoint_steps=checkpoint_steps,
            temporal_credit=temporal_credit, reset_each_block=reset_each_block, passes=passes, event_schema=schema)

    def keep_replay(self, observations, actions: Iterable[Iterable[SupportsIndex | None]] | EncodedOutcomes,
                    events: Iterable[Iterable[SuccessorEvent | None]] | None = None) -> OutcomeReplay:
        """Upload equal-length example-major histories of executed actions and events."""
        if self._predictor.network.device == "cpu":
            executed, codes, steps = self._transitions(actions, events)
            schema = None
        else:
            executed, codes, steps, schema = self._target_transitions(actions, events)
        if not steps:
            raise ValueError("replay needs at least one example")
        replay = keep_replay(self._predictor, observations, executed, None, events=codes, event_steps=steps,
                             event_schema=schema)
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
        if len(scores) != len(self._codes) or not all(map(isfinite, scores)):
            raise ValueError("forecast must supply one finite score per distinct event")
        probabilities = _probabilities(tuple(scores[column] for column in self._columns[action]))
        return tuple(ObservationOutcome(event.observation, mass, event.reward, event.terminal)
                     for event, mass in zip(self._events[action], probabilities) if mass > 0.0)

    def _action(self, action):
        action = index(action)
        if not 0 <= action < len(self._events):
            raise ValueError("action is outside the event schema")
        return action

    def _known_rows(self, actions, events, rows):
        if type(actions) is not list and type(actions) is not tuple:
            return None
        if type(events) is not list and type(events) is not tuple:
            return None
        if not actions or len(actions) != len(events):
            return None
        if rows is None:
            if (type(actions[0]) is not list and type(actions[0]) is not tuple) or not actions[0]:
                return None
            rows = len(actions[0])
        backend = _cpu_backend()
        # Borrow exact list items only on builds with the GIL.
        if not getattr(backend, "__elisa_stable_i64_rows__", False):
            return None
        size = len(actions) * rows
        executed = array("I", [0]) * size
        targets = array("I", [0]) * size
        try:
            matched = backend.known_outcomes(tuple(actions), tuple(events), self._offered, self._offsets,
                                             self._allowed, None, list, tuple, int, rows, executed, targets)
        except OverflowError as error:
            raise ValueError("action is outside the event schema") from error
        if not matched:
            return None
        # Each emitted code came from the matched action's schema range.
        return executed, targets, rows

    def _encode(self, actions, events, rows=None):
        known = self._known_rows(actions, events, rows)
        if known is not None:
            return known

        executed, targets = array("I"), array("I")
        codes = self._codes
        choices = len(self._events)
        for action_row, event_row in zip_longest(actions, events):
            if action_row is None or event_row is None:
                raise ValueError("actions and events must have the same shape")
            start = len(executed)
            # Freeze concrete rows before index conversions can mutate them.
            # Consume iterators incrementally as they can reuse a single item.
            if type(action_row) is list:
                action_row = tuple(action_row)
            if type(event_row) is list:
                event_row = tuple(event_row)
            for action, event in zip(action_row, event_row, strict=True):
                if action is None:
                    if event is not None:
                        raise ValueError("an event requires an executed action")
                    executed.append(0)
                    targets.append(0)
                    continue
                selected = index(action)
                if not 0 <= selected < choices:
                    raise ValueError("action is outside the event schema")
                if event is None:
                    raise ValueError("an executed action requires an event")
                try:
                    code = codes[event]
                except (KeyError, TypeError):
                    code = codes.get(_event(event))
                    if code is None:
                        raise ValueError("observed event is outside the action's event schema") from None
                targets.append(code)
                executed.append(selected + 1)
            size = len(executed) - start
            rows = size if rows is None else rows
            if rows < 1 or size != rows:
                raise ValueError("actions and events must align with the batch or history shape")
        if executed:
            self._validate(executed, targets)
        return executed, targets, rows
