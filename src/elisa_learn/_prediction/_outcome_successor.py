"""Learn finite distributions over the joint outcomes of executed actions."""

from __future__ import annotations

from array import array
from collections.abc import Iterable
from ctypes import Structure, addressof, byref, c_char, c_uint64, c_void_p
from itertools import chain, zip_longest
from operator import index
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple, SupportsIndex, Union

from .._callers import refuse_own
from .._gpu_training._prediction_replay import ReplayBatches, SuccessorReplay, keep_replay
from .._layers import _cpu_backend
from .._library_binding import explained
from .._library_calls import lend, quick
from .._planning._contingent import ObservationOutcome
from ._successor import SuccessorPredictor

if TYPE_CHECKING:
    from .._types import Batches, Codes, Device, EventSchema, Examples, MatrixPrecision, NetworkFrames, Optimizer

    Rows = Iterable[Iterable[Union[SupportsIndex, None]]]
    EventRows = Iterable[Iterable[Union["SuccessorEvent", None]]]

# What the library answers where an action leads to nothing or to one event twice, and where a number is not finite.
_OFFER, _NONFINITE, _UNKNOWN = 11, 2, 24
_INFINITE: Final = "events require finite observations and rewards"
# Stands for an action or event of a row that is shorter than the other.
_MISSING: Final[Any] = object()


class SuccessorEvent(NamedTuple):
    """An observable successor together with its reward and episode boundary."""

    observation: tuple[float, ...]
    reward: float = 0.0
    terminal: bool = False


class EncodedOutcomes(NamedTuple):
    """Executed actions and events stored as compact indices for repeated training."""

    actions: memoryview[int]
    events: memoryview[int]
    action_events: tuple[tuple[SuccessorEvent, ...], ...]


def _stable_codes(value: memoryview[int], dimensions: int) -> memoryview[int]:
    """A read-only view can still alias a writable array."""
    view = memoryview(value)
    if view.format != "I" or view.ndim != dimensions or not view.c_contiguous:
        raise ValueError("encoded transitions require contiguous uint32 buffers in the expected layout")
    if not view.nbytes:
        raise ValueError("encoded transitions require a nonempty event schema log")
    return view if type(view.obj) is bytes else memoryview(view.tobytes()).cast("I", view.shape or ())


class OutcomeReplay(NamedTuple):
    """A kept GPU history and the event schema that its targets represent."""

    replay: SuccessorReplay
    action_events: tuple[tuple[SuccessorEvent, ...], ...]

    @property
    def device_bytes(self) -> int:
        return self.replay.device_bytes


def _event(value: SuccessorEvent) -> SuccessorEvent:
    observation = tuple(map(float, value.observation))
    # Keep identity only for fully normalized immutable schema values.
    if (type(value) is SuccessorEvent and type(value.observation) is tuple
            and all(type(x) is float for x in value.observation)
            and type(value.reward) is float and type(value.terminal) is bool):
        return value
    return SuccessorEvent(observation, float(value.reward), bool(value.terminal))


class _Events(Structure):
    """`ElisaLearnEvents`."""

    _fields_ = [("observations", c_void_p), ("observation_length", c_uint64), ("widths", c_void_p), ("rewards", c_void_p),
                ("terminals", c_void_p), ("count", c_uint64)]


class _EventRows:
    """Events packed one after another, as the library takes them."""

    def __init__(self, events: Iterable[SuccessorEvent] = ()) -> None:
        self._observations, self._widths = array("d"), array("Q")
        self._rewards, self._terminals = array("d"), array("I")
        for event in events:
            self.add(*event)

    def add(self, observation: Iterable[float], reward: float = 0.0, terminal: bool = False) -> None:
        before = len(self._observations)
        self._observations.extend(observation)
        self._widths.append(len(self._observations) - before)
        self._rewards.append(reward)
        self._terminals.append(bool(terminal))

    def lent(self) -> _Events:
        """The rows where they lie, for one call."""
        seen, *others = (addressof(c_char.from_buffer(part)) if part else None
                         for part in (self._observations, self._widths, self._rewards, self._terminals))
        return _Events(seen, len(self._observations), *others, len(self._widths))


class _Schema:
    """What each action can lead to, as the library numbers it."""

    def __init__(self, events: tuple[tuple[SuccessorEvent, ...], ...]) -> None:
        self._events, self._offered = _EventRows(chain.from_iterable(events)), array("Q", map(len, events))
        count, distinct = sum(self._offered), array("Q", (0,))
        self.offsets = array("Q", bytes(8 * (len(events) + 1)))
        # Each action's events: by number from 0 as they were offered, and from 1 in ascending order.
        self.columns, self.allowed = array("I", bytes(4 * count)), array("I", bytes(4 * count))
        status = quick("outcomes_index")(byref(self._events.lent()), *lend(self._offered), *lend(self.offsets),
                                         *lend(self.columns), *lend(self.allowed), *lend(distinct))
        if status:
            raise ValueError({_OFFER: "supply a nonempty set of distinct events for every action",
                              _NONFINITE: _INFINITE}.get(status) or explained(status))
        self.distinct = distinct[0]

    def codes(self, executed: array[int], happened: _EventRows) -> array[int]:
        """The code of what followed each action, which are counted from 1 and 0 where there was none."""
        found = array("I", bytes(4 * len(executed)))
        status = quick("outcomes_encode")(byref(self._events.lent()), *lend(self._offered), *lend(executed),
                                          byref(happened.lent()), *lend(found))
        if status:
            raise ValueError({_UNKNOWN: "observed event is outside the action's event schema",
                              _NONFINITE: _INFINITE}.get(status) or explained(status))
        return found


def _plain(predictor: SuccessorPredictor) -> SuccessorPredictor:
    """The predictor, whose training on events is the library's own."""
    refuse_own(predictor, SuccessorPredictor, ("train_blocks", "keep_replay"),
               "events have a way of their own into the network, so do it in train_blocks() or keep_replay() of an OutcomeSuccessor")
    return predictor


class OutcomeSuccessor:
    """Train EVLE on individual draws from finite action outcome sets.

    Each action has a set of possible events. An event includes its observed
    features, reward, and terminal flag, so correlated consequences are
    never split into independent marginal predictions.
    """

    def __init__(self, predictor: SuccessorPredictor, action_events: Iterable[Iterable[SuccessorEvent]]) -> None:
        events = tuple(tuple(map(_event, offered)) for offered in action_events)
        schema = _Schema(events)
        if len(events) != predictor._actions:
            raise ValueError("supply a nonempty set of distinct events for every action")
        if schema.distinct != predictor._feature_width:
            raise ValueError("the predictor feature width must equal the number of distinct events")
        self._predictor = _plain(predictor)
        self._events = events
        self._schema, self._offsets, self._allowed = schema, schema.offsets, schema.allowed
        self._packed_columns = tuple(schema.columns[first:end] for first, end in zip(schema.offsets, schema.offsets[1:]))
        # Match the sorted code order in _allowed, retaining each action's own objects.
        self._offered = tuple(offered[place] for offered, columns in zip(events, self._packed_columns)
                              for place in sorted(range(len(offered)), key=columns.__getitem__))

    @classmethod
    def from_widths(cls, batch: SupportsIndex, observation_width: SupportsIndex, hidden_widths: Iterable[SupportsIndex],
                    action_events: Iterable[Iterable[SuccessorEvent]], *, dt: float, tau_m: float, tau_r: float,
                    device: Device = "cpu", seed: SupportsIndex = 0,
                    action_descriptors: Iterable[Iterable[float]] | None = None) -> OutcomeSuccessor:
        """Build a predictor with one feature for each distinct event."""
        events = tuple(tuple(map(_event, offered)) for offered in action_events)
        count = _Schema(events).distinct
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

    def with_batch(self, batch: SupportsIndex, *, device: Device | None = None) -> OutcomeSuccessor:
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

        def freeze(values: array[int]) -> memoryview[int]:
            data = memoryview(values.tobytes())
            return data.cast("I", shape) if shape else data.cast("I")

        return EncodedOutcomes(freeze(executed), freeze(codes), self._events)

    def _transitions(self, actions: Rows | EncodedOutcomes, events: EventRows | None, batch: int | None = None, *,
                     validate: bool = True) -> tuple[Codes, Codes, int]:
        if type(actions) is not EncodedOutcomes:
            return self._encode(actions, events, batch)  # type: ignore[arg-type]  # rows, not yet encoded
        if events is not None or (actions.action_events is not self._events
                                  and actions.action_events != self._events):
            raise ValueError("encoded transitions carry their own events and must match the event schema")
        dimensions = 2 if batch is None else 1
        executed = _stable_codes(actions.actions, dimensions)
        codes = _stable_codes(actions.events, dimensions)
        if executed.shape != codes.shape:
            raise ValueError("encoded actions and events must have the same shape for the event schema")
        if batch is None:
            batch = executed.shape[1]  # type: ignore[index]  # it has two dimensions, as checked above
            executed = executed.cast("B").cast("I")
            codes = codes.cast("B").cast("I")
        if validate:
            self._validate(executed, codes)
        return executed, codes, batch

    def _target_transitions(self, actions: Rows | EncodedOutcomes, events: EventRows | None,
                            batch: int | None = None) -> tuple[Codes, Codes, int, EventSchema | None]:
        schema = (self._offsets, self._allowed) if type(actions) is EncodedOutcomes else None
        executed, codes, batch = self._transitions(actions, events, batch, validate=schema is None)
        return executed, codes, batch, schema

    def _validate(self, executed: Codes, codes: Codes) -> None:
        if not _cpu_backend().valid_outcomes(executed, codes, self._offsets, self._allowed):
            raise ValueError("observed event is outside the action's event schema")

    def train_blocks(self, observations: NetworkFrames, actions: Rows | EncodedOutcomes,
                     events: EventRows | None = None, *, block: SupportsIndex, eta: float,
                     optimizer: Optimizer = "adam", matrix_precision: MatrixPrecision = "single", start: bool = False,
                     checkpoint_steps: SupportsIndex | None = None,
                     temporal_credit: Literal["reverse", "forward"] = "reverse", reset_each_block: bool = False,
                     passes: SupportsIndex = 1) -> float:
        """Fit outcomes from executed transitions in step-major order."""
        batch = self._predictor.network._layers[0].batch
        executed, codes, _, schema = self._target_transitions(actions, events, batch)
        return self._predictor._train_blocks(
            observations, executed, (), codes, block=block, eta=eta, optimizer=optimizer,
            matrix_precision=matrix_precision, start=start, checkpoint_steps=checkpoint_steps,
            temporal_credit=temporal_credit, reset_each_block=reset_each_block, passes=passes, event_schema=schema)

    def keep_replay(self, observations: Examples, actions: Rows | EncodedOutcomes,
                    events: EventRows | None = None) -> OutcomeReplay:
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

    def replay_batches(self, replay: OutcomeReplay, batches: Batches) -> ReplayBatches:
        """Check replay batches once, so repeated training on them does no per-example Python work."""
        if replay.action_events != self._events:
            raise ValueError("replay must match the predictor's ordered event schema")
        return self._predictor.replay_batches(replay.replay, batches)

    def train_replay(self, replay: OutcomeReplay, batches: Batches | ReplayBatches, *, eta: float,
                     optimizer: Optimizer = "adam", matrix_precision: MatrixPrecision = "single",
                     max_batches: SupportsIndex | None = None) -> tuple[float, ...]:
        """Train indexed replay batches using the history's original event schema."""
        if replay.action_events != self._events:
            raise ValueError("replay must match the predictor's ordered event schema")
        return self._predictor.train_replay(replay.replay, batches, eta=eta, optimizer=optimizer,
                                            matrix_precision=matrix_precision, max_batches=max_batches)

    def distribution(self, action: SupportsIndex, forecast: Iterable[float]) -> tuple[ObservationOutcome, ...]:
        """Decode one raw forecast into feasible joint outcomes for an action."""
        action = self._action(action)
        scores = array("d", forecast)
        columns = self._packed_columns[action]
        chances = array("d", bytes(8 * len(columns)))
        if len(scores) != self._schema.distinct or _cpu_backend().successor_chances(scores, columns, chances):
            raise ValueError("forecast must supply one finite score per distinct event")
        return tuple(ObservationOutcome(event.observation, mass, event.reward, event.terminal)
                     for event, mass in zip(self._events[action], chances) if mass > 0.0)

    def _action(self, action: SupportsIndex) -> int:
        action = index(action)
        if not 0 <= action < len(self._events):
            raise ValueError("action is outside the event schema")
        return action

    def _known_rows(self, actions: Rows, events: EventRows | None,
                    rows: int | None) -> tuple[array[int], array[int], int] | None:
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

    def _encode(self, actions: Rows, events: EventRows | None,
                rows: int | None = None) -> tuple[array[int], array[int], int]:
        known = self._known_rows(actions, events, rows)
        if known is not None:
            return known

        executed, happened = array("I"), _EventRows()
        choices = len(self._events)
        given: tuple[Any, Any] = actions, events
        for action_row, event_row in zip_longest(*given):
            if action_row is None or event_row is None:
                raise ValueError("actions and events must have the same shape")
            start = len(executed)
            # Freeze concrete rows before index conversions can mutate them.
            # Consume iterators incrementally as they can reuse a single item.
            if type(action_row) is list:
                action_row = tuple(action_row)
            if type(event_row) is list:
                event_row = tuple(event_row)
            for action, event in zip_longest(action_row, event_row, fillvalue=_MISSING):
                if action is _MISSING or event is _MISSING:
                    raise ValueError("actions and events must have the same shape")
                if action is None:
                    if event is not None:
                        raise ValueError("an event requires an executed action")
                    executed.append(0)
                    happened.add(())
                    continue
                selected = index(action)
                if not 0 <= selected < choices:
                    raise ValueError("action is outside the event schema")
                if event is None:
                    raise ValueError("an executed action requires an event")
                happened.add(*(event if isinstance(event, tuple) else (event.observation, event.reward, event.terminal)))
                executed.append(selected + 1)
            size = len(executed) - start
            rows = size if rows is None else rows
            if rows < 1 or size != rows:
                raise ValueError("actions and events must align with the batch or history shape")
        return executed, self._schema.codes(executed, happened), rows  # type: ignore[return-value]  # None for no rows at all, which its callers refuse
