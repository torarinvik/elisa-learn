"""Histories that a GPU keeps for a predictor to learn from again and again, as handles of the library's."""

from __future__ import annotations

from array import array
from ctypes import byref
from operator import index
from typing import TYPE_CHECKING, Any, Final, SupportsIndex
from weakref import ref

from .._gpu_training._block_calls import watched
from .._gpu_training._blocks import _check_learns_blocks
from .._gpu_training._examples import _examples_of, _numbers
from .._handles import done
from .._library_binding import flag
from .._library_calls import lend, quick, sizing, whole
from ..networks._block_learner import _device
from ._device_training import _CANCELLED, _DIVERGED, _NO_SUCH, _NONFINITE, _SHAPE, _UNOBSERVED, _Plan, rule_there, way_there
from ._indexed_training import _executed_actions

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .._library_binding import Cancellation
    from .._types import Actions, Batches, Codes, Device, EventSchema, Examples, Floats, MatrixPrecision
    from ._learning_rules import LearningRule
    from ._successor import SuccessorPredictor

_SETTING = 11
_REFUSALS: Final = {_SHAPE: "replay targets must align with the observed histories and match the predictor dimensions",
                    _NONFINITE: "observed successor features must be finite",
                    _SETTING: "predictive replay exceeds the GPU indexing limit",
                    _UNOBSERVED: "predictive replay must contain an observed successor"}
_UNOBSERVED_BATCH: Final = "each replay batch must contain an observed successor"


class SuccessorReplay:
    """Device-resident episodes, made by SuccessorPredictor.keep_replay().

    Shape is (examples, steps, observation width, successor feature width).
    The device's memory belongs to this object and not to the predictor.
    """

    shape: tuple[int, int, int, int]
    _number = 0

    def __init__(self, device: Device, shape: tuple[int, int, int, int], actions: int,
                 catalog: Sequence[Sequence[float]] | None, number: int) -> None:
        self.device, self.shape = device, shape
        self._actions, self._catalog = actions, catalog
        self._release, self._number = quick("device_replay_release"), number

    def __len__(self) -> int:
        return self.shape[0]

    def __del__(self) -> None:
        if self._number:
            self._release(whole(self._number))

    @property
    def device_bytes(self) -> int:
        """Bytes of the packed observations and compact target data."""
        return sizing("device_replay_bytes")(whole(self._number))


class ReplayBatches:
    """Replay batches checked against one kept history, made by SuccessorPredictor.replay_batches().

    They hold neither the history nor a network alive.
    """

    def __init__(self, replay: SuccessorReplay, batch: int, numbers: array[int]) -> None:
        self._replay, self._batch, self._numbers = ref(replay), batch, numbers

    def __len__(self) -> int:
        return len(self._numbers) // self._batch


def replay_batches(predictor: SuccessorPredictor, replay: SuccessorReplay, batches: Batches) -> ReplayBatches:
    """What `SuccessorPredictor.replay_batches` does."""
    _check_replay(replay)
    batch = predictor.network._layers[0].batch
    numbers = _numbers(batches, len(replay), batch)
    status = quick("device_replay_check")(whole(replay._number), *lend(numbers), whole(batch))
    if status == _UNOBSERVED:
        raise ValueError(_UNOBSERVED_BATCH)
    done(status)
    return ReplayBatches(replay, batch, numbers)


def _check_replay(replay: SuccessorReplay) -> None:
    if not isinstance(replay, SuccessorReplay):
        raise TypeError("replay must be the SuccessorReplay returned by keep_replay()")


def keep_replay(predictor: SuccessorPredictor, observations: Examples, actions: Actions, next_features: Examples | None,
                *, encoded_actions: bool = False, events: Codes | None = None, event_steps: int | None = None,
                event_schema: EventSchema | None = None) -> SuccessorReplay:
    """What `SuccessorPredictor.keep_replay` does, or for events, `OutcomeSuccessor.keep_replay`."""
    network = predictor.network
    gpu = _check_learns_blocks(network._gpu)
    inputs, width = network._layers[0].inputs, predictor._feature_width
    # Converting the actions may run a caller's code, so the histories are copied before.
    frames, (count, steps) = _examples_of(observations, inputs, "observations", immutable_snapshot=True)
    features: Floats = array("f")
    if events is None:
        assert next_features is not None  # a caller gives them or events
        features, shape = _examples_of(next_features, width, "next_features", immutable_snapshot=True)
        if shape != (count, steps):
            raise ValueError("observations and next_features must hold the same examples and steps")
        actions = _executed_actions(actions, count, steps, predictor._actions, encoded_actions=encoded_actions,
                                    shape_error="actions must hold one executed action or None per example and step")
    elif steps != event_steps:
        raise ValueError("observations and events must hold the same examples and steps")
    codes: Any = actions  # which codes are now
    offsets, allowed = event_schema or (array("Q"), array("I"))
    plan = _Plan(features=width, actions=predictor._actions, block=steps)
    number = array("Q", (0,))
    with gpu._lock:
        status = quick("device_replay_keep")(whole(_device(network.device)), byref(plan), *lend(frames), *lend(codes), *lend(features),
                                             *lend(events or array("I")), *lend(offsets), *lend(allowed), *lend(predictor._catalog),
                                             *lend(number), *lend(gpu._message))
    if status == _NO_SUCH:
        raise ValueError("actions contains an index outside the predictor" if events is None else
                         "observed event is outside the action's event schema")
    if status in _REFUSALS:
        raise ValueError(_REFUSALS[status])
    gpu.refused(status)
    return SuccessorReplay(network.device, (count, steps, inputs, width), predictor._actions, predictor._coefficients, number[0])


def train_replay(predictor: SuccessorPredictor, replay: SuccessorReplay, batches: Batches | ReplayBatches, eta: float,
                 rule: LearningRule, matrix_precision: MatrixPrecision, max_batches: SupportsIndex | None) -> tuple[float, ...]:
    """What `SuccessorPredictor.train_replay` does."""
    _check_replay(replay)
    network, steps = predictor.network, replay.shape[1]
    batch = network._layers[0].batch
    if (replay.device != network.device or replay.shape[2:] != (network._layers[0].inputs, predictor._feature_width)
            or replay._actions != predictor._actions or replay._catalog != predictor._coefficients):
        raise ValueError("replay must match the predictor's device, observation width, action catalog and features")
    if not isinstance(batches, ReplayBatches):
        batches = replay_batches(predictor, replay, batches)
    elif batches._replay() is not replay or batches._batch != batch:
        raise ValueError("replay batches must be checked against this replay and the predictor's batch")
    most = 0 if max_batches is None else index(max_batches)
    if max_batches is not None and most < 1:
        raise ValueError("max_batches must be positive")
    gpu = _check_learns_blocks(network._gpu)
    way = way_there(steps, predictor._timing["dt"], matrix_precision, most)
    own = rule_there(predictor, eta, rule)
    losses = array("d", bytes(8 * len(batches)))

    def taken(cancelled: Cancellation | None) -> int:
        with gpu._lock:
            return quick("device_replay_train")(whole(gpu._copy_number), byref(own), byref(way), whole(replay._number),
                                                *lend(batches._numbers), *lend(losses), *lend(gpu._message), flag(cancelled))

    status = watched(gpu, steps * len(batches), len(batches) == 1, taken)
    gpu.settled_passes, gpu._holds_blocks = gpu._report().passes, gpu._holds_blocks or status == 0
    # A loss that is no longer finite says so itself.
    if status not in (0, _DIVERGED, _CANCELLED):
        gpu.refused(status)
    predictor._head = None
    return tuple(losses)
