"""GPU-resident history replay with compact action targets."""

from __future__ import annotations

from array import array
from operator import index
from typing import TYPE_CHECKING, Any, SupportsIndex, TypeVar
from weakref import proxy, ref

from .._arguments import _step_parameters
from .._descent import _ADAM_STEP_LIMIT, _descent, _wanted_moments
from .._layers import _cpu_backend
from ._blocks import _MASKED_TARGETS, _STEP, _check_learns_blocks, _credit_phases, _plan, _settings
from ._examples import _UINT_MAX, _examples_of, _Gathered, _numbers
from ._sequences import _device_call, _Schedule, _Time

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from weakref import ReferenceType

    from .._network import MultilayerGLE
    from .._prediction._successor import SuccessorPredictor
    from .._types import Actions, AdamRule, Batches, Codes, Device, EventSchema, Examples, Floats, MatrixPrecision
    from ._examples import DeviceExamples
    from ._gpu import DeviceFrames, GPUTraining
    from ._trainer import BlockPlan

    Made = TypeVar("Made")
    # A submission's first batch, its examples, their shares, and what it lends the device from call to call.
    Submission = tuple[int, _Gathered, array[float], dict[str, Any]]

# The dense values one submission may gather by default: 64 MiB of FP32 scratch.
_SCRATCH_VALUES = 2**24
_NO_DAMPING = array("f", [0.0])
_SCHEDULE = _Schedule()
_ZERO_SCALE = array("d", [0.0])
_NO_FEATURES = array("f")


class SuccessorReplay:
    """Device-resident episodes, made by SuccessorPredictor.keep_replay().

    Shape is (examples, steps, observation width, successor feature width).
    Kept buffers own their device memory independently of the predictor.
    """
    shape: tuple[int, int, int, int]

    def __init__(self, device: Device, shape: tuple[int, int, int, int], actions: int,
                 catalog: Sequence[Sequence[float]] | None, kept: tuple[DeviceFrames, DeviceFrames],
                 observed: array[int]) -> None:
        self.device, self.shape = device, shape
        self._actions, self._catalog = actions, catalog
        self._kept, self._observed = kept, observed
        self._checked: ReplayBatches | None = None
        self._schedule_buffers: dict[str, tuple[memoryview[int] | None, array[float]]] = {}
        features = shape[-1]
        self._signal_width = actions * features if catalog is None else features + len(catalog[0])
        self._sequence_coordinates = shape[1] * self._signal_width

    def __len__(self) -> int:
        return self.shape[0]

    @property
    def device_bytes(self) -> int:
        """Bytes of the packed observations and compact target data."""
        return 4 * sum(map(len, self._kept))


class _ScheduleStorage:
    """Return one bounded buffer pair when the last schedule sharing it dies."""

    __slots__ = ("history", "indices", "scales")

    def __init__(self, history: ReferenceType[SuccessorReplay], indices: memoryview[int] | None,
                 scales: array[float]) -> None:
        self.history, self.indices, self.scales = history, indices, scales

    def __del__(self) -> None:
        replay = self.history()
        if replay is not None:
            replay._schedule_buffers["spare"] = self.indices, self.scales


class ReplayBatches:
    """Replay batches checked once against one kept history, made by SuccessorPredictor.replay_batches().

    Training on them repeats no work for each example. They hold neither
    the history nor a network alive.
    """

    def __init__(self, replay: SuccessorReplay, batch: int, numbers: bytes | Iterable[int],
                 counts: Sequence[int] | None = None) -> None:
        # Direct callers may supply the old counts argument. Derive the
        # normalization from the history even when given a count hint.
        if type(numbers) is not bytes:
            numbers = bytearray(array("I", numbers))
        self._initialize(replay, batch, numbers, counts)

    def _initialize(self, replay: SuccessorReplay, batch: int, numbers: bytes | bytearray | memoryview[int],
                    counts: Sequence[int] | None = None) -> None:
        borrowed = isinstance(numbers, memoryview)
        numbers = memoryview(numbers)
        wide = borrowed and numbers.format == "Q"
        if not wide:
            numbers = numbers.cast("I")
        if batch < 1 or not numbers or len(numbers) % batch:
            raise ValueError("replay must contain whole batches")
        features = replay.shape[-1]
        coordinates = batch * replay._sequence_coordinates
        blocks = len(numbers) // batch
        snapshot, scales = replay._schedule_buffers.pop("spare", (None, None))
        if scales is None or len(scales) != blocks:
            scales = _ZERO_SCALE * blocks
        backend = _cpu_backend()
        if borrowed:
            if snapshot is None or len(snapshot) != len(numbers):
                snapshot = memoryview(bytearray(4 * len(numbers))).cast("I")
            if wide:
                try:
                    backend.snapshot_wide_replay(replay._observed, numbers, batch, coordinates, features, snapshot, scales)
                except backend.ReplayScheduleError as error:
                    if error.variant == "Example":
                        raise ValueError(f"batches must name examples from 0 to {len(replay) - 1}") from error
                    raise ValueError("each replay batch must contain an observed successor") from error
                valid = True
            else:
                valid = backend.snapshot_replay(replay._observed, numbers, batch, coordinates, features, snapshot, scales)
        else:
            valid = backend.replay_scales(replay._observed, numbers, batch, coordinates, features, scales)
        if not valid:
            if not backend.valid_examples(numbers, len(replay)):
                raise ValueError(f"batches must name examples from 0 to {len(replay) - 1}")
            raise ValueError("each replay batch must contain an observed successor")
        if counts is not None and (len(counts) != len(scales) or any(
                n <= 0 or coordinates / (n * features) != scale for n, scale in zip(counts, scales))):
            raise ValueError("observation counts must match the selected replay batches")
        self._replay, self._batch = ref(replay), batch
        self._numbers = numbers if snapshot is None or not borrowed else snapshot
        self._scales = scales
        self._shared: tuple[ReferenceType[MultilayerGLE], tuple[float, str], Any] | None = None
        # Only private snapshots compete with scales for spare space.
        remaining = 4 * _SCRATCH_VALUES - scales.itemsize * blocks
        if remaining >= 0:
            spare = snapshot if borrowed and snapshot is not None and snapshot.nbytes <= remaining else None
            self._storage = _ScheduleStorage(self._replay, spare, scales)
        else:
            self._storage = None
        self._gathered: dict[int, list[Submission]] | None = None

    def _call(self, model: MultilayerGLE, eta: float, matrix_precision: MatrixPrecision,
              make: Callable[[], Made]) -> Made:
        """The plan, timing and signal width of a call, made again only for another network, rate or precision."""
        shared = self._shared
        if shared is None or shared[0]() is not model or shared[1] != (eta, matrix_precision):
            shared = self._shared = ref(model), (eta, matrix_precision), make()
        return shared[2]

    def _chunks(self, limit: int) -> list[Submission]:
        """Each submission's first batch, gathered examples, shares and what it lends the device, when a
        submission holds `limit` batches."""
        limit = min(limit, len(self._scales))
        if self._gathered is None:
            self._gathered = {}
        chunks = self._gathered.get(limit)
        if chunks is None:
            # ctypes needs a writable address. Only immutable snapshots need
            # a separate buffer, shared by every partition of this schedule.
            if self._numbers.readonly:
                self._numbers = memoryview(bytearray(self._numbers)).cast("I")
            batch, numbers = self._batch, self._numbers
            history: DeviceExamples = proxy(self._replay())  # type: ignore[assignment]  # which has what a gather reads

            def submission(start: int) -> _Gathered:
                return _Gathered(history, numbers[start * batch:(start + limit) * batch], batch, self._storage)

            chunks = self._gathered[limit] = [
                (start, submission(start),
                 array("f", [1.0]) * min(limit, len(self._scales) - start), {})
                for start in range(0, len(self._scales), limit)]
        return chunks

    def __len__(self) -> int:
        return len(self._scales)


def replay_batches(predictor: SuccessorPredictor, replay: SuccessorReplay, batches: Batches) -> ReplayBatches:
    if not isinstance(replay, SuccessorReplay):
        raise TypeError("replay must be the SuccessorReplay returned by keep_replay()")
    batch = predictor.network._layers[0].batch
    # The schedule last checked returns with its setup when the same numbers come again.
    last = replay._checked
    previous = last._numbers.obj if last is not None and last._batch == batch else None
    indices = _numbers(batches, None, batch, for_replay=True)
    # bytes equality with a memoryview compares elements in Python.
    # Equal lengths turn the buffer-based prefix check into an exact match.
    wide = type(indices) is memoryview and indices.format == "Q"
    if last is not None and not wide:
        if type(previous) is bytes and type(indices) is memoryview:
            if len(previous) == indices.nbytes and previous.startswith(indices):
                return last
        elif previous == indices:
            return last
    checked = ReplayBatches.__new__(ReplayBatches)
    checked._initialize(replay, batch, indices)
    if last is not None and wide and previous == checked._numbers.obj:
        return last
    replay._checked = checked
    return checked


def _prediction_mode(model: MultilayerGLE, features: int, composed: bool) -> int:
    if not composed:
        return _MASKED_TARGETS
    if not hasattr(_check_learns_blocks(model._gpu)._library, "elisa_gpu_supports_composed_targets"):
        raise RuntimeError("rebuild the GPU backend and its kernels for compositional prediction")
    if model._layers[-1].activation != "linear":
        raise ValueError("GPU compositional prediction requires a linear output layer")
    return _MASKED_TARGETS + features


def _trainer(predictor: SuccessorPredictor) -> GPUTraining:
    gpu = _check_learns_blocks(predictor.network._gpu)
    composed = predictor._coefficients is not None
    if not gpu.keeps_frames() or not gpu.trains_sequences or (
            not composed and not hasattr(gpu._library, "elisa_gpu_train_prediction_replay")):
        raise RuntimeError("rebuild the GPU backend and its kernels for predictive replay")
    _prediction_mode(predictor.network, predictor._feature_width, composed)
    return gpu


def target_buffer(stored: int, scratch: Floats | None) -> Floats:
    if scratch is None or len(scratch) < stored:
        return memoryview(bytearray(4 * stored)).cast("f")
    return scratch if len(scratch) == stored else memoryview(scratch)[:stored]  # type: ignore[return-value]  # FP32


def release_targets(predictor: SuccessorPredictor, scratch: Floats | None,
                    packed: Floats) -> None:
    """Keep one bounded host buffer after a synchronous upload or training call."""
    if len(packed) <= _SCRATCH_VALUES:
        predictor._replay_staging = scratch if scratch is not None and len(scratch) >= len(packed) else packed


def _compact_targets(actions: Actions, features: Floats, count: int, steps: int, width: int, choices: int,
                     catalog: array[float], *, encoded_actions: bool = False, scratch: Floats | None = None,
                     events: Codes | None = None,
                     event_schema: EventSchema | None = None) -> tuple[Floats, array[int]]:
    if choices <= 0 or len(catalog) % choices:
        raise ValueError("replay coefficients must have one row per action")
    groups = len(catalog) // choices
    stored = count * steps * (width + (groups or 1)) + int(not groups)
    if (not groups and choices > 2**24) or stored > _UINT_MAX:
        raise ValueError("predictive replay exceeds the GPU indexing limit")
    if events is None:
        from .._prediction._indexed_training import _executed_actions

        executed = _executed_actions(actions, count, steps, choices, encoded_actions=encoded_actions,
                                     shape_error="actions must hold one executed action or None per example and step")
    else:
        # OutcomeSuccessor already checked and flattened both columns together.
        executed: Codes = actions  # type: ignore[assignment]  # codes come with codes
        if len(executed) != count * steps or len(events) != len(executed):
            raise ValueError("replay events must align with the observed histories")
    observed = array("I", [0]) * count
    backend = _cpu_backend()
    try:
        if events is None and (scratch is None or len(scratch) < stored):
            result: list[bytearray] = []
            backend.fresh_replay_targets(executed, features, choices, catalog, observed, stored, result)
            return memoryview(result[0]).cast("f"), observed
        packed = target_buffer(stored, scratch)
        if events is None:
            backend.replay_targets(executed, features, choices, catalog, packed, observed)
        elif event_schema is None:
            backend.replay_event_codes(executed, events, choices, catalog, width, packed, observed)
        else:
            backend.schema_replay_event_codes(executed, events, choices, catalog, width, *event_schema, packed, observed)
    except backend.ReplayTargetError as error:
        messages = {
            "Action": "actions contains an index outside the predictor",
            "Feature": "observed successor features must be finite",
            "Empty": "predictive replay must contain an observed successor",
            "Shape": "replay targets must match the predictor dimensions",
            "Schema": "observed event is outside the action's event schema",
        }
        raise ValueError(messages[error.variant]) from error  # type: ignore[index]  # each refusal says which it is
    return packed, observed


def keep_replay(predictor: SuccessorPredictor, observations: Examples, actions: Actions, next_features: Examples | None,
                *, encoded_actions: bool = False, events: Codes | None = None, event_steps: int | None = None,
                event_schema: EventSchema | None = None) -> SuccessorReplay:
    gpu = _trainer(predictor)
    inputs = predictor.network._layers[0].inputs
    width = predictor._feature_width
    choices, catalog = predictor._actions, predictor._coefficients
    # A reentrant upload gets separate snapshot storage.
    inputs_scratch: list[bytearray | None] | None = predictor.__dict__.pop("_replay_input_staging", None)
    if inputs_scratch is None:
        inputs_scratch = [None, None]
    frames, (count, steps) = _examples_of(
        observations, inputs, "observations", immutable_snapshot=True, scratch=inputs_scratch)
    if events is None:
        assert next_features is not None  # a caller gives them or events
        features, shape = _examples_of(
            next_features, width, "next_features", immutable_snapshot=True, scratch=inputs_scratch, slot=1)
        if shape != (count, steps):
            raise ValueError("observations and next_features must hold the same examples and steps")
    else:
        if steps != event_steps:
            raise ValueError("observations and events must hold the same examples and steps")
        features = _NO_FEATURES
    if len(frames) > _UINT_MAX:
        raise ValueError("predictive replay exceeds the GPU indexing limit")
    # Remove staging storage while in use. Nested uploads cannot alias it.
    scratch = predictor.__dict__.pop("_replay_staging", None)
    packed, observed = _compact_targets(actions, features, count, steps, width, choices, predictor._catalog,
                                        encoded_actions=encoded_actions, scratch=scratch, events=events, event_schema=event_schema)
    kept = gpu.keep_frames(frames), gpu.keep_frames(packed)
    release_targets(predictor, scratch, packed)
    first, second = inputs_scratch
    if (first or second) and (len(first or ()) + len(second or ())) <= 4 * _SCRATCH_VALUES:
        predictor._replay_input_staging = inputs_scratch
    return SuccessorReplay(predictor.network.device, (count, steps, inputs, width), choices, catalog, kept, observed)


def _constants(predictor: SuccessorPredictor, replay: SuccessorReplay, eta: float, matrix_precision: MatrixPrecision,
               steps: int, features: int, composed: bool) -> tuple[BlockPlan, _Time, int]:
    """What every submission of one schedule shares while the learning rate and precision stay the same."""
    model = predictor.network
    _trainer(predictor)
    _, dt, tau_m, tau_r, eta = _step_parameters(1, **predictor._timing, eta=eta)
    settings = _settings(steps, "zero", 1.0, 0.0, None, 0.0, dt, matrix_precision)
    plan = _plan(settings, _credit_phases(settings) | _STEP, False,
                 supervised=_prediction_mode(model, features, composed))
    signal_width = replay._signal_width
    return plan, _Time(dt, tau_m, tau_r, eta, 1.0), signal_width


def _submission_limit(max_batches: SupportsIndex | None, dense_stride: int) -> int:
    """How many batches one submission gathers: the caller's bound, or as many as fit the default scratch."""
    limit = _SCRATCH_VALUES // dense_stride or 1 if max_batches is None else index(max_batches)
    if limit < 1:
        raise ValueError("max_batches must be positive")
    limit = min(limit, _UINT_MAX // dense_stride)
    if limit == 0:
        raise ValueError("one replay batch exceeds the GPU indexing limit")
    return limit


def train_replay(predictor: SuccessorPredictor, replay: SuccessorReplay, batches: Batches | ReplayBatches, eta: float,
                 optimizer: str, matrix_precision: MatrixPrecision,
                 max_batches: SupportsIndex | None) -> tuple[float, ...]:
    if not isinstance(replay, SuccessorReplay):
        raise TypeError("replay must be the SuccessorReplay returned by keep_replay()")
    model = predictor.network
    first = model._layers[0]
    if (replay.device != model.device or replay.shape[2:] != (first.inputs, predictor._feature_width)
            or replay._actions != predictor._actions or replay._catalog != predictor._coefficients):
        raise ValueError("replay must match the predictor's device, observation width, action catalog and features")
    if optimizer not in ("adam", "sgd"):
        raise ValueError("optimizer must be 'adam' or 'sgd'")
    batch, steps = first.batch, replay.shape[1]
    if type(batches) is not ReplayBatches:
        batches = replay_batches(predictor, replay, batches)  # type: ignore[arg-type]  # not yet checked
    elif batches._replay() is not replay or batches._batch != batch:
        raise ValueError("replay batches must be checked against this replay and the predictor's batch")
    features = predictor._feature_width
    composed = replay._catalog is not None
    plan, timing, signal_width = batches._call(model, eta, matrix_precision, lambda: _constants(
        predictor, replay, eta, matrix_precision, steps, features, composed))
    chunks = batches._chunks(_submission_limit(max_batches, batch * steps * (first.inputs + 2 * signal_width)))
    scales = batches._scales
    normalize = _cpu_backend().replay_losses
    raw = array("f")
    losses = _ZERO_SCALE * len(scales)
    momentum, nesterov, adam = _descent(optimizer, 0.0, False, None, None, model._adam_steps)
    model._start_moments(_wanted_moments(momentum, adam))
    for _, source, shares, lent in chunks:
        if adam["stepping"]:
            adam: AdamRule = {**adam, "first_step": min(model._adam_steps, _ADAM_STEP_LIMIT)}
        descent = momentum, nesterov, adam
        chunk = source, batch, steps * source.count, timing
        _device_call(_check_learns_blocks(model._gpu), chunk, plan, (shares, _SCHEDULE, _NO_DAMPING), descent,
                     replay_width=None if composed else features, lent=lent, collect=raw)
        model._steps += steps * source.count
        if descent[2]["stepping"]:
            model._adam_steps += source.count
        model._block_learner.continues = True
    predictor._head = None
    if not normalize(raw, scales, losses):
        raise RuntimeError("device returned a different number of losses than replay batches")
    del raw
    return tuple(losses)
