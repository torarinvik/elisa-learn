"""CPU accounting for compact outcome training and host preparation of device targets."""

from __future__ import annotations

from array import array
from statistics import median
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any
import tracemalloc
from unittest.mock import patch

from elisa_learn import OutcomeSuccessor, SuccessorEvent, _cpu
from elisa_learn._gpu_training._prediction_replay import _compact_targets, release_targets

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    from benchmarks._cpu_budget import Budget
    from elisa_learn import EncodedOutcomes

ENTRIES = ("known_outcomes", "valid_outcomes", "schema_prediction_event_codes", "schema_replay_event_codes")


def _measure(label: str, rows: int, run: Callable[[], object], verify: Callable[[], object] | None = None) -> None:
    durations = []
    for _ in range(5):
        start = perf_counter_ns()
        run()
        durations.append(perf_counter_ns() - start)
    if verify is not None:
        verify()
    tracemalloc.start()
    try:
        run()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    print(f"  {label} installed wall ns {durations}, {1e9 * rows / median(durations):.1f} rows/s, peak traced bytes {peak}")


def measure_outcomes(budget: Budget, extension: ModuleType) -> None:
    steps, batch = 1024, 32
    catalog = tuple(SuccessorEvent((float(i),)) for i in range(8))
    schema = tuple((catalog[i], catalog[i + 3]) for i in range(5))
    actions = [[None if i % 6 == 5 else i % 6 for i in range(t, t + batch)] for t in range(steps)]
    events = [[None if a is None else schema[a][t % 2] for a in row] for t, row in enumerate(actions)]
    frames = memoryview(array("f", [0.25, 0.5, -0.25]) * (steps * batch)).cast("B").cast("f", (steps, batch, 3))

    def model(composed: bool = False) -> OutcomeSuccessor:
        descriptors = [(float(i), -1.) for i in range(5)] if composed else None
        return OutcomeSuccessor.from_widths(batch, 3, (8,), schema, action_descriptors=descriptors,
                                            seed=17, dt=.125, tau_m=.625, tau_r=.375)

    reference = model()
    log = reference.encode(actions, events)
    options: dict[str, Any] = dict(block=128, eta=.003, start=True)
    # Use the iterator adapter as an independent reference for schema identity matching.
    expected = [reference.train_blocks(frames, iter(actions), iter(events), **options) for _ in range(6)]
    for encoded in (False, True):
        label = f"CPU outcome training {encoded=}"
        args = (frames, log) if encoded else (frames, actions, events)
        installed = model()
        installed_losses = [installed.train_blocks(*args, **options)]

        def verify() -> None:
            if installed_losses != expected or installed.predictor.network.state_dict() != reference.predictor.network.state_dict():
                raise RuntimeError(f"installed {label} diverged from raw training")

        _measure(label, steps * batch, lambda: installed_losses.append(installed.train_blocks(*args, **options)), verify)
        measured = model()
        with patch.multiple(_cpu, known_outcomes=extension.known_outcomes, valid_outcomes=extension.valid_outcomes,
                            train_indexed_prediction=extension.train_indexed_prediction):
            losses = [measured.train_blocks(*args, **options)]
            calls = {"train_indexed_prediction": 1}
            if not encoded:
                calls["known_outcomes"] = 1
            budget.check(label, "train_indexed_prediction", lambda: losses.append(measured.train_blocks(*args, **options)),
                         5, expected_calls=calls)
        if losses != expected or measured.predictor.network.state_dict() != reference.predictor.network.state_dict():
            raise RuntimeError(f"{label} diverged from raw training")

    for composed in (False, True):
        predictor = model(composed)
        for replay in (False, True):
            history = predictor.encode(actions, events, example_major=replay)
            _measure_targets(predictor, history, steps, batch, composed, replay, budget, extension)


def _measure_targets(model: OutcomeSuccessor, log: EncodedOutcomes, steps: int, batch: int, composed: bool,
                     replay: bool, budget: Budget, extension: ModuleType) -> None:
    predictor = model.predictor
    label = f"outcome host targets {composed=} {replay=}"
    entry = "schema_replay_event_codes" if replay else "schema_prediction_event_codes"

    def prepare() -> object:
        actions, events, _, schema = model._target_transitions(log, None, None if replay else batch)
        scratch = predictor.__dict__.pop("_replay_staging", None)
        if replay:
            packed, counts = _compact_targets(actions, None, steps, batch, predictor._feature_width,
                                               predictor._actions, predictor._catalog,
                                               scratch=scratch, events=events, event_schema=schema)
        else:
            packed, counts = predictor._targets(actions, None, steps, batch, scratch=scratch, events=events, event_schema=schema)
        release_targets(predictor, scratch, packed)
        return packed, counts

    actions = log.actions.cast("B").cast("I", (steps, batch))
    codes = log.events.cast("B").cast("I")
    width = predictor._feature_width
    features = array("f", (float(column == event) for event in codes for column in range(1, width + 1)))
    if replay:
        dense, expected = _compact_targets(actions, features, steps, batch, width, predictor._actions,
                                            predictor._catalog, encoded_actions=True)
    else:
        dense, expected = predictor._targets(actions, features, steps, batch, encoded_actions=True)
    snapshot = dense.tobytes()
    original, counts = prepare()
    if original.tobytes() != snapshot or counts != expected:
        raise RuntimeError(f"installed {label} diverged from dense targets")
    _measure(label, steps * batch, prepare)
    with patch.multiple(_cpu, **{name: getattr(extension, name) for name in ENTRIES}):
        # Recurring staging, with every schema validation, buffer checkout and publication inside
        # the timer, is the sustained form; one preparation alone is a single step of it.
        preparations = 64

        def sustained() -> None:
            for _ in range(preparations):
                prepare()

        series = f"{label} sustained ({preparations} preparations)"
        budget.check(series, entry, sustained, 5, expected_calls={entry: preparations})
        budget.check(label, entry, prepare, 5, expected_calls=1, form=("single step", series))
        packed, counts = prepare()
    if packed.tobytes() != snapshot or counts != expected:
        raise RuntimeError(f"{label} diverged from dense targets")
