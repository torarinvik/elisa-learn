"""Run with python -m benchmarks.multilayer after building the extension."""

from __future__ import annotations

from argparse import ArgumentParser
from array import array
import cProfile
from functools import partial
from math import sqrt
import os
from pathlib import Path
import platform
from random import Random
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, perf_counter_ns
import tracemalloc
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from benchmarks.learning.preparation import _EXAMPLE_ENTRIES, _FIT_ENTRIES, measure_examples, measure_fit
from elisa_learn import DenseGLE, MultilayerGLE

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from types import ModuleType

    from benchmarks._cpu_budget import Budget
    from elisa_learn import ReplayBatches, SuccessorPredictor, SuccessorReplay
    from elisa_learn._types import FilePath, Floats


def worker_source(source: Path, directory: str) -> Path:
    """Time worker loops and target expansion in a private copy of the backend."""
    root = Path(directory) / "src"
    for file in source.parent.rglob("*.elisa"):
        target = root / file.relative_to(source.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(file.read_bytes())

    bands = root / "dense_bands.elisa"
    text = bands.read_text()
    # Each worker writes its own duration alongside the shared loss. The
    # submitting thread collects them only once the nursery has joined.
    edits = (
        ("extend DenseLayer:", "extern learn_worker_ns() -> u64\n"
         "extern learn_charge_worker(duration: u64) -> void\n\nextend DenseLayer:"),
        ("                walked: Walk = walk_chunk(work, seat.worker)",
         "                started = learn_worker_ns()\n"
         "                walked: Walk = walk_chunk(work, seat.worker)"),
        ("                    work.total[0] <- walked.total",
         "                    work.total[0] <- walked.total\n"
         "                work.total[seat.worker + 1] <- (learn_worker_ns() - started).f64()"),
        ("zeroed_errors(1)", "zeroed_errors(thread_count + 1)"),
        ("total: total[0:1]", "total: total[:]"),
        ("            total[0]\n", "            for duration in total[1:]:\n"
         "                learn_charge_worker(duration.u64())\n            total[0]\n"),
    )
    for marker, replacement in edits:
        if text.count(marker) != 1:
            raise ValueError(f"missing or ambiguous dense worker instrumentation site {marker!r}")
        text = text.replace(marker, replacement)
    bands.write_text(text)
    binding = root / source.name
    text = binding.read_text()
    marker = "        try TargetWriter.fill(output)"
    if text.count(marker) != 1:
        raise ValueError("missing or ambiguous fresh target expansion")
    # Credit only the expansion. Python allocation and publication stay outside.
    timing = "        learn_start_target()\n        defer block:\n            learn_finish_target()\n"
    binding.write_text("extern learn_start_target() -> void\nextern learn_finish_target() -> void\n" +
                       text.replace(marker, timing + marker))
    buffers = root / "python_buffer.elisa"
    text = buffers.read_text()
    marker = ("        copy_example_slabs(buffer.data, destination, buffer.length.usize() / slab, "
              "slab, buffer_dimensions(buffer.strides)[0].uintptr())")
    if text.count(marker) != 1:
        raise ValueError("missing or ambiguous FP32 slab copy")
    buffers.write_text(text.replace(marker, "        learn_start_target()\n" + marker + "\n    learn_finish_target()"))
    return binding


def _sequence_label(method: str, optimizer: str, record: int | None, batch: int, widths: tuple[int, int, int],
                    steps: int, packed: bool, vectorized: bool = False) -> str:
    return (f"{method} {optimizer} {record=} {batch=} {widths=} {steps=}" + (" vectorized" if vectorized else "")
            + (" packed" if packed else ""))


def measure(batch: int, widths: tuple[int, int, int], steps: int = 128, *, supervised: bool = False,
            vectorized: bool = False, packed: bool = False, budget: Budget | None = None,
            extension: ModuleType | None = None, single_step_of: tuple[int, bool] | None = None) -> None:
    """Train or run one network; `single_step_of=(steps, packed)` gates it through that longer run."""
    random = Random(177)
    weights = [[random.uniform(-.05, .05) for _ in range(inputs * outputs)]
               for inputs, outputs in zip(widths, widths[1:])]
    inputs = [array("f", (random.uniform(-1., 1.) for _ in range(batch * widths[0])))
              for _ in range(steps)]
    signals = [array("f", (random.uniform(-.1, .1) for _ in range(batch * widths[-1])))
               for _ in range(steps)]

    if packed:
        def pack(frames: list[array[float]], width: int) -> memoryview[float]:
            data = array("f")
            for frame in frames:
                data.extend(frame)
            return memoryview(data.tobytes()).cast("f", (steps, batch, width))
        inputs, signals = pack(inputs, widths[0]), pack(signals, widths[-1])

    def network() -> MultilayerGLE:
        return MultilayerGLE(DenseGLE(batch, i, o, w)
                             for i, o, w in zip(widths, widths[1:], weights))

    dynamics = dict(dt=.25, tau_m=2., tau_r=1., eta=1e-4)
    method = "train" if supervised else "run"
    native_method = "train_sequence" if supervised else "advance_sequence"
    options = dict(dynamics, vectorized=vectorized) if supervised else dynamics

    def run(model: MultilayerGLE, record: int | None = None) -> float | memoryview[float] | None:
        return getattr(model, method)(inputs, signals, record_layer=record, **options)

    print(f"{batch=} {widths=} {steps=} eta=0.0001 seed=177 "
          f"{supervised=} {vectorized=} {packed=}")
    if budget is not None:
        from elisa_learn import _cpu

        for optimizer in ("sgd", "adam"):
            options["optimizer"] = optimizer
            for record in (None, -1):
                reference, measured = network(), network()
                expected, durations = [], []
                for _ in range(3):
                    start = perf_counter_ns()
                    expected.append(run(reference, record))
                    durations.append(perf_counter_ns() - start)
                results = []

                def sample() -> None:
                    results.append(run(measured, record))

                label = _sequence_label(method, optimizer, record, batch, widths, steps, packed, vectorized)
                form = None if single_step_of is None else (
                    "single step", _sequence_label(method, optimizer, record, batch, widths, *single_step_of))
                with patch.object(_cpu, native_method, getattr(extension, native_method)):
                    budget.check(label, native_method, sample, len(expected), form=form)
                if results != expected or measured.state_dict() != reference.state_dict():
                    raise RuntimeError(f"instrumentation changed {label} results or network state")
                traced = network()
                peaks = []
                for _ in expected:
                    tracemalloc.start()
                    try:
                        run(traced, record)
                        peaks.append(tracemalloc.get_traced_memory()[1])
                    finally:
                        tracemalloc.stop()
                if traced.state_dict() != reference.state_dict():
                    raise RuntimeError(f"allocation tracing changed {label} network state")
                print(f"  {label} installed wall ns {durations}, "
                      f"{1e9 * batch * steps / median(durations):.1f} rows/s, peak traced bytes {peaks}")
        return

    for record in (None, -1):
        run(network(), record)
        samples = []
        for _ in range(11):
            model = network()
            start = perf_counter()
            run(model, record)
            samples.append(perf_counter() - start)
        elapsed = median(samples)
        model = network()
        tracemalloc.start()
        run(model, record)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(f"  {record=} {elapsed * 1000:.3f} ms/chunk "
              f"[{min(samples) * 1000:.3f}, {max(samples) * 1000:.3f}], "
              f"{steps / elapsed:,.0f} steps/s, {batch * steps / elapsed:,.0f} samples/s, "
              f"{peak / 1024:.1f} KiB peak traced Python memory")

    model = network()
    profile = cProfile.Profile()
    profile.runcall(getattr(model, method), inputs, signals, **options)
    elapsed_by_name = {entry.code.co_name if hasattr(entry.code, "co_name") else entry.code:
                       entry for entry in profile.getstats()}
    native = elapsed_by_name[f"<built-in method elisa_learn._cpu.{native_method}>"]
    normalization = elapsed_by_name["_sequence_buffer"]
    total = elapsed_by_name[method].totaltime
    print(f"  profile: {native.callcount} native call in {native.totaltime * 1000:.3f} ms, "
          f"input conversion {normalization.totaltime * 1000:.3f} ms, other Python "
          f"{(total - native.totaltime - normalization.totaltime) * 1000:.3f} ms")


_REPLAY_ENTRIES = ("replay_scales", "snapshot_replay", "snapshot_wide_replay")
_ACTION_ENTRIES = ("concrete_rows", "encode_actions", "stream_actions")


def measure_replay(batch: int, blocks: int, immutable: bool, budget: Budget, extension: ModuleType, *,
                   wide: bool = False) -> None:
    """Check fresh schedules against a kept history without invoking a GPU."""
    from elisa_learn import SuccessorPredictor, SuccessorReplay, _cpu

    count, steps, inputs, actions, features = 4096, 64, 12, 5, 8
    model = SuccessorPredictor(batch, inputs, (8,), actions, features, seed=177, device="cpu",
                               dt=.125, tau_m=.625, tau_r=.375)
    random = Random(7)
    observed = array("I", (random.randrange(steps + 1) for _ in range(count)))
    replay = SuccessorReplay("cpu", (count, steps, inputs, features), actions, None, (), observed)
    schedules = []
    for _ in range(2):
        format_code = "q" if wide else "I"
        values = array(format_code, (random.randrange(count) for _ in range(batch * blocks)))
        data = memoryview(values.tobytes()) if immutable else memoryview(values).cast("B")
        schedules.append(data.cast(format_code, (blocks, batch)))

    def prepare() -> ReplayBatches:
        for _ in range(8):
            for schedule in schedules:
                result = model.replay_batches(replay, schedule)
        return result

    label = f"replay schedule {batch=} {blocks=} {immutable=}" + (" signed64" if wide else "")
    durations = []
    for _ in range(5):
        start = perf_counter_ns()
        prepare()
        durations.append(perf_counter_ns() - start)
    tracemalloc.start()
    try:
        prepare()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    with patch.multiple(_cpu, **{name: getattr(extension, name) for name in _REPLAY_ENTRIES}):
        entry = "snapshot_wide_replay" if wide else ("replay_scales" if immutable else "snapshot_replay")
        budget.check(label, entry, prepare, 5, expected_calls={entry: 16})
        for schedule in schedules:
            result = model.replay_batches(replay, schedule)
            rows = schedule.tolist()
            if list(result._numbers) != [number for row in rows for number in row]:
                raise RuntimeError(f"incorrect {label} index snapshot")
            expected = [sum(observed[i] for i in row) for row in rows]
            coordinates = batch * steps * features * actions
            if list(result._scales) != [coordinates / (n * features) for n in expected]:
                raise RuntimeError(f"incorrect {label} counts or normalization")
    rate = 1e9 * 16 * blocks * batch / median(durations)
    print(f"  {label} installed wall ns {durations}, {rate:.1f} selections/s, peak traced bytes {peak}")


def measure_replay_targets(composed: bool, encoded: bool, reuse: bool, budget: Budget, extension: ModuleType) -> None:
    """Measure host target preparation separately from observation snapshots and device upload."""
    from elisa_learn import _cpu
    from elisa_learn._gpu_training._prediction_replay import _compact_targets

    count, steps, width, choices = 4096, 64, 8, 16
    catalog = array("f", (v for i in range(choices) for v in (1., i / choices, -1.))) if composed else array("f")
    features = array("f", range(width)) * (count * steps)
    codes = array("I", range(choices + 1)) * (count * steps // (choices + 1) + 1)
    view = memoryview(codes)[:count * steps].cast("B").cast("I", (count, steps))
    rows = [[code - 1 if code else None for code in row] for row in view.tolist()]
    args = features, count, steps, width, choices, catalog
    expected, counts = _compact_targets(rows, *args)
    scratch = memoryview(bytearray(expected)).cast("f") if reuse else None
    actions = view if encoded else rows

    def prepare() -> tuple[Floats, Sequence[int]]:
        return _compact_targets(actions, *args, encoded_actions=encoded, scratch=scratch)

    label = f"replay targets {composed=} {encoded=} {reuse=}"
    durations = []
    for _ in range(5):
        start = perf_counter_ns()
        prepare()
        durations.append(perf_counter_ns() - start)
    tracemalloc.start()
    try:
        prepare()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    entry = "replay_targets" if reuse else "fresh_replay_targets"
    with patch.multiple(_cpu, **{name: getattr(extension, name) for name in (*_ACTION_ENTRIES, entry)}):
        # Action lists are encoded on every call; a sustained caller keeps encoded codes.
        form = None if encoded else ("conversion", f"replay targets {composed=} encoded=True {reuse=}")
        calls = {entry: 1} if encoded else {"concrete_rows": 1, "encode_actions": 8, entry: 1}
        budget.check(label, entry, prepare, 5, expected_calls=calls, form=form)
        packed, observed = prepare()
        if observed != counts or packed.tobytes() != expected.tobytes():
            raise RuntimeError(f"incorrect {label} observations or targets")
    rate = 1e9 * count * steps / median(durations)
    print(f"  {label} installed wall ns {durations}, {rate:.1f} rows/s, peak traced bytes {peak}")


def measure_replay_histories(budget: Budget, extension: ModuleType) -> None:
    """Time the public replay API through host pointer preparation, with device upload excluded."""
    from elisa_learn import SuccessorPredictor, _cpu
    from elisa_learn._gpu_training import _prediction_replay
    from elisa_learn._gpu_training._native import _view

    count, steps, width = 4096, 64, 8
    raw = (array("f", range(width)) * (count * steps)).tobytes()
    actions = memoryview((array("I", [1, 2, 3, 0]) * (count * steps // 4)).tobytes()).cast("I", (count, steps))
    model = SuccessorPredictor(32, width, (8,), 3, width, device="cpu", seed=17, dt=.125, tau_m=.625, tau_r=.375)

    class HostPointers:
        keep_frames = staticmethod(_view)

    with patch.object(_prediction_replay, "_trainer", return_value=HostPointers()):
        for immutable, strided in ((False, False), (True, False), (False, True)):
            owner = raw if immutable else bytearray(raw)
            frames = memoryview(owner).cast("f", (count, steps, width)).toreadonly()
            if strided:
                frames = frames[::-1]

            def prepare() -> SuccessorReplay:
                return model.keep_replay(frames, actions, frames, encoded_actions=True)

            reference = prepare()
            if list(reference._observed) != [3 * steps // 4] * count:
                raise RuntimeError("incorrect replay observation counts")
            if reference._kept[0][0].len != count * steps * width:
                raise RuntimeError("incorrect replay observation view length")
            with patch.multiple(_cpu, replay_targets=extension.replay_targets,
                                snapshot_fp32_slabs=extension.snapshot_fp32_slabs,
                                copy_replay_input=extension.copy_replay_input):
                label = f"full FP32 replay host preparation {immutable=}" + (" strided" if strided else "")
                calls = {"replay_targets": 1}
                if not immutable:
                    calls["snapshot_fp32_slabs" if strided else "copy_replay_input"] = 2
                budget.check(label, "replay_targets", prepare, 5, expected_calls=calls)


def measure_device_targets(composed: bool, encoded: bool, budget: Budget, extension: ModuleType, *,
                           reuse: bool = False) -> None:
    """Host preparation for direct GPU training, including the final target layout."""
    from math import isnan
    from elisa_learn import SuccessorPredictor, _cpu

    steps, batch, width, choices = 1024, 32, 8, 5
    descriptors = [(float(i), -1.) for i in range(choices)] if composed else None
    model = SuccessorPredictor(batch, 3, (8,), choices, width, action_descriptors=descriptors,
                               seed=17, dt=.125, tau_m=.625, tau_r=.375)
    features = array("f", range(width)) * (steps * batch)
    codes = array("I", (i % (choices + 1) for step in range(steps) for i in range(step, step + batch)))
    view = memoryview(codes).cast("B").cast("I", (steps, batch))
    actions = view if encoded else [[code - 1 if code else None for code in row] for row in view.tolist()]

    from elisa_learn._gpu_training._prediction_replay import release_targets

    def prepare() -> tuple[Floats, Any]:
        scratch = model.__dict__.pop("_replay_staging", None)
        packed, count = model._targets(actions, features, steps, batch, encoded, scratch)
        if reuse:
            release_targets(model, scratch, packed)
        return packed, count

    label = f"direct device targets {composed=} {encoded=} {reuse=}"
    durations = []
    for _ in range(5):
        start = perf_counter_ns()
        prepare()
        durations.append(perf_counter_ns() - start)
    tracemalloc.start()
    try:
        original, count = prepare()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    expected = original.tobytes()
    entry = "expand_prediction_targets" if reuse else "fresh_prediction_targets"
    with patch.multiple(_cpu, **{entry: getattr(extension, entry)},
                        **{name: getattr(extension, name) for name in _ACTION_ENTRIES}):
        form = None if encoded else ("conversion", f"direct device targets {composed=} encoded=True {reuse=}")
        calls = {entry: 1} if encoded else {"concrete_rows": 1, "encode_actions": 2, entry: 1}
        budget.check(label, entry, prepare, 5, expected_calls=calls, form=form)
        actual, observed = prepare()
    if observed != count or count != len(codes) - codes.count(0) or expected != actual.tobytes():
        raise RuntimeError(f"incorrect {label} observations or targets")
    missing = [float("nan")] * width
    patterns = []
    for code in range(choices + 1):
        if composed:
            row = [*range(width), 1., code - 1., -1.] if code else missing + [0.] * 3
        else:
            row = [x for group in range(choices) for x in (range(width) if group + 1 == code else missing)]
        patterns.append(row)
    stride = len(patterns[0])
    if len(actual) != len(codes) * stride or any(
            not (x == y or isnan(x) and isnan(y)) for i, code in enumerate(codes)
            for x, y in zip(actual[i * stride:(i + 1) * stride], patterns[code])):
        raise RuntimeError(f"incorrect {label} device layout")
    rate = 1e9 * len(codes) / median(durations)
    print(f"  {label} installed wall ns {durations}, {rate:.1f} rows/s, peak traced bytes {peak}")


def measure_successor(budget: Budget, extension: ModuleType) -> None:
    """Compare list conversion and direct codes through the full CPU training binding."""
    from benchmarks.prediction.checkpointed_reverse import ACTIONS, FEATURES, OBSERVATION_WIDTH, sequence
    from elisa_learn import SuccessorPredictor, _cpu

    steps, batch = 4096, 32
    frames, codes, targets = sequence(17, steps, batch)
    rows = [[code - 1 if code else None for code in row] for row in codes.tolist()]

    def predictor() -> SuccessorPredictor:
        return SuccessorPredictor(batch, OBSERVATION_WIDTH, (8,), ACTIONS, FEATURES, seed=17,
                                  dt=0.125, tau_m=steps * 0.008, tau_r=0.125)

    def train(model: SuccessorPredictor, encoded: bool, streaming: bool = False) -> float:
        actions = codes if encoded else iter(rows) if streaming else rows
        return model.train_blocks(frames, actions, targets, block=steps, eta=0.003,
                                  start=True, checkpoint_steps=64, encoded_actions=encoded)

    reference = predictor()
    expected = [train(reference, False) for _ in range(6)]
    for encoded, streaming in ((False, False), (True, False), (False, True)):
        calls = {"train_indexed_prediction": 1}
        if streaming:
            calls["stream_actions"] = 1
        elif not encoded:
            calls.update(concrete_rows=1, encode_actions=8)
        label = "checkpointed successor streaming" if streaming else f"checkpointed successor {encoded=}"
        installed = predictor()
        losses = [train(installed, encoded, streaming)]
        durations = []
        for _ in range(5):
            start = perf_counter_ns()
            losses.append(train(installed, encoded, streaming))
            durations.append(perf_counter_ns() - start)
        if losses != expected or installed.network.state_dict() != reference.network.state_dict():
            raise RuntimeError(f"installed {label} diverged from list training")
        tracemalloc.start()
        try:
            train(installed, encoded, streaming)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        rate = 1e9 * steps * batch / median(durations)
        print(f"  {label} installed wall ns {durations}, {rate:.1f} rows/s, peak traced bytes {peak}")
        measured = predictor()
        with patch.multiple(_cpu, train_indexed_prediction=extension.train_indexed_prediction,
                            **{name: getattr(extension, name) for name in _ACTION_ENTRIES}):
            results = [train(measured, encoded, streaming)]
            budget.check(label, "train_indexed_prediction", lambda: results.append(train(measured, encoded, streaming)), 5,
                         expected_calls=calls)
        if results != expected or measured.network.state_dict() != reference.network.state_dict():
            raise RuntimeError(f"instrumented {label} diverged from list training")


_RIDGE_ENTRIES = ("ridge_update", "ridge_coefficients", "correction_predict", "correction_predict_wide")


def measure_adaptation(budget: Budget, extension: ModuleType) -> None:
    from elisa_learn import _cpu

    width, outputs, rows = 64, 8, 512
    random = Random(341)
    features = array("d", (random.uniform(-1, 1) for _ in range(width * rows)))
    responses = array("d", (random.uniform(-1, 1) for _ in range(outputs * rows)))
    prior = array("d", (sqrt(1.25) * (row == column) for row in range(width) for column in range(row, width)))

    def fitted(size: int) -> array[float]:
        upper, targets, weights = prior[:], array("d", bytes(8 * width * outputs)), array("d", bytes(8 * width * outputs))
        for start in range(0, rows, size):
            _cpu.ridge_update(upper, targets, width, features[start * width:(start + size) * width],
                              responses[start * outputs:(start + size) * outputs])
        _cpu.ridge_coefficients(upper, targets, width, weights)
        return weights

    expected = fitted(1)

    def run() -> None:
        if fitted(rows) != expected:
            raise RuntimeError("batched ridge result diverged from streaming")

    label = "ridge 512x64x8"
    durations = []
    for _ in range(5):
        start = perf_counter_ns()
        run()
        durations.append(perf_counter_ns() - start)
    tracemalloc.start()
    try:
        run()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    rate = 1e9 * rows / median(durations)
    print(f"  {label} installed wall ns {durations}, {rate:.1f} rows/s, peak traced bytes {peak}")
    with patch.multiple(_cpu, **{name: getattr(extension, name) for name in _RIDGE_ENTRIES}):
        budget.check(label, "ridge_coefficients", run, 5, expected_calls={"ridge_update": 1, "ridge_coefficients": 1})


def controls(measure: Callable[..., object]) -> None:
    # A two-unit network is dominated by its crossing at 128 steps; a sustained caller packs a longer run.
    measure(2, (2, 3, 1), 4096, packed=True)
    measure(2, (2, 3, 1), single_step_of=(4096, True))
    measure(32, (64, 96, 16))
    measure(32, (128, 192, 32), steps=64)
    for widths, steps in (((64, 96, 16), 128), ((128, 192, 32), 64), ((256, 384, 64), 32)):
        measure(32, widths, steps, supervised=True)
        measure(32, widths, steps, supervised=True, vectorized=True)
    measure(32, (256, 384, 64), 32, supervised=True, vectorized=True, packed=True)


def compare_replay_clocks(compiler: str, directory: FilePath, source: Path, limit: int) -> None:
    """Isolate process-clock overhead without subtracting it from any sample."""
    from benchmarks import _cpu_budget

    obj, binding = _cpu_budget.compile_kernel(compiler, directory, source)
    variants = []
    for intervals in (True, False):
        folder = Path(directory) / ("intervals" if intervals else "outer")
        folder.mkdir()
        extension, clock = _cpu_budget.load_binding(folder, obj, binding, "_cpu", _REPLAY_ENTRIES,
                                                    process_interval=intervals)
        variants.append((intervals, _cpu_budget.Budget(clock, limit, process_interval=intervals), extension))
    for order in (variants, reversed(variants)):
        for intervals, budget, extension in order:
            print(f"Replay diagnostic, per-crossing process clock {intervals}")
            for immutable in (False, True):
                measure_replay(16, 4096, immutable, budget, extension)
                measure_replay(128, 1024, immutable, budget, extension)
    if not all(budget.passed for _, budget, _ in variants):
        raise SystemExit(1)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-budget", type=int, choices=(1, 5, 10))
    parser.add_argument("--compiler", default=os.environ.get("ELISAC", "elisac-stage1"))
    parser.add_argument("--compare-replay-clocks", action="store_true",
                        help="diagnose process-clock overhead on replay schedules only")
    args = parser.parse_args()
    if args.compare_replay_clocks and args.cpu_budget is None:
        parser.error("--compare-replay-clocks requires --cpu-budget")
    print(platform.platform(), platform.python_version())
    if args.cpu_budget is None:
        controls(measure)
        return

    from benchmarks import _cpu_budget
    from benchmarks.prediction import continual_adaptation, outcome_training

    source = Path(__file__).resolve().parents[1] / "src/cpu.elisa"
    with TemporaryDirectory() as directory:
        if args.compare_replay_clocks:
            return compare_replay_clocks(args.compiler, directory, source, args.cpu_budget)
        source = worker_source(source, directory)
        extension, clock = _cpu_budget.build(args.compiler, directory, source, "_cpu",
                                             (*_FIT_ENTRIES, *_EXAMPLE_ENTRIES, *_REPLAY_ENTRIES, *_ACTION_ENTRIES, "replay_targets", "fresh_replay_targets", "snapshot_fp32_slabs", "copy_replay_input",
                                              "expand_prediction_targets", "fresh_prediction_targets", "advance_sequence", "train_indexed_prediction",
                                              *_RIDGE_ENTRIES, *outcome_training.ENTRIES),
                                             worker_cpu=True)
        budget = _cpu_budget.Budget(clock, args.cpu_budget, worker_cpu=True)
        controls(partial(measure, budget=budget, extension=extension))
        measure_fit(2, (2, 3, 1), 4096, budget, extension)
        measure_fit(8, (16, 24, 4), 1024, budget, extension)
        measure_examples(32, 4, 2, 64, 32, budget, extension)
        measure_examples(64, 64, 16, 16, 16, budget, extension)
        for immutable in (False, True):
            measure_replay(16, 4096, immutable, budget, extension)
            measure_replay(128, 1024, immutable, budget, extension)
        measure_replay(16, 4096, True, budget, extension, wide=True)
        measure_replay_histories(budget, extension)
        for composed in (False, True):
            for encoded in (True, False):
                for reuse in (False, True):
                    measure_replay_targets(composed, encoded, reuse, budget, extension)
        measure_successor(budget, extension)
        measure_adaptation(budget, extension)
        continual_adaptation.measure_menu(budget, extension)
        continual_adaptation.measure_menu(budget, extension, independent=True)
        outcome_training.measure_outcomes(budget, extension)
        for composed in (False, True):
            for encoded in (True, False):
                for reuse in (False, True):
                    measure_device_targets(composed, encoded, budget, extension, reuse=reuse)
        if not budget.passed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
