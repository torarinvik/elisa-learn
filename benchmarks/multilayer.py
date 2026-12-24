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
from typing import TYPE_CHECKING
from unittest.mock import patch

from benchmarks import _library_budget
from benchmarks.learning.preparation import measure_fit
from elisa_learn import DenseGLE, MultilayerGLE
from elisa_learn._owned import OwnedNetwork

if TYPE_CHECKING:
    from collections.abc import Callable
    from ctypes import CDLL
    from types import ModuleType

    from benchmarks._cpu_budget import Budget
    from elisa_learn import SuccessorPredictor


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
            clocks: CDLL | None = None) -> None:
    """Train or run one network, whose times are printed or, with a budget, told apart by the library's clocks."""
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
    options = dict(dynamics, vectorized=vectorized) if supervised else dynamics

    def run(model: MultilayerGLE, record: int | None = None) -> float | memoryview[float] | None:
        return getattr(model, method)(inputs, signals, record_layer=record, **options)

    print(f"{batch=} {widths=} {steps=} eta=0.0001 seed=177 "
          f"{supervised=} {vectorized=} {packed=}")
    if budget is not None:
        assert clocks is not None  # a budget reads them
        # The clocks are read around a call, whose other threads they do not see.
        options["threads"] = 1
        for optimizer in ("sgd", "adam"):
            options["optimizer"] = optimizer
            for record in (None, -1):
                # The first chunk hands a network to the library and makes room for its moments.
                reference = network()
                expected, durations = [run(reference, record)], []
                for _ in range(3):
                    start = perf_counter_ns()
                    expected.append(run(reference, record))
                    durations.append(perf_counter_ns() - start)
                label = _sequence_label(method, optimizer, record, batch, widths, steps, packed, vectorized)
                with _library_budget.timed(clocks):
                    measured = network()
                    results = [run(measured, record)]
                    budget.check(label, "networks_run", lambda: results.append(run(measured, record)), len(durations))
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
    entries = {entry.code: entry for entry in profile.getstats()}
    native = entries[OwnedNetwork.run.__code__]
    normalization = next(entry for code, entry in entries.items() if getattr(code, "co_name", "") == "_sequence_buffer")
    total = entries[getattr(MultilayerGLE, method).__code__].totaltime
    print(f"  profile: {native.callcount} call of the library in {native.totaltime * 1000:.3f} ms, "
          f"input conversion {normalization.totaltime * 1000:.3f} ms, other Python "
          f"{(total - native.totaltime - normalization.totaltime) * 1000:.3f} ms")


def measure_successor(budget: Budget, clocks: CDLL) -> None:
    """Compare list conversion and direct codes, which count as time outside the library, through the full CPU training."""
    from benchmarks.prediction.checkpointed_reverse import ACTIONS, FEATURES, OBSERVATION_WIDTH, sequence
    from elisa_learn import SuccessorPredictor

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
        with _library_budget.timed(clocks):
            measured = predictor()
            results = [train(measured, encoded, streaming)]
            budget.check(label, "successor_learn", lambda: results.append(train(measured, encoded, streaming)), 5)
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
    measure(2, (2, 3, 1))
    measure(32, (64, 96, 16))
    measure(32, (128, 192, 32), steps=64)
    for widths, steps in (((64, 96, 16), 128), ((128, 192, 32), 64), ((256, 384, 64), 32)):
        measure(32, widths, steps, supervised=True)
        measure(32, widths, steps, supervised=True, vectorized=True)
    measure(32, (256, 384, 64), 32, supervised=True, vectorized=True, packed=True)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--native-clocks", action="store_true", help="time the native functions apart, and check which ones run")
    parser.add_argument("--compiler", default=os.environ.get("ELISAC", "elisac-stage1"))
    args = parser.parse_args()
    print(platform.platform(), platform.python_version())
    if not args.native_clocks:
        controls(measure)
        return

    from benchmarks import _cpu_budget
    from benchmarks.prediction import continual_adaptation, outcome_training

    source = Path(__file__).resolve().parents[1] / "src/cpu.elisa"
    with TemporaryDirectory() as directory:
        source = worker_source(source, directory)
        extension, clock = _cpu_budget.build(args.compiler, directory, source, "_cpu", _RIDGE_ENTRIES, worker_cpu=True)
        budget = _cpu_budget.Budget(clock, worker_cpu=True)
        clocks = _library_budget.build(directory)
        library_budget = _cpu_budget.Budget(clocks)
        controls(partial(measure, budget=library_budget, clocks=clocks))
        measure_fit(2, (2, 3, 1), 4096, library_budget, clocks)
        measure_fit(8, (16, 24, 4), 1024, library_budget, clocks)
        measure_successor(library_budget, clocks)
        measure_adaptation(budget, extension)
        continual_adaptation.measure_menu(budget, extension)
        continual_adaptation.measure_menu(budget, extension, independent=True)
        outcome_training.measure_outcomes(library_budget, clocks)


if __name__ == "__main__":
    main()
