"""Measure linear filtering and backward smoothing, including Python preparation and output."""

from __future__ import annotations

from array import array
from statistics import median
from time import perf_counter_ns, process_time_ns
from typing import Any
import tracemalloc
from unittest.mock import patch

from elisa_learn import _cpu
from elisa_learn.estimation import KalmanFilter


def measure_filtering(model: KalmanFilter, steps: int, repeats: int) -> None:
    observations = array("d", (float(i % 9) if i % 4 else float("nan") for i in range(steps)))
    scores = array("d", [0.0]) * steps

    def individual() -> None:
        for i, value in enumerate(observations):
            model.predict()
            scores[i] = model.correct([value])

    def packed() -> None:
        model.filter_into(observations, scores)

    model.reset()
    individual()
    expected = scores[:], model.belief()
    model.reset()
    packed()
    if (scores, model.belief()) != expected:
        raise ValueError("batch filtering differs from single steps")
    kernel = _cpu.track_filter
    calls = []

    def timed(*args: Any) -> int:
        before = process_time_ns()
        result = kernel(*args)
        calls.append(process_time_ns() - before)
        return result

    total = 0
    with patch.object(_cpu, "track_filter", timed):
        for _ in range(repeats):
            before = process_time_ns()
            model.reset()
            packed()
            total += process_time_ns() - before
    if len(calls) != repeats:
        raise RuntimeError("expected one native call per sequence")
    print(f"  Packed filtering CPU outside extension including reset {100 * (1 - sum(calls) / total):.3f}% (instrumented)")
    for operation in (individual, packed):
        model.reset()
        operation()
        samples = []
        for _ in range(repeats):
            before = process_time_ns()
            model.reset()
            operation()
            samples.append(process_time_ns() - before)
        tracemalloc.start()
        try:
            model.reset()
            operation()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        if (scores, model.belief()) != expected:
            raise ValueError("repeated filtering differs from single steps")
        print(f"  {operation.__name__} filtering including reset CPU {median(samples) / 1000:.1f} us, "
              f"{steps * 1e9 / median(samples):.0f} steps/CPU second, peak additional Python allocation {peak} bytes")
    model.reset()


def measure(width: int, steps: int = 2048, repeats: int = 12) -> None:
    transition = [[0.9 if i == j else 0.01 for i in range(width)] for j in range(width)]
    model = KalmanFilter(transition, [[1.0] + [0.0] * (width - 1)], mean=[0.5] * width,
                         covariance=[2.0] * width, noise=[0.01] * width, observation_noise=[0.25])
    measure_filtering(model, steps, repeats)
    # A single state exercises argument conversion, validation, and endpoint
    # writes without a reverse step. Time blocks to amortize clock overhead.
    initial = array("d", [0.0]) * width
    covariance = array("d", [0.0]) * (width * width)
    model.smooth_into(initial, covariance)
    controls = []
    for _ in range(repeats):
        start = process_time_ns()
        for _ in range(1000):
            model.smooth_into(initial, covariance)
        controls.append((process_time_ns() - start) / 1000)
    for step in range(steps):
        model.predict(dt=1 + step % 2)
        if step % 4:
            model.correct([float(step % 9)])

    means = array("d", [0.0]) * ((steps + 1) * width)
    squares = array("d", [0.0]) * (len(means) * width)
    model.smooth_into(means, squares)
    reference = model.smooth()
    if (list(means) != [x for state in reference for x in state.mean] or
            list(squares) != [x for state in reference for row in state.covariance for x in row]):
        raise ValueError("packed smoothing differs from belief objects")

    kernel = _cpu.track_smooth
    calls = []

    def timed(*args: Any) -> int:
        start = process_time_ns()
        result = kernel(*args)
        calls.append(process_time_ns() - start)
        return result

    for operation, arguments in ((model.smooth, ()), (model.smooth_into, (means, squares))):
        calls.clear()
        cpu, wall = [], []
        with patch.object(_cpu, "track_smooth", timed):
            for _ in range(repeats):
                start = perf_counter_ns()
                before = process_time_ns()
                operation(*arguments)
                cpu.append(process_time_ns() - before)
                wall.append(perf_counter_ns() - start)
        if len(calls) != repeats:
            raise RuntimeError("expected one native call per history")
        outside = 100 * (1 - sum(calls) / sum(cpu))
        cpu.clear()
        wall.clear()
        for _ in range(repeats):
            start = perf_counter_ns()
            before = process_time_ns()
            operation(*arguments)
            cpu.append(process_time_ns() - before)
            wall.append(perf_counter_ns() - start)
        tracemalloc.start()
        try:
            operation(*arguments)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        print(f"{width} dimensions, {operation.__name__}: CPU {median(cpu) / 1000:.1f} us, "
              f"wall {median(wall) / 1000:.1f} us, {(steps + 1) * 1e9 / median(wall):.0f} states/s, "
              f"peak Python allocation {peak} bytes, CPU outside extension "
              f"{outside:.3f}% (instrumented)")
        if arguments:
            print(f"  One-state control {median(controls) / 1000:.3f} us, "
                  f"{100 * median(controls) / median(cpu):.3f}% of packed history CPU")


if __name__ == "__main__":
    print(_cpu.__file__)
    for size in (2, 8):
        measure(size)
