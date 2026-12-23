"""Compare elapsed categorical prediction with repeated single-step native calls."""

from __future__ import annotations

import argparse
from array import array
from statistics import median
from time import perf_counter_ns, process_time_ns
from typing import Any
import tracemalloc
from unittest.mock import patch

from elisa_learn import _cpu
from elisa_learn.estimation import CategoricalFilter


def measure(states: int, steps: int, repeats: int) -> None:
    transition = [[0.75 if row == column else 0.25 / (states - 1) for column in range(states)]
                  for row in range(states)]
    prior = array("d", [1.0] + [0.0] * (states - 1))
    matrix = array("d", (value for row in transition for value in row))
    model = CategoricalFilter(transition, [[1.0]] * states, prior=prior)
    expected = prior[:]

    def individual() -> None:
        for _ in range(steps):
            _cpu.advance_belief(expected, matrix)

    def elapsed() -> None:
        model.predict(dt=steps)

    def reset() -> None:
        expected[:] = prior
        model.reset()

    cpu, wall = [[], []], [[], []]
    for iteration in range(4 * repeats):
        mode = (0, 1, 1, 0)[iteration % 4]
        run = elapsed if mode else individual
        start = perf_counter_ns()
        before = process_time_ns()
        run()
        cpu[mode].append(process_time_ns() - before)
        wall[mode].append(perf_counter_ns() - start)
        if iteration % 2 and model.belief().probabilities != tuple(expected):
            raise ValueError("elapsed prediction differs from the single-step kernel")

    print(f"{states} states, {steps} transitions")
    for mode, run in enumerate((individual, elapsed)):
        reset()
        tracemalloc.start()
        try:
            run()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        latency = median(wall[mode])
        print(f"  {run.__name__:10} CPU {median(cpu[mode]) / 1000:.1f} us, wall {latency / 1000:.1f} us, "
              f"{steps * 1e9 / latency:.0f} transitions/s, peak Python allocation {peak} bytes")

    calls = []
    kernel = _cpu.advance_belief_steps

    def timed(*args: Any) -> bool:
        start = process_time_ns()
        result = kernel(*args)
        calls.append(process_time_ns() - start)
        return result

    reset()
    with patch.object(_cpu, "advance_belief_steps", timed):
        start = process_time_ns()
        for _ in range(repeats):
            elapsed()
        duration = process_time_ns() - start
    if len(calls) != repeats:
        raise RuntimeError("expected one native call per prediction")
    print(f"  CPU outside extension {100 * (duration - sum(calls)) / duration:.3f}%, one call per prediction")


def measure_smoothing(states: int, steps: int, repeats: int) -> None:
    transition = [[0.75 if i == j else 0.25 / (states - 1) for j in range(states)] for i in range(states)]
    model = CategoricalFilter(transition, [[0.2, 0.8] if i % 2 else [0.8, 0.2] for i in range(states)])
    observations = ([None, 0, 1, 0] * ((steps + 3) // 4))[:steps]
    codes = array("I", (0 if value is None else value + 1 for value in observations))
    rows = array("d", [0.0]) * (states * steps)
    expected = model.smooth(observations)
    model.smooth_into(codes, rows)
    if any(value != rows[i * states + j] for i, row in enumerate(expected) for j, value in enumerate(row)):
        raise ValueError("packed smoothing differs from ordinary smoothing")

    kernel = _cpu.smooth_situations
    calls = []

    def timed(*args: Any) -> int:
        start = process_time_ns()
        result = kernel(*args)
        calls.append(process_time_ns() - start)
        return result

    for operation, arguments in ((model.smooth, (observations,)), (model.smooth_into, (codes, rows))):
        calls.clear()
        with patch.object(_cpu, "smooth_situations", timed):
            start = perf_counter_ns()
            before = process_time_ns()
            for _ in range(repeats):
                operation(*arguments)
            duration = process_time_ns() - before
            elapsed = perf_counter_ns() - start
        if len(calls) != repeats:
            raise RuntimeError("expected one native call per sequence")
        print(f"  {operation.__name__} CPU {duration / repeats / 1000:.1f} us, "
              f"{steps * repeats * 1e9 / elapsed:.0f} rows/s, "
              f"CPU outside extension {100 * (duration - sum(calls)) / duration:.3f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=16384)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if min(args.steps, args.repeats) < 1:
        parser.error("steps and repeats must be positive")
    print(f"CPU extension: {_cpu.__file__}")
    for states in (2, 16):
        measure(states, args.steps, args.repeats)
        measure_smoothing(states, args.steps, args.repeats)


if __name__ == "__main__":
    main()
