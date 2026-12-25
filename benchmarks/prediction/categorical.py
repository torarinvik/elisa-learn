"""Compare elapsed categorical prediction with one call for each step."""

from __future__ import annotations

import argparse
from array import array
from ctypes import CDLL, c_uint64
from functools import partial
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
from typing import TYPE_CHECKING
import tracemalloc

from benchmarks._library_budget import build, timed
from elisa_learn.estimation import CategoricalFilter

if TYPE_CHECKING:
    from collections.abc import Callable


def measure(clocks: CDLL, states: int, steps: int, repeats: int) -> None:
    transition = [[0.75 if row == column else 0.25 / (states - 1) for column in range(states)]
                  for row in range(states)]
    prior = array("d", [1.0] + [0.0] * (states - 1))
    model, single = (CategoricalFilter(transition, [[1.0]] * states, prior=prior) for _ in range(2))

    def individual() -> None:
        for _ in range(steps):
            single.predict()

    def elapsed() -> None:
        model.predict(dt=steps)

    def reset() -> None:
        single.reset()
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
        if iteration % 2 and model.belief() != single.belief():
            raise ValueError("elapsed prediction differs from single steps")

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

    reset()
    print(f"  CPU outside the library {outside(clocks, elapsed, repeats, 1):.3f}%, one call per prediction")


def outside(clocks: CDLL, run: Callable[[], object], repeats: int, calls: int) -> float:
    """The share of the CPU time that is not the library's, where each run calls it so often."""
    clocks.learn_elapsed.restype = clocks.learn_calls.restype = c_uint64
    native, before = clocks.learn_elapsed(), clocks.learn_calls()
    start = process_time_ns()
    for _ in range(repeats):
        run()
    duration = process_time_ns() - start
    if clocks.learn_calls() - before != calls * repeats:
        raise RuntimeError(f"expected {calls} native calls per run")
    return 100 * (1 - (clocks.learn_elapsed() - native) / duration)


def measure_smoothing(clocks: CDLL, states: int, steps: int, repeats: int) -> None:
    transition = [[0.75 if i == j else 0.25 / (states - 1) for j in range(states)] for i in range(states)]
    model = CategoricalFilter(transition, [[0.2, 0.8] if i % 2 else [0.8, 0.2] for i in range(states)])
    observations = ([None, 0, 1, 0] * ((steps + 3) // 4))[:steps]
    codes = array("I", (0 if value is None else value + 1 for value in observations))
    rows = array("d", [0.0]) * (states * steps)
    expected = model.smooth(observations)
    model.smooth_into(codes, rows)
    if any(value != rows[i * states + j] for i, row in enumerate(expected) for j, value in enumerate(row)):
        raise ValueError("packed smoothing differs from ordinary smoothing")

    for operation, arguments in ((model.smooth, (observations,)), (model.smooth_into, (codes, rows))):
        start = perf_counter_ns()
        before = process_time_ns()
        for _ in range(repeats):
            operation(*arguments)
        duration = process_time_ns() - before
        elapsed = perf_counter_ns() - start
        # Starting over is a call of its own.
        share = outside(clocks, partial(operation, *arguments), repeats, 2)
        print(f"  {operation.__name__} CPU {duration / repeats / 1000:.1f} us, "
              f"{steps * repeats * 1e9 / elapsed:.0f} rows/s, "
              f"CPU outside the library {share:.3f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=16384)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if min(args.steps, args.repeats) < 1:
        parser.error("steps and repeats must be positive")
    with TemporaryDirectory() as folder:
        library = build(folder)
        with timed(library):
            for states in (2, 16):
                measure(library, states, args.steps, args.repeats)
                measure_smoothing(library, states, args.steps, args.repeats)


if __name__ == "__main__":
    main()
