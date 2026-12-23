"""Compare packed and callback particle sequences with identical supplied increments."""

from __future__ import annotations

from array import array
from math import log, pi
from random import Random
from statistics import median
from time import perf_counter_ns, process_time_ns

from elisa_learn import _cpu
from elisa_learn.estimation import ParticleFilter, ParticleWalk


def measure(renew: float, count: int = 1024, steps: int = 512, repeats: int = 5) -> None:
    initial = [(i % 4) * 0.01 for i in range(count)]
    increments = array("d", [0.001]) * (count * steps)
    readings = array("d", [0.25]) * steps
    random = Random(0)
    draws = array("d", (random.random() for _ in readings))
    scores = array("d", [0.0]) * steps
    empty, output = array("d"), array("d")
    baseline, packed, elapsed, controls = [], [], [], []
    normalizer = -0.5 * log(2 * pi)
    for _ in range(repeats):
        reference = ParticleFilter([(x,) for x in initial],
                                   lambda state, action, *_: (state[0] + next(action),),
                                   lambda y, state: normalizer - 0.5 * (y - state[0]) ** 2,
                                   renew=renew, seed=0)
        model = ParticleWalk(initial, variance=1.0, renew=renew)
        start = process_time_ns()
        actions = iter(increments)
        expected = []
        for reading in readings:
            reference.predict(actions)
            expected.append(reference.correct(reading))
        baseline.append(process_time_ns() - start)
        wall = perf_counter_ns()
        start = process_time_ns()
        model.filter_into(increments, readings, draws, scores)
        packed.append(process_time_ns() - start)
        elapsed.append(perf_counter_ns() - wall)
        for score, target in zip(scores, expected, strict=True):
            if not abs(score - target) < 1e-12:
                raise ValueError("particle likelihood mismatch")
        for (state, weight), (guess, prior) in zip(model.guesses, reference.guesses, strict=True):
            if state != guess[0] or not abs(weight - prior) < 1e-12:
                raise ValueError("particle state or weight mismatch")
        start = process_time_ns()
        for _ in range(1000):
            model.filter_into(empty, empty, empty, output)
        controls.append((process_time_ns() - start) / 1000)
    print(f"{count} particles x {steps} steps, renew={renew}, median CPU "
          f"{median(baseline) / 1e6:.2f} ms callback, {median(packed) / 1e6:.2f} ms packed, "
          f"{count * steps * 1e9 / median(elapsed):.0f} particle steps/s, "
          f"empty call {median(controls):.0f} ns")


if __name__ == "__main__":
    print(_cpu.__file__)
    for threshold in (0.5, 1.0):
        measure(threshold)
