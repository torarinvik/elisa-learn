"""Score fixed FP32 forecasts, excluding network inference and candidate generation."""

from __future__ import annotations

from array import array
from math import prod
from random import Random
from statistics import median
from time import perf_counter_ns, process_time_ns
from types import SimpleNamespace

from elisa_learn import _cpu
from elisa_learn.models import BeliefPlanner, Imagined


def measure(members: int, caution: float, curiosity: float, steps: int = 16, count: int = 128, features: int = 8,
            repeats: int = 9) -> None:
    random = Random(7)

    def frame(*shape: object) -> memoryview[float]:
        values = array("f", (random.random() for _ in range(prod(shape))))
        return memoryview(values).cast("B").cast("f", shape)

    def predictor() -> SimpleNamespace:
        forecast = Imagined(frame(steps, count, features), frame(steps, count, features),
                            frame(steps, count), frame(steps, count))
        return SimpleNamespace(imagine=lambda plans: forecast)

    planner = BeliefPlanner([predictor() for _ in range(members)], gamma=0.93,
                            caution=caution, curiosity=curiosity)
    plans = range(count)
    scores = array("d", [0.0]) * count
    expected = planner.scores(plans)
    planner.scores_into(plans, scores)
    if scores.tolist() != expected:
        raise RuntimeError("buffer and list interfaces disagree")

    for method, args in ((planner.scores, (plans,)), (planner.scores_into, (plans, scores))):
        timings = []
        for _ in range(repeats):
            start, before = perf_counter_ns(), process_time_ns()
            method(*args)
            timings.append((process_time_ns() - before, perf_counter_ns() - start))
        cpu, wall = map(median, zip(*timings))
        print(f"{method.__name__} models={members} caution={caution} curiosity={curiosity} "
              f"CPU_us={cpu / 1000:.1f} wall_us={wall / 1000:.1f} plans/s={count * 1e9 / wall:.0f}")


if __name__ == "__main__":
    print(_cpu.__file__)
    measure(1, 0, 0)
    measure(4, 0.3, 0)
    measure(4, 0.3, 0.2)
