"""Compare world-model output decoding on identical, already computed rates."""

from __future__ import annotations

from array import array
from random import Random
from statistics import median
import sys
from time import perf_counter_ns, process_time_ns
from typing import TYPE_CHECKING, Any
import tracemalloc

from elisa_learn import _cpu
from elisa_learn._credit._buffers import zeros
from elisa_learn.models import WorldModel
from elisa_learn.models._buffers import columns
from elisa_learn.objectives import variances

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import FrameType

    from elisa_learn._types import Floats


def profile(operation: Callable[[], object]) -> tuple[int, int]:
    calls = 0

    def count(frame: FrameType | None, event: str, function: Any) -> None:  # noqa: ANN401 - what the interpreter passes
        nonlocal calls
        if event == "c_call" and function.__module__ == _cpu.__name__:
            calls += 1

    previous = sys.getprofile()
    sys.setprofile(count)
    try:
        operation()
    finally:
        sys.setprofile(previous)
    tracemalloc.start()
    try:
        operation()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return calls, peak


def measure(futures: int, rows: int = 1024, features: int = 8, repeats: int = 9) -> None:
    model = WorldModel(features, actions=2, futures=futures)
    random = Random(22)
    width = model._outputs
    rates = memoryview(array("f", (random.uniform(-4, 4) for _ in range(width * rows))))

    def reference() -> tuple[Floats, Floats, Floats, Floats]:
        if futures == 1:
            means = columns(rates, width, model.state, features)
            spreads = variances(columns(rates, width, model.state + features, features), model.floor)
        else:
            means, spreads = array("f"), array("f")
            for row in range(rows):
                mean, variance = model._expected(rates[row * width:(row + 1) * width])
                means.extend(mean)
                spreads.extend(variance)
        rewards = columns(rates, width, model._reward_at, 1)
        ended = columns(rates, width, model._reward_at + 1, 1)
        _cpu.yes_chances(array("f", ended), ended)
        return means, spreads, rewards, ended

    def packed() -> tuple[Floats, Floats, Floats, Floats]:
        outputs = zeros(rows * features), zeros(rows * features), zeros(rows), zeros(rows)
        if not _cpu.forecast(rates, model._spread_at, model.floor, model._shares, *outputs):
            raise RuntimeError("forecast rejected valid rates")
        return outputs

    if reference() != packed():
        raise AssertionError("forecast values differ")
    timings = {reference: [], packed: []}
    for index in range(repeats):
        for operation in (timings if index % 2 else reversed(timings)):
            start, before = perf_counter_ns(), process_time_ns()
            operation()
            timings[operation].append((process_time_ns() - before, perf_counter_ns() - start))
    for operation, samples in timings.items():
        calls, peak = profile(operation)
        if operation is packed and calls != 1:
            raise RuntimeError(f"expected one native forecast call, observed {calls}")
        cpu, wall = map(median, zip(*samples))
        print(f"{operation.__name__} futures={futures} CPU_us={cpu / 1000:.1f} wall_us={wall / 1000:.1f} "
              f"rows/s={rows * 1e9 / wall:.0f} crossings={calls} peak_python_bytes={peak}")


if __name__ == "__main__":
    print(_cpu.__file__)
    for parts in (1, 4):
        measure(parts)
