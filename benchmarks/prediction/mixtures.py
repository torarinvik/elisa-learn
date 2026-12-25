"""Compare trust reduction on identical precomputed member log likelihoods."""

from __future__ import annotations

from array import array
from ctypes import CDLL, c_uint64
from random import Random
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
from typing import TYPE_CHECKING
import tracemalloc

from benchmarks._library_budget import build, timed
from elisa_learn.estimation import MixtureEstimator

if TYPE_CHECKING:
    from collections.abc import Callable


def measure(clocks: CDLL, count: int = 4, steps: int = 8192, repeats: int = 7, *, block: int | None = None) -> None:
    width = steps if block is None else block
    if width <= 0 or steps % width:
        raise ValueError("require complete blocks")
    random = Random(17)
    rows = array("d", (-random.random() for _ in range(count * steps)))
    switch = 0.0123
    work, one = array("d", [0]) * count, array("d", [0])
    reference = array("d", [0]) * steps
    scores = reference[:]
    mixture, single = (MixtureEstimator([None] * count, switch=switch) for _ in range(2))

    def scalar() -> None:
        for step in range(steps):
            batch, offset = divmod(step, width)
            for member in range(count):
                work[member] = rows[(batch * count + member) * width + offset]
            single.combine_into(work, one)
            reference[step] = one[0]

    def packed() -> None:
        mixture.combine_into(rows, scores, block=block)

    bound = MixtureEstimator([None] * count, switch=switch)
    output = scores[:]
    prepared = bound.prepare_combination(rows, output, block=block)

    def sample(call: Callable[[], object]) -> tuple[int, int]:
        start = perf_counter_ns()
        cpu = process_time_ns()
        call()
        return process_time_ns() - cpu, perf_counter_ns() - start

    def verify() -> None:
        if scores != reference or output != reference or mixture.trust != single.trust or bound.trust != mixture.trust:
            raise AssertionError("batched trust or evidence differs from repeated updates")

    def crossings(call: Callable[[], object]) -> int:
        clocks.learn_calls.restype = c_uint64
        before = clocks.learn_calls()
        call()
        return clocks.learn_calls() - before

    counts = {call: crossings(call) for call in (scalar, packed, prepared)}
    if counts != {scalar: steps, packed: 1, prepared: 1}:
        raise RuntimeError("unexpected native call counts")
    verify()
    timings = {call: [] for call in counts}
    for index in range(repeats):
        for call in (counts if index % 2 else reversed(counts)):
            timings[call].append(sample(call))
        verify()
    print(f"members={count} steps={steps} block={width} precomputed float64 rows")
    for call in counts:
        cpu, wall = map(median, zip(*timings[call]))
        tracemalloc.start()
        try:
            call()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        label = "prepared" if call is prepared else call.__name__
        print(f"{label} cpu_us={cpu / 1000:.1f} wall_us={wall / 1000:.1f} "
              f"steps/s={steps * 1e9 / wall:.0f} crossings={counts[call]} python_peak_bytes={peak}")
    verify()

    # Include validation, scratch reuse, binding and one actual update.
    # This control estimates fixed overhead, not Python CPU attribution.
    control = MixtureEstimator([None] * count, switch=switch)
    row = array("d", [0]) * count
    result = array("d", [0])
    control.combine_into(row, result)
    controls = []
    for _ in range(repeats):
        start = process_time_ns()
        for _ in range(256):
            control.combine_into(row, result)
        controls.append((process_time_ns() - start) / 256)
    batch = median(cpu for cpu, _ in timings[packed])
    print(f"one_step_us={median(controls) / 1000:.3f} control/batch={100 * median(controls) / batch:.3f}%")


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        library = build(folder)
        with timed(library):
            measure(library)
            measure(library, 2, 1024, block=1024)
            measure(library, 2, 8192, block=1024)
