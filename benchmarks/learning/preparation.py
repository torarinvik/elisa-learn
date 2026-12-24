"""Sustained host preparation controls for shuffled fitting and kept examples."""

from __future__ import annotations

from array import array
from random import Random
from statistics import median
from time import perf_counter_ns
from typing import TYPE_CHECKING
import tracemalloc

from benchmarks import _library_budget
from elisa_learn import MultilayerGLE

if TYPE_CHECKING:
    from ctypes import CDLL

    from elisa_learn import FitHistory
    from .._cpu_budget import Budget


class _FittedInPython(MultilayerGLE):
    """A network that `fit` asks to train on every pass, as it does with every subclass."""


def measure_fit(batch: int, widths: tuple[int, int, int], steps: int, budget: Budget, clocks: CDLL) -> None:
    """Include preparation of both sides of every shuffled, repeated epoch, which counts as time outside the training."""
    random = Random(177)

    def frames(width: int) -> memoryview[float]:
        data = array("f", (random.uniform(-.1, .1) for _ in range(steps * batch * width)))
        return memoryview(data.tobytes()).cast("f", (steps, batch, width))

    inputs, targets = frames(widths[0]), frames(widths[-1])

    def run(model: _FittedInPython) -> FitHistory:
        return model.fit(inputs, targets, dt=.25, tau_m=2., tau_r=1., eta=.0001, threads=1,
                         epochs=2, shuffle=True, hold=2, seed=177, repeat=3)

    def network() -> _FittedInPython:
        return _FittedInPython.from_widths(batch, widths, seed=177)

    reference, traced = network(), network()
    expected, results, durations = [], [], []
    for _ in range(5):
        start = perf_counter_ns()
        expected.append(run(reference))
        durations.append(perf_counter_ns() - start)
    label = f"shuffled fit {batch=} {widths=} {steps=}"
    with _library_budget.timed(clocks):
        measured = network()
        # Each epoch trains once, on frames that were put in order and repeated for it.
        budget.check(label, "learner_fit", lambda: results.append(run(measured)), len(expected),
                     expected_calls={"learner_fit": 1, "networks_run": 2}, own_thread=True)
    if results != expected or measured.state_dict() != reference.state_dict():
        raise RuntimeError(f"instrumentation changed {label} losses or network state")
    tracemalloc.start()
    try:
        first = run(traced)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    if first != expected[0]:
        raise RuntimeError(f"allocation tracing changed {label} losses")
    print(f"  {label} installed wall ns {durations}, {6e9 * batch * steps / median(durations):.1f} rows/s, "
          f"first fit peak traced bytes {peak}")
