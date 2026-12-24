"""CPU accounting for compact outcome training."""

from __future__ import annotations

from array import array
from statistics import median
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any
import tracemalloc

from benchmarks import _library_budget
from elisa_learn import OutcomeSuccessor, SuccessorEvent

if TYPE_CHECKING:
    from collections.abc import Callable
    from ctypes import CDLL

    from benchmarks._cpu_budget import Budget


def _measure(label: str, rows: int, run: Callable[[], object], verify: Callable[[], object] | None = None) -> None:
    durations = []
    for _ in range(5):
        start = perf_counter_ns()
        run()
        durations.append(perf_counter_ns() - start)
    if verify is not None:
        verify()
    tracemalloc.start()
    try:
        run()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    print(f"  {label} installed wall ns {durations}, {1e9 * rows / median(durations):.1f} rows/s, peak traced bytes {peak}")


def measure_outcomes(budget: Budget, clocks: CDLL) -> None:
    steps, batch = 1024, 32
    catalog = tuple(SuccessorEvent((float(i),)) for i in range(8))
    schema = tuple((catalog[i], catalog[i + 3]) for i in range(5))
    actions = [[None if i % 6 == 5 else i % 6 for i in range(t, t + batch)] for t in range(steps)]
    events = [[None if a is None else schema[a][t % 2] for a in row] for t, row in enumerate(actions)]
    frames = memoryview(array("f", [0.25, 0.5, -0.25]) * (steps * batch)).cast("B").cast("f", (steps, batch, 3))

    def model() -> OutcomeSuccessor:
        return OutcomeSuccessor.from_widths(batch, 3, (8,), schema, seed=17, dt=.125, tau_m=.625, tau_r=.375)

    reference = model()
    log = reference.encode(actions, events)
    options: dict[str, Any] = dict(block=128, eta=.003, start=True)
    # Use the iterator adapter as an independent reference for schema identity matching.
    expected = [reference.train_blocks(frames, iter(actions), iter(events), **options) for _ in range(6)]
    for encoded in (False, True):
        label = f"CPU outcome training {encoded=}"
        args = (frames, log) if encoded else (frames, actions, events)
        installed = model()
        installed_losses = [installed.train_blocks(*args, **options)]

        def verify() -> None:
            if installed_losses != expected or installed.predictor.network.state_dict() != reference.predictor.network.state_dict():
                raise RuntimeError(f"installed {label} diverged from raw training")

        _measure(label, steps * batch, lambda: installed_losses.append(installed.train_blocks(*args, **options)), verify)
        with _library_budget.timed(clocks):
            measured = model()
            losses = [measured.train_blocks(*args, **options)]
            budget.check(label, "successor_learn", lambda: losses.append(measured.train_blocks(*args, **options)), 5)
        if losses != expected or measured.predictor.network.state_dict() != reference.predictor.network.state_dict():
            raise RuntimeError(f"{label} diverged from raw training")
