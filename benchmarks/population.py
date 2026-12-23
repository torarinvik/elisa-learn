"""Time a population of small networks against the number of networks trained together."""

from __future__ import annotations

import argparse
from array import array
import os
from pathlib import Path
import platform
import tracemalloc
from tempfile import TemporaryDirectory
from unittest.mock import patch
from random import Random
from statistics import median
from time import perf_counter
from typing import TYPE_CHECKING, Any

from elisa_learn import DenseGLE, GLEPopulation, MultilayerGLE

if TYPE_CHECKING:
    from elisa_learn._types import Device


def network(random: Random, batch: int, widths: tuple[int, ...]) -> MultilayerGLE:
    return MultilayerGLE(DenseGLE(batch, width, outputs,
                                  [random.uniform(-.05, .05) for _ in range(width * outputs)])
                         for width, outputs in zip(widths, widths[1:]))


def measure(device: Device, networks: int, batch: int, widths: tuple[int, ...], steps: int) -> None:
    random = Random(177)

    def chunks(width: int, scale: float) -> memoryview[float]:
        data = array("f", (random.uniform(-scale, scale)
                           for _ in range(networks * steps * batch * width)))
        return memoryview(data.tobytes()).cast("f", (networks, steps, batch, width))

    population = GLEPopulation((network(random, batch, widths) for _ in range(networks)),
                               device=device)
    inputs, targets = chunks(widths[0], 1.), chunks(widths[-1], .1)
    options: dict[str, Any] = dict(dt=.25, tau_m=2., tau_r=1., eta=1e-4)
    population.train(inputs, targets, **options)
    timings, execution = [], []
    for _ in range(7):
        started = perf_counter()
        population.train(inputs, targets, **options)
        timings.append(perf_counter() - started)
        if population.device_metrics is not None:
            execution.append(population.device_metrics["seconds"])
    step = median(timings) / steps
    on_device = f", {median(execution) / steps / networks * 1e6:8.2f} of them on the GPU" if execution else ""
    print(f"{device=} {networks=:5d} {batch=} {widths=}: {step * 1e6:9.1f} µs per step, "
          f"{step / networks * 1e6:8.2f} µs per network step{on_device}")


def measure_fit(compiler: str, limit: int) -> int:
    """Charge two shuffled epochs, including chunk preparation and all model updates."""
    from benchmarks import _cpu_budget
    from elisa_learn import _cpu

    entries = ("epoch_order_from_seed", "shuffled_chunk", "train_population")
    source = Path(__file__).resolve().parents[1] / "src/cpu.elisa"
    with TemporaryDirectory() as directory:
        extension, clock = _cpu_budget.build(compiler, directory, source, "_cpu", entries)
        budget = _cpu_budget.Budget(clock, limit)
        for count, batch, widths, steps, chunk in ((4, 2, (2, 3, 1), 4096, None),
                                                  (8, 8, (16, 24, 4), 1024, 1001)):
            def population() -> GLEPopulation:
                rng = Random(177)
                return GLEPopulation((network(rng, batch, widths) for _ in range(count)), device="cpu")

            random = Random(3692)

            def frames(width: int) -> memoryview[float]:
                values = array("f", (random.uniform(-.1, .1) for _ in range(count * steps * batch * width)))
                return memoryview(values.tobytes()).cast("f", (count, steps, batch, width))

            inputs, targets = frames(widths[0]), frames(widths[-1])

            def run(model: GLEPopulation) -> object:
                return model.fit(inputs, targets, dt=.25, tau_m=2., tau_r=1., eta=.0001, threads=1,
                                 epochs=2, shuffle=True, hold=2, seed=177, repeat=3, chunk_steps=chunk)

            reference, measured = population(), population()
            expected, results, durations = [], [], []
            for _ in range(6):
                start = perf_counter()
                expected.append(run(reference))
                durations.append(perf_counter() - start)
            label = f"population fit {count=} {batch=} {widths=} {steps=} {chunk=}"
            chunks = 1 if chunk is None else (steps * 3 + chunk - 1) // chunk
            calls = {"epoch_order_from_seed": 2, "shuffled_chunk": 2 * chunks * count, "train_population": 2 * chunks}
            with patch.multiple(_cpu, **{entry: getattr(extension, entry) for entry in entries}):
                budget.check(label, "train_population", lambda: results.append(run(measured)), len(expected),
                             expected_calls=calls)
            if results != expected or measured.state_dicts() != reference.state_dicts():
                raise RuntimeError(f"instrumentation changed {label} losses or network state")
            traced = population()
            tracemalloc.start()
            try:
                first = run(traced)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            if first != expected[0]:
                raise RuntimeError(f"allocation tracing changed {label} losses")
            print(f"  {label} installed seconds {durations}, "
                  f"{6 * count * batch * steps / median(durations):.1f} rows/s, first fit peak traced bytes {peak}")
        return 0 if budget.passed else 1


def main() -> int | None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("devices", nargs="+", choices=("cpu", "metal", "cuda", "rocm"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--networks", type=int, nargs="+", default=(1, 4, 16, 64, 256))
    mode.add_argument("--cpu-budget", type=int, choices=(1, 5, 10))
    parser.add_argument("--compiler", default=os.environ.get("ELISAC", "elisac-stage1"))
    args = parser.parse_args()
    if args.cpu_budget is not None:
        if args.devices != ["cpu"]:
            parser.error("--cpu-budget requires cpu alone")
        return measure_fit(args.compiler, args.cpu_budget)
    print(platform.platform(), platform.python_version())
    for batch, widths, steps in ((16, (8, 16, 4), 64), (100, (1, 8, 8, 8, 8, 8, 8, 10), 32)):
        for device in args.devices:
            for networks in args.networks:
                measure(device, networks, batch, widths, steps)


if __name__ == "__main__":
    raise SystemExit(main())
