"""Compare native signal batches with individual contributions on the same CPU kernels."""

from __future__ import annotations

import argparse
import os
from array import array
from copy import deepcopy
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from elisa_learn import MultilayerGLE, RowTrainer, _cpu
from elisa_learn.objectives import (
    CosineContrast,
    Decorrelation,
    DistanceContrast,
    NormalLikelihood,
    Objectives,
    QuantileError,
    Recognition,
    Sparsity,
    SquaredError,
    TripletContrast,
    VarianceFloor,
)

if TYPE_CHECKING:
    from argparse import Namespace

    from benchmarks._cpu_budget import Budget


def individual(batch: Objectives, rates: memoryview[float], signals: array[float],
               inputs: dict[str, Any]) -> float:
    total = 0.0
    for name in batch:
        member = batch[name]
        contribution = array("f", [0.0]) * len(signals)
        loss = member.add(rates, contribution, **inputs)
        batch.losses[name] = loss
        batch.sizes[name] = _cpu.add_signals(signals, contribution)
        total += member.weight * loss
    return total


def measure(name: str, members: dict[str, Any], rates: memoryview[float], inputs: dict[str, Any], repeats: int,
            entry: str = "add_objectives", *, budget: Budget | None = None) -> None:
    reference = Objectives(**deepcopy(members))
    batch = Objectives(**members)
    if not batch.native_batch:
        raise RuntimeError(f"{name} fell back to individual objectives")
    expected = array("f", [0.02]) * (rates.nbytes // 4)
    actual = expected[:]
    total = individual(reference, rates, expected, inputs)
    result = batch.add(rates, actual, **inputs)
    if (result, actual, batch.losses, batch.sizes) != (total, expected, reference.losses, reference.sizes):
        raise ValueError(f"{name} changed the loss, signals or report")

    cpu, wall = [[], []], [[], []]
    for step in range(4 * repeats):
        mode = (0, 1, 1, 0)[step % 4]
        start = perf_counter_ns()
        before = process_time_ns()
        if mode:
            batch.add(rates, actual, **inputs)
        else:
            individual(reference, rates, expected, inputs)
        cpu[mode].append(process_time_ns() - before)
        wall[mode].append(perf_counter_ns() - start)
    if actual != expected:
        raise ValueError(f"{name} changed accumulated signals")

    # The instrumented run uses the same public entry, including report construction.
    if budget:
        budget.check(name, entry, lambda: batch.add(rates, actual, **inputs), repeats)
        return

    # Keep instrumentation out of the latency comparison.
    kernel = getattr(_cpu, entry)
    calls = []

    def timed(*args: Any) -> float:
        before = process_time_ns()
        value = kernel(*args)
        calls.append(process_time_ns() - before)
        return value

    with patch.object(_cpu, entry, timed):
        before = process_time_ns()
        for _ in range(repeats):
            batch.add(rates, actual, **inputs)
        elapsed = process_time_ns() - before
    if len(calls) != repeats:
        raise RuntimeError(f"{name} expected one native batch call per iteration")
    rows = rates.nbytes // (4 * rates.shape[-1])
    print(f"{name} ({rows} rows), native calls per batch = {len(calls) // repeats}, "
          f"CPU outside {entry} = {100 * (elapsed - sum(calls)) / elapsed:.3f}%")
    for mode, label in enumerate(("individual", "batch")):
        latency = median(wall[mode])
        print(f"  {label:10} CPU {median(cpu[mode]) / 1000:.1f} us, wall {latency / 1000:.1f} us, "
              f"{rows * 1e9 / latency:.0f} rows/s")


def measure_blocks(rates: memoryview[float], repeats: int, budget: Budget | None = None) -> None:
    count, rows, width = rates.shape
    span = rows * width
    serial = Decorrelation(group=4, seed=5)
    batched = deepcopy(serial)
    signals = array("f", [0.02]) * (span * count)
    expected = memoryview(signals[:])
    losses = array("d", [0]) * count
    reference = losses[:]
    data = rates.cast("B")
    times = [[], []]
    for turn in range(2 * repeats):
        for mode in (turn % 2, 1 - turn % 2):
            start = perf_counter_ns()
            if mode:
                batched.add_blocks(rates, signals, losses)
            else:
                for index in range(count):
                    first = index * span
                    block = data[first * 4:(first + span) * 4].cast("f", (rows, width))
                    reference[index] = serial.add(block, expected[first:first + span])
            times[mode].append(perf_counter_ns() - start)
        if reference != losses or expected != memoryview(signals):
            raise ValueError("independent blocks changed losses or signals")
    if budget:
        budget.check("independent blocks", "decorrelate_blocks", lambda: batched.add_blocks(rates, signals, losses), repeats)
        return
    print(f"independent blocks ({count} x {rows} x {width}), median wall per block "
          f"serial {median(times[0]) / count / 1000:.2f} us, batched {median(times[1]) / count / 1000:.2f} us")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=65536)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--cpu-budget", type=int, choices=(1, 5, 10))
    parser.add_argument("--compiler", default=os.environ.get("ELISAC", "elisac-stage1"))
    args = parser.parse_args()
    if args.cpu_budget and args.repeats < 2:
        parser.error("--repeats must include a warm-up and at least one measured sample")
    if min(args.rows, args.repeats) < 1:
        parser.error("rows and repeats must be positive")
    if not args.cpu_budget:
        print(f"CPU extension: {_cpu.__file__}")
        workloads(args)
        return
    from benchmarks import _cpu_budget
    entries = ("add_objectives", "add_sampled_objectives", "add_configured_objectives",
               "add_marked_objectives", "decorrelate_blocks", "practise_rows")
    with TemporaryDirectory() as directory:
        source = Path(__file__).resolve().parents[1] / "src/cpu.elisa"
        extension, clock = _cpu_budget.build(args.compiler, directory, source, "_cpu", entries)
        budget = _cpu_budget.Budget(clock, args.cpu_budget)
        with patch.multiple(_cpu, **{entry: getattr(extension, entry) for entry in entries}):
            workloads(args, budget)
            row_epochs(args.repeats, budget)
        if not budget.passed:
            raise SystemExit(1)


def row_epochs(repeats: int, budget: Budget | None) -> None:
    """Both policies must take the same 24 epochs, including a partial final batch."""
    inputs = array("f", ((i % 31) / 31 for i in range(512 * 3)))
    targets = array("f", ((i % 11) / 11 for i in range(512)))
    objective = SquaredError()
    reference = None
    options: dict[str, Any]
    for name, options in (("all epochs", dict(epochs=24)),
                          ("early stopping", dict(epochs=32, patience=23, min_delta=100.0))):
        trainer = RowTrainer(MultilayerGLE.from_widths(8, [3, 10, 1], seed=1), optimizer="adam", threads=1)
        history = []

        def run() -> None:
            history.append(trainer.fit(inputs, targets, objective, eta=0.001, batch=6, seed=3, **options))

        budget.check("row training, " + name, "practise_rows", run, repeats)
        if any(len(losses) != 24 for losses in history) or trainer.network._adam_steps != repeats * 24 * 86:
            raise RuntimeError("unexpected number of completed epochs or Adam steps")
        result = history, trainer.network.state_dict()
        if reference is not None and result != reference:
            raise RuntimeError("early stopping changed the fixed prefix")
        reference = result


def workloads(args: Namespace, budget: Budget | None = None) -> None:
    size = args.rows * 16
    rates = (
        memoryview(array("f", ((i % 251 - 121) * 0.01 for i in range(size))))
        .cast("B")
        .cast("f", (args.rows, 16))
    )
    targets = array("f", ((i % 19) * 0.02 for i in range(size)))
    measure(
        "supervised",
        {"error": SquaredError(2), "quiet": Sparsity(0.5)},
        rates,
        {"targets": targets},
        args.repeats,
        budget=budget,
    )
    measure(
        "precisions",
        {
            "a": SquaredError(precision=array("f", [0.2]) * 16),
            "b": SquaredError(0.3),
            "c": SquaredError(0.7, precision=targets),
        },
        rates,
        {"targets": targets},
        args.repeats,
        "add_configured_objectives",
        budget=budget,
    )
    measure(
        "groups",
        {"a": Decorrelation(group=2, seed=1), "b": Decorrelation(0.3, group=4, seed=5)},
        rates,
        {},
        args.repeats,
        "add_sampled_objectives",
        budget=budget,
    )
    if size >= 2 * 4096:
        blocks = size // (8 * 256)
        measure_blocks(
            rates.cast("B")[: blocks * 8 * 256 * 4].cast("f", (blocks, 8, 256)), args.repeats, budget=budget
        )
        wide = rates.cast("B")[: size // 4096 * 4096 * 4].cast("f", (size // 4096, 4096))
        shared = Decorrelation(group=4, seed=5)
        measure(
            "shared groups",
            {"first": shared, "second": shared},
            wide,
            {},
            args.repeats,
            "add_sampled_objectives",
            budget=budget,
        )
    if args.rows >= 12:
        steps = args.rows // 12
        sequence = rates.cast("B")[: steps * 12 * 16 * 4].cast("f", (steps, 12, 16))
        measure(
            "contrast",
            {
                "near": TripletContrast(0.4),
                "match": Recognition(0.3),
                "closer": TripletContrast(0.7, margin=0.1),
            },
            sequence,
            {},
            args.repeats,
            budget=budget,
        )
        measure(
            "marked",
            {
                "distance": DistanceContrast(0.4),
                "angle": CosineContrast(0.8, margin=0.2),
                "another": DistanceContrast(0.3, margin=0.5),
            },
            sequence,
            {"alike": array("f", [1.0, 0.0]) * (steps * 3)},
            args.repeats,
            "add_marked_objectives",
            budget=budget,
        )
    measure(
        "variance",
        {"low": VarianceFloor(floor=0.2), "high": VarianceFloor(floor=1.5), "quiet": Sparsity(0.3)},
        rates,
        {},
        args.repeats,
        budget=budget,
    )
    measure(
        "quantiles",
        {"first": QuantileError(4, knee=0.2), "second": QuantileError(4, 0.7, knee=1.2)},
        rates,
        {"targets": targets[: size // 4]},
        args.repeats,
        budget=budget,
    )
    measure(
        "normal",
        {"first": NormalLikelihood(), "second": NormalLikelihood(0.3, even=0.8)},
        rates,
        {"targets": targets[: size // 2]},
        args.repeats,
        budget=budget,
    )


if __name__ == "__main__":
    main()
