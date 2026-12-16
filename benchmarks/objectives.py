"""Compare native signal batches with individual contributions on the same CPU kernels."""
import argparse
from array import array
from copy import deepcopy
from statistics import median
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from elisa_latent_equilibrium import _cpu
from elisa_latent_equilibrium.objectives import (CosineContrast, Decorrelation, DistanceContrast, NormalLikelihood,
                                                Objectives, QuantileError, Sparsity,
                                                Recognition, SquaredError, TripletContrast, VarianceFloor)


def individual(batch, rates, signals, inputs):
    total = 0.0
    for name in batch:
        member = batch[name]
        contribution = array("f", [0.0]) * len(signals)
        loss = member.add(rates, contribution, **inputs)
        batch.losses[name] = loss
        batch.sizes[name] = _cpu.add_signals(signals, contribution)
        total += member.weight * loss
    return total


def measure(name, members, rates, inputs, repeats, entry="add_objectives"):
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

    # Keep instrumentation out of the latency comparison.
    kernel = getattr(_cpu, entry)
    calls = []

    def timed(*args):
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


def measure_blocks(rates, repeats):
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
    print(f"independent blocks ({count} x {rows} x {width}), median wall per block "
          f"serial {median(times[0]) / count / 1000:.2f} us, batched {median(times[1]) / count / 1000:.2f} us")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=65536)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if min(args.rows, args.repeats) < 1:
        parser.error("rows and repeats must be positive")
    print(f"CPU extension: {_cpu.__file__}")
    size = args.rows * 16
    rates = memoryview(array("f", ((i % 251 - 121) * .01 for i in range(size)))).cast("B").cast("f", (args.rows, 16))
    targets = array("f", ((i % 19) * .02 for i in range(size)))
    measure("supervised", dict(error=SquaredError(2), quiet=Sparsity(.5)), rates, dict(targets=targets), args.repeats)
    measure("precisions", dict(a=SquaredError(precision=array("f", [.2]) * 16), b=SquaredError(.3),
                               c=SquaredError(.7, precision=targets)), rates, dict(targets=targets), args.repeats,
            "add_configured_objectives")
    measure("groups", dict(a=Decorrelation(group=2, seed=1), b=Decorrelation(.3, group=4, seed=5)),
            rates, {}, args.repeats, "add_sampled_objectives")
    if size >= 2 * 4096:
        blocks = size // (8 * 256)
        measure_blocks(rates.cast("B")[:blocks * 8 * 256 * 4].cast("f", (blocks, 8, 256)), args.repeats)
        wide = rates.cast("B")[:size // 4096 * 4096 * 4].cast("f", (size // 4096, 4096))
        shared = Decorrelation(group=4, seed=5)
        measure("shared groups", {"first": shared, "second": shared}, wide, {}, args.repeats,
                "add_sampled_objectives")
    if args.rows >= 12:
        steps = args.rows // 12
        sequence = rates.cast("B")[:steps * 12 * 16 * 4].cast("f", (steps, 12, 16))
        measure("contrast", dict(near=TripletContrast(.4), match=Recognition(.3),
                                 closer=TripletContrast(.7, margin=.1)), sequence, {}, args.repeats)
        measure("marked", dict(distance=DistanceContrast(.4), angle=CosineContrast(.8, margin=.2),
                               another=DistanceContrast(.3, margin=.5)), sequence,
                dict(alike=array("f", [1., 0.]) * (steps * 3)), args.repeats, "add_marked_objectives")
    measure("variance", dict(low=VarianceFloor(floor=.2), high=VarianceFloor(floor=1.5), quiet=Sparsity(.3)),
            rates, {}, args.repeats)
    measure("quantiles", dict(first=QuantileError(4, knee=.2), second=QuantileError(4, .7, knee=1.2)),
            rates, dict(targets=targets[:size // 4]), args.repeats)
    measure("normal", dict(first=NormalLikelihood(), second=NormalLikelihood(.3, even=.8)),
            rates, dict(targets=targets[:size // 2]), args.repeats)


if __name__ == "__main__":
    main()
