"""Compare synchronized CPU and GPU regression on the same host."""

from __future__ import annotations

import argparse
from array import array
import os
import platform
from random import Random
from statistics import median
from time import perf_counter
from typing import TYPE_CHECKING, Any
import tracemalloc

from elisa_learn import DenseGLE, MultilayerGLE

if TYPE_CHECKING:
    from elisa_learn._types import Device


def measure(device: Device, batch: int, widths: tuple[int, int, int], steps: int, profile: bool = False) -> None:
    random = Random(177)
    reference = MultilayerGLE(DenseGLE(batch, width, outputs,
                                       [random.uniform(-.05, .05) for _ in range(width * outputs)])
                              for width, outputs in zip(widths, widths[1:])).state_dict()

    def chunk(width: int, scale: float) -> memoryview[float]:
        data = array("f", (random.uniform(-scale, scale) for _ in range(steps * batch * width)))
        return memoryview(data.tobytes()).cast("f", (steps, batch, width))

    inputs, targets = chunk(widths[0], 1.), chunk(widths[-1], .1)
    started = perf_counter()
    trainer = MultilayerGLE.from_state_dict(reference, device=device)
    options: dict[str, Any] = dict(dt=.25, tau_m=2., tau_r=1., eta=1e-4, vectorized=device == "cpu")
    trainer.train(inputs, targets, **options)
    first = perf_counter() - started
    timings, execution = [], []
    for _ in range(9):
        started = perf_counter()
        trainer.train(inputs, targets, **options)
        timings.append(perf_counter() - started)
        if trainer.device_metrics is not None:
            execution.append(trainer.device_metrics["seconds"])
    elapsed = median(timings)
    print(f"{device=} {batch=} {widths=} {steps=} first {first * 1000:.2f} ms, "
          f"median {elapsed * 1000:.2f} ms "
          f"[{min(timings) * 1000:.2f}, {max(timings) * 1000:.2f}], "
          f"{steps * batch / elapsed:,.0f} samples/s")
    if execution:
        print(f"  GPU {median(execution) * 1000:.2f} ms, "
              f"{trainer.device_metrics['allocated_bytes'] / 1024:.1f} KiB allocated")

    tracemalloc.start()
    trainer.train(inputs, targets, **options)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"  {peak / 1024:.1f} KiB peak traced Python allocations (excluding prepared model and inputs)")
    if profile and device != "cpu":
        previous = os.environ.get("ELISA_GPU_PROFILE")
        os.environ["ELISA_GPU_PROFILE"] = "1"
        try:
            trainer.train(inputs, targets, **options)
        finally:
            if previous is None:
                del os.environ["ELISA_GPU_PROFILE"]
            else:
                os.environ["ELISA_GPU_PROFILE"] = previous
        forward, feedback, learning = trainer.device_metrics["phase_seconds"]
        print(f"  first-step GPU phase timing in µs, forward {forward * 1e6:.1f}, "
              f"feedback {feedback * 1e6:.1f}, parameter update {learning * 1e6:.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("devices", nargs="+", choices=("cpu", "metal", "cuda", "rocm"))
    parser.add_argument("--phases", action="store_true", help="profile three GPU phases after timing throughput")
    parser.add_argument("--sweep", action="store_true", help="measure the 256 → 384 → 64 model across batch sizes")
    args = parser.parse_args()
    print(platform.platform(), platform.python_version())
    workloads = ((2, (2, 3, 1), 128), (32, (256, 384, 64), 32),
                 (128, (512, 768, 128), 12))
    if args.sweep:
        workloads = tuple((batch, (256, 384, 64), 32) for batch in (1, 2, 4, 8, 16, 32, 64))
    for batch, widths, steps in workloads:
        for device in args.devices:
            measure(device, batch, widths, steps, profile=args.phases)


if __name__ == "__main__":
    main()
