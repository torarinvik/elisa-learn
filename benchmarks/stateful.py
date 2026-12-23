"""Compare statically known and dynamically selected objectives on the same batches."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from array import array
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    from benchmarks._cpu_budget import Budget


def build(compiler: str, directory: str) -> ModuleType:
    binary = Path(directory) / ("stateful.pyd" if sys.platform == "win32" else "stateful.so")
    source = Path(__file__).with_suffix(".elisa")
    subprocess.run([compiler, "-Wnever-leak=strict", "-fstrict-fp", "-O2", "-emit", "pymodule-so", "-o", binary, source],
                   check=True, env={**os.environ, "PYTHON_BIN": sys.executable})
    spec = spec_from_file_location("stateful", binary)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def measure(evaluate: Callable[..., Any], batches: int, rows: int, repeats: int,
            timed: tuple[ModuleType, Budget] | None = None, *, entry: str = "evaluate") -> None:
    rates = array("f", ((i % 251 - 121) * .01 for i in range(batches * rows)))
    signals = array("f", [0]) * len(rates)
    scratch = array("f", [0]) * rows
    totals = array("d", [0]) * batches
    losses = array("d", [0]) * (3 * batches)
    sizes = array("d", [0]) * len(losses)

    def run(dynamic: bool) -> None:
        if not evaluate(dynamic, rates, signals, scratch, totals, losses, sizes):
            raise RuntimeError("native batch rejected")

    run(False)
    outputs = signals, totals, losses, sizes
    reference = tuple(buffer.tobytes() for buffer in outputs)

    def clear_outputs() -> None:
        for buffer in outputs:
            buffer[:] = array(buffer.typecode, [float("nan")]) * len(buffer)

    clear_outputs()
    run(True)
    if reference != tuple(buffer.tobytes() for buffer in outputs):
        raise ValueError("dispatch changed the signals or reports")
    if timed:
        extension, budget = timed
        instrumented = getattr(extension, entry)
        for dynamic, name in enumerate(("direct", "dynamic")):
            def checked(dynamic: int = dynamic) -> None:
                if not instrumented(bool(dynamic), rates, signals, scratch, totals, losses, sizes):
                    raise RuntimeError("instrumented native batch rejected")
            clear_outputs()
            checked()
            if reference != tuple(buffer.tobytes() for buffer in outputs):
                raise ValueError("instrumented objective changed signals or reports")
            budget.check(name, entry, checked, repeats)
    del reference

    cpu = [[], []]
    wall = [[], []]
    for sample in range(repeats):
        for dynamic in (False, True) if sample % 2 == 0 else (True, False):
            start = perf_counter_ns()
            before = process_time_ns()
            run(dynamic)
            cpu[dynamic].append(process_time_ns() - before)
            wall[dynamic].append(perf_counter_ns() - start)
    print(f"{batches} batches x {rows} rows, three terms per batch, {len(scratch) * scratch.itemsize} scratch bytes")
    for mode, name in enumerate(("direct", "dynamic")):
        print(f"  {name:7} {median(cpu[mode]) / batches:.1f} ns CPU/batch, "
              f"{median(wall[mode]) / batches:.1f} ns wall/batch, "
              f"{len(rates) * 1e9 / median(wall[mode]):.0f} rows/s")
    if any(elapsed <= 0 for samples in cpu for elapsed in samples):
        print("  paired CPU ratio unavailable (sample below clock resolution)")
    else:
        print(f"  paired CPU ratio {median(d / s for s, d in zip(*cpu)):.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default=os.environ.get("ELISAC", "elisac-stage1"))
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--batches", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--cpu-budget", type=int, choices=(1, 5, 10))
    parser.add_argument("--mixed", action="store_true", help="repeat a stateful term around a read-only term")
    args = parser.parse_args()
    if args.cpu_budget and args.repeats < 2:
        parser.error("--repeats must include a warm-up and at least one measured sample")
    if min(args.rows, args.batches, args.repeats) < 1:
        parser.error("rows, batches and repeats must be positive")
    with TemporaryDirectory() as directory:
        entry = "evaluate_mixed" if args.mixed else "evaluate"
        evaluate = getattr(build(args.compiler, directory), entry)
        print(f"native entry: {entry}")
        timed = None
        if args.cpu_budget:
            from benchmarks import _cpu_budget
            extension, clock = _cpu_budget.build(args.compiler, directory, Path(__file__).with_suffix(".elisa"),
                                                  "stateful", (entry,), strict=True)
            timed = extension, _cpu_budget.Budget(clock, args.cpu_budget)
        measure(evaluate, args.batches, args.rows, args.repeats, timed, entry=entry)
        if timed and not timed[1].passed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
