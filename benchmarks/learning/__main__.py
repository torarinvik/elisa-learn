"""Run benchmarks of learning: python3 -m benchmarks.learning [names] [--seeds N] [--json]."""

from __future__ import annotations

import argparse
import json
from typing import Any

from . import curiosity, forgetting, rewards, seeing, sensing
from .harness import run

BENCHMARKS = {**rewards.BENCHMARKS, **seeing.BENCHMARKS, **forgetting.BENCHMARKS, **curiosity.BENCHMARKS,
              **sensing.BENCHMARKS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", metavar="name", help=f"any of {', '.join(BENCHMARKS)}; all unless given")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--json", action="store_true", help="print a JSON object for every arm")
    options = parser.parse_args()
    unknown = [name for name in options.names if name not in BENCHMARKS]
    if unknown:
        parser.error(f"unknown benchmark {unknown[0]!r}; choose from {', '.join(BENCHMARKS)}")
    for name in options.names or BENCHMARKS:
        benchmark = BENCHMARKS[name]
        rows = run(benchmark, options.seeds)
        if options.json:
            row: dict[str, Any]
            for row in rows:
                print(json.dumps(dict(benchmark=name, **row)))
            continue
        print(f"\n{name}: {benchmark.title} (good is {benchmark.target})")
        print(f"  {'':30}{'score':>7}{'worst':>7}{'good':>8}{'after':>9}{'seconds':>9}{'answer':>10}{'memory':>9}")
        for row in rows:
            after = "-" if row["interactions"] is None else row["interactions"]
            print(f"  {row['arm']:30}{row['score']:7.2f}{row['worst']:7.2f}{row['reached']:>8}{after:>9}"
                  f"{row['seconds']:9.2f}{row['microseconds']:7.0f} us{row['kilobytes']:6.0f} KB")


if __name__ == "__main__":
    main()
