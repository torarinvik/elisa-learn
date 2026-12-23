"""Command line entry points for the first Elisa Learn experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .delayed_reward import Settings, compare


def main() -> None:
    parser = argparse.ArgumentParser(prog="elisa-learn", description="Try learning from delayed rewards.")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Compare two learners on the same delayed-reward task.")
    demo.add_argument("--delay", type=int, default=Settings.delay, help="Forced waits before the reward.")
    demo.add_argument("--episodes", type=int, default=Settings.episodes, help="Trials per seed.")
    demo.add_argument("--trace-decay", type=float, default=Settings.trace_decay, help="How much earlier credit survives a step.")
    demo.add_argument("--seed", type=int, default=Settings.seed, help="First of five consecutive seeds.")
    demo.add_argument("--device", default="cpu", help="cpu or a built GPU backend, for example cuda:1.")
    demo.add_argument("--json", action="store_true", help="Write reproducible settings and per-seed curves as JSON.")
    playground = commands.add_parser("playground", help="Open the interactive experiment in a browser.")
    mode = playground.add_mutually_exclusive_group()
    mode.add_argument("--no-browser", action="store_true", help="Print the local address and wait for a browser.")
    mode.add_argument("--export", type=Path, metavar="FILE", help="Save an offline HTML preview with recorded runs.")
    args = parser.parse_args()

    try:
        if args.command == "playground":
            from .playground import export, serve

            if args.export is None:
                serve(open_browser=not args.no_browser)
            else:
                export(args.export)
                print(args.export.resolve())
            return
        report = compare(Settings(args.delay, args.episodes, args.trace_decay, args.seed), args.device)
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    if args.json:
        print(json.dumps(report, allow_nan=False))
        return
    first, second = report["series"]
    print(f"Chance of choosing the rewarding door after {args.episodes} trials per seed")
    print(f"{args.delay} waits before the reward · seeds {report['seeds'][0]}–{report['seeds'][-1]} · {args.device}")
    print(f"  No trace                 {first['mean_probability'][-1]:6.1%}")
    print(f"  With trace (λ={args.trace_decay:g})       {second['mean_probability'][-1]:6.1%}")
    print(f"Trained in {report['training_seconds']:.3f} s. Use --json for settings and per-seed results.")
