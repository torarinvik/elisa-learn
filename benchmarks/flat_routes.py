"""Compare routed training with identical separately stored and flat expert parameters."""

from __future__ import annotations

import ctypes
import os
from argparse import ArgumentParser
from array import array
from hashlib import sha256
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time_ns
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from benchmarks import _cpu_budget
from benchmarks.teams import check_samples, make_team, noise, sequence_digest
from elisa_learn import _cpu
from elisa_learn.experts import PackedTrainingRoutes, RouteFlags

if TYPE_CHECKING:
    from argparse import Namespace

    from benchmarks._cpu_budget import Budget
    from elisa_learn._types import Codes, Floats
    from elisa_learn.experts import ExpertNetwork, PackedRouteResult

ENTRIES = {
    "separate": "train_moment_packed_routes",
    "flat": "train_flat_moment_packed_routes",
    "retained": "train_retained_routes",
}
RATE_ENTRIES = ("train_flat_routes_with_workspace", "finite_fp32_bits")


def packed_layers(layers: list[dict[str, Any]]) -> dict[str, Any]:
    """Snapshot the same initial parameters into one slab and matching moment columns."""
    def column(name: str) -> array[float]:
        return array("f", chain.from_iterable(layer[name] for layer in layers))

    return {
        "parameters": array("f", chain.from_iterable(
            values for layer in layers for values in (layer["weights"], layer["bias"]))),
        "velocity": column("velocity"),
        "second_moment": column("second_moment"),
        "weights": array("I", (len(layer["weights"]) for layer in layers)),
        "biases": array("I", (len(layer["bias"]) for layer in layers)),
        "scales": array("f", (layer["eta_scale"] for layer in layers)),
    }


def prepare(team: ExpertNetwork, schedule: PackedTrainingRoutes) -> tuple[Any, ...]:
    """Obtain the public trainer's native workspaces without running an optimizer step."""
    with patch.object(_cpu, ENTRIES["separate"], return_value=True) as capture:
        team.train_routes(schedule, eta=0.001)
    return capture.call_args.args


def result_digest(layers: dict[str, Any] | list[dict[str, Any]], flat: bool, router: list[dict[str, Any]],
                  choice: dict[str, Any], experts: dict[str, Codes | Floats], result: PackedRouteResult) -> str:
    state = layers if flat else packed_layers(layers)
    digest = sha256()
    if result.input_signals is not None:
        digest.update(result.input_signals)
    for buffer in (state["parameters"], state["velocity"], state["second_moment"],
                   result.answers, choice["chosen"], choice["places"], experts["steps"], experts["usage"]):
        digest.update(buffer)
    for layer in router:
        for name in ("weights", "bias", "velocity", "second_moment"):
            digest.update(layer[name])
    return digest.hexdigest()


def measure(count: int, accumulate: bool, layout: str, optimizer: str,
            budget: Budget | None = None) -> tuple[str, list[tuple[int, int, int]]]:
    """Train COUNT experts with LAYOUT, returning the result digest and, under BUDGET, the samples."""
    values, signals = noise(32 * 3, 1), noise(32 * 2, 5)
    flags = ([RouteFlags.INPUT_SIGNALS, RouteFlags.EXPLORE | RouteFlags.UPDATE] if accumulate
             else [RouteFlags.INPUT_SIGNALS | RouteFlags.UPDATE])
    schedule = PackedTrainingRoutes(values, signals, [0] * (28 * len(flags)), batch_size=32, flags=flags * 28)
    start = process_time_ns()
    team = make_team(count, optimizer)
    layers, activations, router, models, _, choice, grouped, experts, work, update, seed, step = prepare(team, schedule)
    flat = layout == "flat"
    if flat:
        layers = packed_layers(layers)
    parameters = _cpu.retain_routes(layers) if layout == "retained" else layers
    try:
        setup = process_time_ns() - start
        native = getattr(_cpu, ENTRIES[layout])
        samples, durations = [], []
        for _ in range(3):
            if budget:
                previous, calls = budget.elapsed(), budget.calls()
            start = process_time_ns()
            _, packed, _, updates, result = schedule._bind(3, 2)
            if not native(parameters, activations, router, models, packed, choice, grouped, experts, work,
                          update, seed, step):
                raise RuntimeError("native training rejected the route or the optimizer layout")
            step += len(schedule)
            if update["adam"]["stepping"]:
                update["adam"]["first_step"] += updates
            elapsed = process_time_ns() - start
            durations.append(elapsed)
            if budget:
                samples.append((elapsed, budget.elapsed() - previous, budget.calls() - calls))
                if budget.entry() != ENTRIES[layout].encode():
                    raise RuntimeError("unexpected native training entry")
    finally:
        if layout == "retained":
            _cpu.release_routes(parameters)
    digest = result_digest(layers, flat, router, choice, experts, result)
    print(f"{count} experts, layout={layout}, setup ns {setup}, CPU ns {durations}, sha256 {digest}")
    return digest, samples


def layout_name(layout: str, count: int) -> str:
    return f"{layout} routes, {count} experts"


def measure_layouts(options: Namespace, selected: tuple[str, ...], budget: Budget | None) -> None:
    """Train each selected layout on the same schedule and gate the samples of each.

    The separate layout hands Elisa freshly bound Python layer lists on every call, so its
    share outside Elisa measures that conversion. Where the flat layout of the same
    computation is measured too, the ceiling binds the flat entry and the separate one is
    reported beside it as its conversion.
    """
    for count in (3, 32, 128, 512):
        order = selected if count in (3, 128) else selected[::-1]
        measured = {layout: measure(count, options.accumulate, layout, options.optimizer, budget)
                    for layout in order}
        if len({digest for digest, _ in measured.values()}) > 1:
            raise RuntimeError(f"{count} experts trained differently across parameter layouts")
        if budget is None:
            continue
        for layout in sorted(measured, key=lambda layout: layout == "separate"):
            form = ("conversion", layout_name("flat", count)) if layout == "separate" and "flat" in measured else None
            check_samples(count, measured[layout][1], budget, 1, form, layout_name(layout, count))


def measure_rate_schedules(count: int, accumulate: bool, optimizer: str, budget: Budget,
                           samples: int = 8) -> dict[str, list[tuple[int, int, int]]]:
    """Compare one native rate column with separate calls over identical groups."""
    inputs, signals = noise(32 * 3, 1), noise(32 * 2, 5)
    rates = array("f", (0.001 / (1 + position / 28) for position in range(28)))
    flags = ([RouteFlags.INPUT_SIGNALS, RouteFlags.EXPLORE | RouteFlags.UPDATE] if accumulate
             else [RouteFlags.INPUT_SIGNALS | RouteFlags.UPDATE])
    groups = [0] * len(flags)
    reports = {"separate": [], "scheduled": []}
    for sample in range(samples):
        digests = []
        order = ("separate", "scheduled") if sample % 2 == 0 else ("scheduled", "separate")
        for mode in order:
            team = make_team(count, optimizer)
            team.prepare_flat_routes()
            warm = PackedTrainingRoutes(inputs, signals, groups, batch_size=32, flags=flags)
            team.train_routes(warm, eta=rates[0])
            entry = RATE_ENTRIES[0]
            counter = getattr(budget.clock, f"learn_calls_{entry}")
            counter.restype = ctypes.c_uint64
            rate_count = budget.clock.learn_scheduled_rates
            rate_count.restype = ctypes.c_uint64
            validations = budget.clock.learn_calls_finite_fp32_bits
            validations.restype = ctypes.c_uint64
            initial, initial_rates, initial_checks = counter(), rate_count(), validations()
            previous, calls = budget.elapsed(), budget.calls()
            start = process_time_ns()
            if mode == "scheduled":
                schedule = PackedTrainingRoutes(inputs, signals, groups * len(rates), batch_size=32,
                                                flags=flags * len(rates), rates=rates)
                result = team.train_routes(schedule)
                panels = [result]
            else:
                schedule = PackedTrainingRoutes(inputs, signals, groups, batch_size=32, flags=flags)
                panels = [team.train_routes(schedule, eta=rate) for rate in rates]
            elapsed = process_time_ns() - start
            reports[mode].append((elapsed, budget.elapsed() - previous, budget.calls() - calls))
            measured = counter() - initial
            if budget.entry() != entry.encode() or measured != (1 if mode == "scheduled" else len(rates)):
                raise RuntimeError(f"unexpected crossing count for {entry}: {measured}")
            supplied = rate_count() - initial_rates
            if supplied != (len(rates) if mode == "scheduled" else 0):
                raise RuntimeError(f"unexpected scheduled rate count: {supplied}")
            checks = validations() - initial_checks
            if checks != int(mode == "scheduled"):
                raise RuntimeError(f"unexpected rate validation count: {checks}")
            print(f"{count} experts sample {sample + 1} {entry} crossings {measured} rates {supplied} checks {checks}")
            answers = sum((panel.answers for panel in panels), array("f"))
            below = sum((panel.input_signals for panel in panels), array("f"))
            digests.append(sequence_digest(team, [(answers, below)], optimizer))
        if len(set(digests)) != 1:
            raise RuntimeError("native rate schedule differs from separate updates")
    name = f"scheduled rates, {count} experts"
    print(f"{count} experts scheduled and separate {digests[0]}")
    check_samples(count, reports["scheduled"], budget, 2, name=name)
    check_samples(count, reports["separate"], budget, len(rates), ("reference", name),
                  f"separate rates, {count} experts")
    return reports


def main() -> int | None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--accumulate", action="store_true")
    parser.add_argument("--optimizer", choices=("adam", "momentum"), default="adam")
    parser.add_argument("--layout", choices=("compare", *ENTRIES), default="compare")
    parser.add_argument("--cpu-budget", type=int, choices=(1, 5, 10))
    parser.add_argument("--scheduled-rates", action="store_true", help="compare a native rate column with separate calls")
    parser.add_argument("--compiler", default=os.environ.get("ELISAC", "elisac-stage1"))
    options = parser.parse_args()
    if options.scheduled_rates:
        if options.cpu_budget is None:
            parser.error("--scheduled-rates requires --cpu-budget")
        source = Path(__file__).resolve().parents[1] / "src/cpu.elisa"
        with TemporaryDirectory() as directory:
            extension, clock = _cpu_budget.build(options.compiler, directory, source, "_cpu", RATE_ENTRIES)
            budget = _cpu_budget.Budget(clock, options.cpu_budget)
            with patch.multiple(_cpu, create=True, **{name: getattr(extension, name) for name in RATE_ENTRIES}):
                for count in (3, 32, 128, 512):
                    measure_rate_schedules(count, options.accumulate, options.optimizer, budget)
        return 0 if budget.passed else 1
    selected = tuple(ENTRIES) if options.layout == "compare" else (options.layout,)
    if options.cpu_budget is None:
        measure_layouts(options, selected, None)
        return
    source = Path(__file__).resolve().parents[1] / "src/cpu.elisa"
    entries = tuple(ENTRIES[layout] for layout in selected)
    with TemporaryDirectory() as directory:
        extension, clock = _cpu_budget.build(options.compiler, directory, source, "_cpu", entries)
        budget = _cpu_budget.Budget(clock, options.cpu_budget)
        bindings = entries + (("retain_routes", "release_routes") if "retained" in selected else ())
        with patch.multiple(_cpu, **{name: getattr(extension, name) for name in bindings}):
            measure_layouts(options, selected, budget)
        print(f"parameter layout gate {'passed' if budget.passed else 'failed'}")
        if not budget.passed:
            raise SystemExit(1)


if __name__ == "__main__":
    raise SystemExit(main())
