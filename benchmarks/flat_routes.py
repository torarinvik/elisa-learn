"""Compare routed training with identical separately stored and flat expert parameters."""

import os
from argparse import ArgumentParser
from array import array
from hashlib import sha256
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time_ns
from unittest.mock import patch

from benchmarks import _cpu_budget
from benchmarks.teams import check_samples, make_team, noise
from elisa_learn import _cpu
from elisa_learn.experts import PackedTrainingRoutes, RouteFlags

ENTRIES = ("train_moment_packed_routes", "train_flat_moment_packed_routes")


def packed_layers(layers):
    """Snapshot the same initial parameters into one slab and matching moment columns."""
    def column(name):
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


def prepare(team, schedule):
    """Obtain the public trainer's native workspaces without running an optimizer step."""
    with patch.object(_cpu, ENTRIES[0], return_value=True) as capture:
        team.train_routes(schedule, eta=0.001)
    return capture.call_args.args


def result_digest(layers, flat, router, choice, experts, result):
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


def measure(count, accumulate, flat, optimizer, budget=None):
    values, signals = noise(32 * 3, 1), noise(32 * 2, 5)
    flags = ([RouteFlags.INPUT_SIGNALS, RouteFlags.EXPLORE | RouteFlags.UPDATE] if accumulate
             else [RouteFlags.INPUT_SIGNALS | RouteFlags.UPDATE])
    schedule = PackedTrainingRoutes(values, signals, [0] * (28 * len(flags)), batch_size=32, flags=flags * 28)
    start = process_time_ns()
    team = make_team(count, optimizer)
    layers, activations, router, models, _, choice, grouped, experts, work, update, seed, step = prepare(team, schedule)
    if flat:
        layers = packed_layers(layers)
    setup = process_time_ns() - start
    native = getattr(_cpu, ENTRIES[flat])
    samples, durations = [], []
    for _ in range(3):
        if budget:
            previous, calls = budget.elapsed(), budget.calls()
        start = process_time_ns()
        _, packed, _, updates, result = schedule._bind(3, 2)
        if not native(layers, activations, router, models, packed, choice, grouped, experts, work,
                      update, seed, step):
            raise RuntimeError("native training rejected the route or the optimizer layout")
        step += len(schedule)
        if update["adam"]["stepping"]:
            update["adam"]["first_step"] += updates
        elapsed = process_time_ns() - start
        durations.append(elapsed)
        if budget:
            samples.append((elapsed, budget.elapsed() - previous, budget.calls() - calls))
            if budget.entry() != ENTRIES[flat].encode():
                raise RuntimeError("unexpected native training entry")
    digest = result_digest(layers, flat, router, choice, experts, result)
    print(f"{count} experts, flat={flat}, setup ns {setup}, CPU ns {durations}, sha256 {digest}")
    if budget:
        check_samples(count, samples, budget, 1)
    return digest


def measure_layouts(options, selected, budgets):
    for count in (3, 32, 128, 512):
        order = selected if count in (3, 128) else selected[::-1]
        digests = [measure(count, options.accumulate, flat, options.optimizer, budgets.get(flat))
                   for flat in order]
        if len(set(digests)) > 1:
            raise RuntimeError(f"{count} experts trained differently in the flat representation")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--accumulate", action="store_true")
    parser.add_argument("--optimizer", choices=("adam", "momentum"), default="adam")
    parser.add_argument("--layout", choices=("compare", "separate", "flat"), default="compare")
    parser.add_argument("--cpu-budget", type=int, choices=(1, 5))
    parser.add_argument("--compiler", default=os.environ.get("ELISAC", "elisac-stage1"))
    options = parser.parse_args()
    selected = (False, True) if options.layout == "compare" else (options.layout == "flat",)
    if options.cpu_budget is None:
        measure_layouts(options, selected, {})
        return
    source = Path(__file__).resolve().parents[1] / "src/cpu.elisa"
    entries = tuple(ENTRIES[flat] for flat in selected)
    with TemporaryDirectory() as directory:
        extension, clock = _cpu_budget.build(options.compiler, directory, source, "_cpu", entries)
        budgets = {flat: _cpu_budget.Budget(clock, options.cpu_budget) for flat in selected}
        with patch.multiple(_cpu, **{name: getattr(extension, name) for name in entries}):
            measure_layouts(options, selected, budgets)
        for flat, budget in budgets.items():
            print(f"{'flat' if flat else 'separate'} parameter gate {'passed' if budget.passed else 'failed'}")
        if not all(budget.passed for budget in budgets.values()):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
