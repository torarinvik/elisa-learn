"""Measure a fixed sparse training workload as the number of available experts grows."""

from __future__ import annotations

import ctypes
import gc
import os
from argparse import ArgumentParser
from array import array
from contextlib import nullcontext
from functools import partial
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from elisa_learn import MultilayerGLE, _cpu
from elisa_learn.experts import (
    ExpertNetwork,
    PackedTrainingRoutes,
    RouteFlags,
    TrainingRoute,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from benchmarks._cpu_budget import Budget
    from elisa_learn._types import Floats
    from elisa_learn.experts import PackedRouteResult


def noise(length: int, seed: int) -> array[float]:
    random = Random(seed)
    return array("f", (random.gauss(0, 1) for _ in range(length)))


ENTRIES = (
    "fill_values", "run_block", "route_experts", "answer_experts", "teach_experts", "copy_scaled",
    "reverse_block", "scale_values", "add_scaled", "step_block", "step_sparse_team", "step_team",
    "schedule_team",
)


def check_samples(count: int, samples: list[tuple[int, int, int]], budget: Budget, crossings: int,
                  form: tuple[str, str] | None = None, name: str | None = None) -> None:
    """Gate the samples of `count` experts, recorded as `name`, or through the native control `form` names."""
    from benchmarks._cpu_budget import outside_percent

    shares = [outside_percent(*sample, expected=crossings, resolution=budget.resolution) for sample in samples]
    peak = max(shares)
    print(f"{count} experts (process ns, native ns, crossings) {samples}")
    print(f"{count} outside Elisa {float(min(shares)):.3f}–{float(peak):.3f}%, "
          f"10% {peak <= 10}, 5% {peak <= 5}, 1% {peak <= 1}, {budget.record(name or f'{count} experts', peak, form)}")


def flat_name(count: int) -> str:
    return f"flat packed routes, {count} experts"


SEQUENCE_ENTRIES = {"sgd": "train_sgd_routes", "momentum": "train_moment_routes", "adam": "train_moment_routes"}
PACKED_ENTRIES = {"sgd": "train_sgd_packed_routes", "momentum": "train_moment_packed_routes",
                  "adam": "train_moment_packed_routes"}


# The packed schedule is a record and converts before the layer sequences.
# The older route list converts after the other sequences.
_ROUTE_PARAMETERS = ("layers", "activations", "router_layers", "router_models", "routes")
_PACKED_PARAMETERS = ("schedule", "layers", "activations", "router_layers", "router_models")
_FLAT_PARAMETERS = ("layers", "schedule", "choice", "state", "work", "update", "activations",
                    "router_layers", "router_activations")
_FLAT_ENTRY = "train_flat_routes_with_workspace"
SUSTAINED_CALLS = 16
# A fresh team's first windows of flat training run slower than later ones, on the native
# and the Python side alike, before the loop settles: 3 experts took 434, 386 and 348 µs a
# call in its first three sampled windows, against 182 µs once settled. The sustained form
# is gated once this many windows have run.
WARM_UP_WINDOWS = 8


def preparation_markers(parameters: Iterable[str]) -> tuple[str, ...]:
    return (*(f'elisa_pymodule_current_parameter = "{name}";' for name in parameters),
            "if (elisa_pymodule_records_disjoint(")


def make_team(count: int, optimizer: str = "sgd") -> ExpertNetwork:
    experts = [MultilayerGLE.from_widths(4, (3, 4, 2), seed=5 + i) for i in range(count)]
    router = MultilayerGLE.from_widths(4, (3, 5, count), seed=55)
    if optimizer == "momentum":
        return ExpertNetwork(experts, router, keep=2, momentum=0.8)
    return ExpertNetwork(experts, router, keep=2, optimizer=optimizer)


def measure(count: int, accumulate: bool = False, budget: Budget | None = None,
            form: tuple[str, str] | None = None) -> str:
    samples = []
    team = make_team(count)
    inputs, signals = noise(32 * 3, 1), noise(32 * 2, 5)
    digest = sha256()
    cpu, wall = [], []
    for step in range(28):
        if budget:
            previous, calls = budget.elapsed(), budget.calls()
        start = perf_counter_ns()
        before = process_time_ns()
        answers = team.rows(inputs)
        backward = team.backward(signals, input_signals=True)
        if accumulate:
            team.rows(inputs, explore=True)
            team.backward(signals)
        team.step(0.001)
        elapsed = process_time_ns() - before
        duration = perf_counter_ns() - start
        if step >= 4:
            cpu.append(elapsed)
            wall.append(duration)
            if budget:
                samples.append((elapsed, budget.elapsed() - previous, budget.calls() - calls))
        for buffer in (answers, backward, team._choice["chosen"], team._choice["shares"]):
            digest.update(buffer)
    if accumulate:
        for expert in team.experts:
            for layer in expert.network.layers:
                digest.update(layer.weights)
                digest.update(layer.bias)
    if budget:
        check_samples(count, samples, budget, 24 if accumulate else 13, form)
        return digest.hexdigest()
    rows = 64 if accumulate else 32
    print(f"{count:4} {median(cpu) / 1000:10.1f} {median(wall) / 1000:10.1f} "
          f"{rows * 1e9 * len(wall) / sum(wall):10.1f} {digest.hexdigest()}")
    return digest.hexdigest()


def sequence_digest(team: ExpertNetwork, results: Sequence[tuple[Floats, Floats | None]], optimizer: str) -> str:
    digest = sha256()
    for answers, below in results:
        digest.update(answers)
        if below is not None:
            digest.update(below)
    for field in ("chosen", "shares", "places", "starts"):
        digest.update(team._choice[field])
    digest.update(array("Q", team.usage))
    # The two-choice router learns on every update. Split training only
    # allocates moments for experts that have participated.
    for trainer, used in zip((*team.experts, team.router), (*team.usage, True), strict=True):
        steps = trainer.network._adam_steps
        if bool(steps) != (optimizer == "adam" and bool(used)):
            raise RuntimeError("unexpected Adam clock for route participation")
        digest.update(str(steps).encode() + b"\0")
        for layer in trainer.network.layers:
            digest.update(layer.weights)
            digest.update(layer.bias)
            required = len(layer.weights) + len(layer.bias)
            for moment, enabled in ((layer.velocity, optimizer != "sgd"), (layer.second_moment, optimizer == "adam")):
                if len(moment) != required and (moment or (used and enabled)):
                    raise RuntimeError("missing or incomplete route optimizer state")
                if used and enabled:
                    digest.update(moment)
                elif any(moment):
                    raise RuntimeError("unexpected nonzero route optimizer state")
    return digest.hexdigest()


def split_sequence(team: ExpertNetwork, inputs: array[float], signals: array[float], accumulate: bool,
                   optimizer: str, calls: int = 1) -> str:
    results = []
    for _ in range(28 * calls):
        # Interactive answers are live and may be overwritten by the next route.
        answers = array("f", team.rows(inputs))
        below = array("f", team.backward(signals, input_signals=True))
        results.append((answers, below))
        if accumulate:
            results.append((array("f", team.rows(inputs, explore=True)), None))
            team.backward(signals)
        team.step(0.001)
    return sequence_digest(team, results, optimizer)


def route_results(window: list[tuple[int, PackedRouteResult | list[tuple[array[float], array[float]]]]],
                  packed_routes: bool, accumulate: bool) -> list[tuple[Floats, Floats]]:
    """Per-route answers and requested input signals of a window of public calls."""
    results = []
    for count_of_routes, result in window:
        if not packed_routes:
            results += result
            continue
        answers, below = memoryview(result.answers), memoryview(result.input_signals)
        signals_stride = 2 if accumulate else 1
        results += [(answers[position * 64:(position + 1) * 64],
                     below[(position // signals_stride) * 96:(position // signals_stride + 1) * 96]
                     if position % signals_stride == 0 else None)
                    for position in range(count_of_routes)]
    return results


def edit_selected_expert(team: ExpertNetwork) -> None:
    layer = team.experts[team._choice["chosen"][0]].network.layers[0]
    layer.activation = "relu" if layer.activation == "tanh" else "tanh"


def replace_selected_moment(team: ExpertNetwork, optimizer: str, index: int) -> None:
    """Move one live buffer to independent storage without changing the training trajectory."""
    layer = team.experts[team._choice["chosen"][0]].network.layers[0]
    name = "second_moment" if optimizer == "adam" and index == 2 else "velocity"
    current = getattr(layer, name)
    if not current:
        raise RuntimeError(f"selected expert has no {name} to replace")
    setattr(layer, name, current[:])


_RETAINED_ENTRY = "train_retained_routes"


def _sequence_entry(optimizer: str, packed_routes: bool, flat_parameters: bool,
                    retained_parameters: bool) -> str:
    if retained_parameters:
        return _RETAINED_ENTRY
    if flat_parameters:
        return _FLAT_ENTRY
    return (PACKED_ENTRIES if packed_routes else SEQUENCE_ENTRIES)[optimizer]


def measure_sequences(count: int, accumulate: bool, budget: Budget | None = None, *, optimizer: str = "sgd",
                      flat_parameters: bool = False, retained_parameters: bool = False, **options: Any) -> str:
    reference, team = make_team(count, optimizer), make_team(count, optimizer)
    stable = flat_parameters or retained_parameters
    before = process_time_ns()
    if flat_parameters:
        team.prepare_flat_routes()
    with team.retain_route_parameters() if retained_parameters else nullcontext():
        if stable:
            layout = "flat placement" if flat_parameters else "retained binding"
            print(f"{count} experts {layout} CPU ns {process_time_ns() - before}")
            gc.collect()
        return _measure_windows(count, accumulate, team, reference, budget, optimizer, flat_parameters,
                                retained_parameters, **options)


def _measure_windows(count: int, accumulate: bool, team: ExpertNetwork, reference: ExpertNetwork, budget: Budget | None,
                     optimizer: str, flat_parameters: bool, retained_parameters: bool, *,
                     binding: ctypes.CDLL | None = None, edit_expert: bool = False, replace_moment: bool = False,
                     matrix_views: bool = False, packed_routes: bool = False, sustained_calls: int = SUSTAINED_CALLS,
                     form: tuple[str, str] | None = None, name: str | None = None) -> str:
    inputs, signals = noise(32 * 3, 1), noise(32 * 2, 5)
    stable = flat_parameters or retained_parameters
    calls = sustained_calls if stable else 1
    entry = _sequence_entry(optimizer, packed_routes, flat_parameters, retained_parameters)
    if budget:
        entry_calls = getattr(budget.clock, f"learn_calls_{entry}")
        entry_calls.restype = ctypes.c_uint64
    # Both stable layouts use the same warm-up and sustained public calls.
    samples, durations, sustained = [], [], []
    warmups = WARM_UP_WINDOWS if stable else 0
    for index in range(warmups + 3):
        sampled = budget and index >= warmups
        if budget:
            initial = entry_calls()
            previous, crossings = budget.elapsed(), budget.calls()
        start = perf_counter_ns()
        before = process_time_ns()
        if edit_expert and index:
            edit_selected_expert(team)
        if replace_moment and index:
            replace_selected_moment(team, optimizer, index)
        window = []
        for _ in range(calls):
            values, targets = inputs, signals
            if matrix_views:
                values = memoryview(inputs).cast("B").cast("f", (32, 3))
                targets = memoryview(signals).cast("B").cast("f", (32, 2))
            if packed_routes:
                flags = ([RouteFlags.INPUT_SIGNALS, RouteFlags.EXPLORE | RouteFlags.UPDATE] if accumulate
                         else [RouteFlags.INPUT_SIGNALS | RouteFlags.UPDATE])
                routes = PackedTrainingRoutes(values, targets, [0] * (28 * len(flags)), batch_size=32,
                                              flags=flags * 28)
            else:
                routes = [TrainingRoute(values, targets, input_signals=True, update=not accumulate)]
                if accumulate:
                    routes.append(TrainingRoute(values, targets, explore=True))
                routes *= 28
            window.append((len(routes), team.train_routes(routes, eta=0.001)))
        elapsed = process_time_ns() - before
        durations.append(perf_counter_ns() - start)
        if stable:
            sustained += window
        if budget and not sampled:
            warm = (elapsed, budget.elapsed() - previous, budget.calls() - crossings)
            print(f"{count} experts unsampled warm-up window (process ns, native ns, crossings) {warm}")
        elif budget:
            samples.append((elapsed, budget.elapsed() - previous, budget.calls() - crossings))
            if binding is not None:
                from benchmarks._cpu_budget import (
                    binding_breakdown,
                    preparation_intervals,
                )

                costs = binding_breakdown(elapsed, samples[-1][1], binding.learn_preparation(), binding.learn_cleanup())
                parameters = (_FLAT_PARAMETERS if flat_parameters else
                              _PACKED_PARAMETERS if packed_routes else _ROUTE_PARAMETERS)
                offsets = [binding.learn_offset(i) for i in range(len(parameters) + 1)]
                phases = preparation_intervals(costs[0], offsets)
                print(f"{count} experts sequence {index + 1} preparation ns "
                      f"{('setup', *parameters, 'overlap and final setup')} {phases}")
                print(f"{count} experts sequence {index + 1} (binding preparation ns, cleanup ns, residual ns) {costs}")
            observed = entry_calls() - initial
            if budget.entry() != entry.encode() or observed != calls:
                raise RuntimeError(f"expected native {entry} {calls} times, measured {observed}")
            print(f"{count} experts sequence {index + 1} {entry} crossings {observed}")
        if stable:
            continue
        actual = sequence_digest(team, route_results(window, packed_routes, accumulate), optimizer)
        if edit_expert and index:
            edit_selected_expert(reference)
        # The split reference retains the original buffers. Replacement
        # changes identity only and must preserve every optimizer value.
        expected = split_sequence(reference, inputs, signals, accumulate, optimizer, calls)
        if actual != expected:
            raise RuntimeError(f"{count} experts sequence {index + 1} differs from split training")
    if stable:
        actual = sequence_digest(team, route_results(sustained, packed_routes, accumulate), optimizer)
        if actual != split_sequence(reference, inputs, signals, accumulate, optimizer, len(sustained)):
            raise RuntimeError(f"{count} experts sustained windows differ from split training")
    if budget:
        check_samples(count, samples, budget, calls, form, name)
    else:
        rows = 28 * calls * (64 if accumulate else 32)
        print(f"{count} experts wall ns {durations}, {rows * 1e9 / median(durations[warmups:]):.1f} rows/s, sha256 {actual}")
    return actual


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--accumulate", action="store_true", help="train on two routes per optimizer step")
    parser.add_argument("--sequences", action="store_true", help="check three public calls of 28 updates each")
    parser.add_argument("--compiler", default=os.environ.get("ELISAC", "elisac-stage1"))
    parser.add_argument("--cpu-budget", type=int, choices=(1, 5, 10))
    parser.add_argument("--profile-binding", action="store_true", help="split sequence overhead by binding phase")
    parser.add_argument("--matrix-views", action="store_true", help="borrow repeated contiguous FP32 matrices")
    parser.add_argument("--packed-routes", action="store_true", help="submit the sequence as an indexed batch catalogue")
    parser.add_argument("--flat-parameters", action="store_true", help="place expert state in flat native columns once")
    parser.add_argument("--retained-parameters", action="store_true", help="pin separate moment layers once")
    parser.add_argument("--edit-expert", action="store_true", help="change a selected expert between sequences")
    parser.add_argument("--replace-moment", action="store_true", help="replace a selected expert's optimizer buffer")
    parser.add_argument("--optimizer", choices=SEQUENCE_ENTRIES, default="sgd")
    options = parser.parse_args()
    if options.optimizer != "sgd" and not options.sequences:
        parser.error(f"{options.optimizer} requires --sequences")
    if options.replace_moment and options.optimizer == "sgd":
        parser.error("--replace-moment requires --optimizer momentum or adam")
    if options.packed_routes and not options.sequences:
        parser.error("--packed-routes requires --sequences")
    if options.flat_parameters and (not options.packed_routes or options.edit_expert or options.replace_moment):
        parser.error("--flat-parameters needs packed routes and a stable layer layout")
    if options.retained_parameters and (
        options.flat_parameters or not options.packed_routes or options.edit_expert or options.replace_moment
        or options.profile_binding or options.optimizer == "sgd"
    ):
        parser.error("--retained-parameters requires stable packed momentum or Adam routes without binding profiling")
    if options.matrix_views and not options.sequences:
        parser.error("--matrix-views requires --sequences")
    if options.edit_expert and not options.sequences:
        parser.error("--edit-expert requires --sequences")
    if options.profile_binding and not (options.sequences and options.cpu_budget):
        parser.error("--profile-binding requires --sequences and --cpu-budget")
    print(_cpu.__file__)
    if not options.sequences:
        print("size     cpu_us    wall_us     rows/s sha256")
    benchmark, entries = measure, ENTRIES
    if options.sequences:
        benchmark = partial(measure_sequences, edit_expert=options.edit_expert, replace_moment=options.replace_moment,
                            optimizer=options.optimizer, matrix_views=options.matrix_views,
                            packed_routes=options.packed_routes, flat_parameters=options.flat_parameters,
                            retained_parameters=options.retained_parameters,
                            # Binding profiles read the clocks of one crossing.
                            sustained_calls=1 if options.profile_binding else SUSTAINED_CALLS)
        if options.matrix_views:
            print("Repeated matrix views checked against flat arrays")
        if options.replace_moment:
            print("Replacing selected optimizer storage before sequences 2 and 3")
        entries = (_sequence_entry(options.optimizer, options.packed_routes, options.flat_parameters,
                                   options.retained_parameters),)
        print(f"Optimizer {options.optimizer}, expected native entry {entries[0]}")
    controls = {size: benchmark(size, options.accumulate) for size in (3, 32, 128, 512)}
    if not options.cpu_budget:
        return
    # Both stable storage modes are gated directly. Other modes are gated through
    # that form for the same sizes: training step by step is a single step of it, unpacked
    # sequences a conversion, and edits between sequences a setup. A binding profile is a diagnostic
    # of its own mode and is gated on it.
    bound = None if options.flat_parameters or options.retained_parameters or options.profile_binding else (
        "setup" if options.edit_expert or options.replace_moment else "conversion" if options.sequences else "single step")
    flat = partial(measure_sequences, optimizer=options.optimizer if options.sequences else "sgd",
                   packed_routes=True, flat_parameters=True)
    natives = {size: flat(size, options.accumulate) for size in controls} if bound else {}
    if bound:
        entries = (*entries, _FLAT_ENTRY)
    from benchmarks import _cpu_budget

    source = Path(__file__).resolve().parents[1] / "src/cpu.elisa"
    parameters = (_FLAT_PARAMETERS if options.flat_parameters else
                  _PACKED_PARAMETERS if options.packed_routes else _ROUTE_PARAMETERS)
    with TemporaryDirectory() as directory:
        extension, clock = _cpu_budget.build(options.compiler, directory, source, "_cpu", entries,
                                             profile_binding=options.profile_binding,
                                             preparation_markers=preparation_markers(parameters) if options.profile_binding else ())
        if options.profile_binding:
            clock.learn_offset.argtypes = [ctypes.c_uint]
            clock.learn_offset.restype = ctypes.c_uint64
            clock.learn_preparation.restype = clock.learn_cleanup.restype = ctypes.c_uint64
        budget = _cpu_budget.Budget(clock, options.cpu_budget)
        bindings = entries + (("retain_routes", "release_routes") if options.retained_parameters else ())
        with patch.multiple(_cpu, **{name: getattr(extension, name) for name in bindings}):
            for size, expected in natives.items():
                if flat(size, options.accumulate, budget, name=flat_name(size)) != expected:
                    raise RuntimeError(f"instrumentation changed the flat digest for {size} experts")
            for size, expected in controls.items():
                kwargs = {"binding": clock} if options.profile_binding else {}
                form = (bound, flat_name(size)) if bound else None
                if benchmark(size, options.accumulate, budget, form=form, **kwargs) != expected:
                    raise RuntimeError(f"instrumentation changed the digest for {size} experts")
        if not budget.passed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
