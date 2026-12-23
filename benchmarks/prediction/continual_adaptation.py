"""Calibrate several layouts from observed actions and reuse their saved EVLE corrections."""

from __future__ import annotations

import argparse
from array import array
from itertools import combinations, product
import json
from math import dist
from random import Random
from statistics import mean, median
from time import perf_counter, perf_counter_ns
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from elisa_learn import SuccessorAdapter, SuccessorPredictor

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from types import ModuleType

    from benchmarks._cpu_budget import Budget
    from elisa_learn import SuccessorSnapshot
    from elisa_learn._types import Dynamics

    # Which component each direction moves, which way, and the bias of each component.
    Configuration = tuple[list[int], list[float], list[float]]
    # A snapshot, the menu, the best action, the goal, and where each action on the menu leads.
    Case = tuple[SuccessorSnapshot, tuple[int, ...], int, tuple[float, ...], tuple[tuple[float, ...], ...]]

DIMENSIONS = 5
PROBE_BUDGET = 30
THRESHOLD = 0.90
TIMING: Dynamics = {"dt": 0.125, "tau_m": 0.125, "tau_r": 0.125}
ARMS = ("frozen", "sgd_random", "ridge_random", "ridge_uncertain")


def controls(order: int) -> Iterator[tuple[float, ...]]:
    for axes in combinations(range(DIMENSIONS), order):
        for signs in product((-1.0, 1.0), repeat=order):
            selected = dict(zip(axes, signs))
            yield tuple(selected.get(axis, 0.0) for axis in range(DIMENSIONS))


PROBES = tuple((*controls(0), *controls(1)))
NOVEL = tuple(controls(3))
CATALOG = PROBES + NOVEL


def position(generator: Random) -> tuple[float, ...]:
    return tuple(generator.uniform(-0.35, 0.35) for _ in range(DIMENSIONS))


def fit(seed: int) -> tuple[SuccessorPredictor, int]:
    random = Random(seed)
    batch = 16
    cases = 384
    model = SuccessorPredictor(batch, DIMENSIONS, (10,), len(PROBES), DIMENSIONS,
                               action_descriptors=PROBES, seed=seed, **TIMING)
    rows = []
    for example in range(cases):
        state = position(random)
        action = example % len(PROBES)
        rows.append((state, action, tuple(value + effect for value, effect in zip(state, PROBES[action]))))
    for _ in range(42):
        random.shuffle(rows)
        for start in range(0, len(rows), batch):
            inputs, actions, targets = zip(*rows[start:start + batch])
            model.train_blocks([inputs], [actions], [targets], block=1, eta=0.008, start=True)
    return model.with_batch(1), cases


def new_adapter(model: SuccessorPredictor) -> SuccessorAdapter:
    return SuccessorAdapter(model, action_descriptors=CATALOG, hidden_indices=(),
                            prior_precision=1.0, observation_variance=0.0004)


def layout(generator: Random) -> tuple[list[int], list[float], list[float]]:
    permutation = list(range(DIMENSIONS))
    generator.shuffle(permutation)
    signs = [generator.choice((-1.0, 1.0)) for _ in permutation]
    bias = [generator.uniform(-0.15, 0.15) for _ in permutation]
    return permutation, signs, bias


def consequence(configuration: Configuration, state: tuple[float, ...], action: int) -> tuple[float, ...]:
    permutation, signs, bias = configuration
    control = CATALOG[action]
    return tuple(value + direction * control[axis] + offset
                 for value, direction, axis, offset in zip(state, signs, permutation, bias))


def capture(model: SuccessorPredictor, adapter: SuccessorAdapter, state: tuple[float, ...]) -> SuccessorSnapshot:
    model.reset_state()
    model.observe([state])
    return adapter.capture()


def held_out_cases(model: SuccessorPredictor, adapter: SuccessorAdapter, configuration: Configuration,
                   seed: int) -> list[Case]:
    random = Random(seed)
    tasks = []
    for _ in range(48):
        state = position(random)
        actions = tuple(random.sample(range(len(PROBES), len(CATALOG)), 6))
        answer = random.choice(actions)
        snapshot = capture(model, adapter, state)
        baseline = adapter.predict(snapshot, actions=actions, uncertainty=False)
        tasks.append((snapshot, actions, answer, consequence(configuration, state, answer),
                      tuple(forecast.features for forecast in baseline)))
    return tasks


class StochasticGradient:
    """Matched linear residual features and the same observed targets."""

    def __init__(self, baseline: SuccessorAdapter, rate: float = 0.35) -> None:
        self.baseline = baseline
        self.rate = rate
        self.weights = [[0.0] * DIMENSIONS for _ in range(DIMENSIONS + 1)]

    def combine(self, action: int, prior: tuple[float, ...]) -> tuple[float, ...]:
        design = (1.0, *CATALOG[action])
        return tuple(value + sum(coefficient * row[feature] for coefficient, row in zip(design, self.weights))
                     for feature, value in enumerate(prior))

    def update(self, snapshot: SuccessorSnapshot, action: int, target: tuple[float, ...]) -> None:
        prior, = self.baseline.predict(snapshot, actions=(action,), uncertainty=False)
        estimate = self.combine(action, prior.features)
        residual = tuple(actual - expected for actual, expected in zip(target, estimate))
        for weights, coefficient in zip(self.weights, (1.0, *CATALOG[action])):
            for feature, difference in enumerate(residual):
                weights[feature] += self.rate * coefficient * difference


def success(tasks: list[Case], adapter: SuccessorAdapter | None = None,
            gradient: StochasticGradient | None = None) -> float:
    correct = 0
    for snapshot, actions, answer, goal, baseline in tasks:
        if adapter is not None:
            forecasts = [result.features for result in adapter.predict(snapshot, actions=actions, uncertainty=False)]
        elif gradient is not None:
            forecasts = [gradient.combine(action, features) for action, features in zip(actions, baseline)]
        else:
            forecasts = baseline
        guessed = min(zip(actions, forecasts), key=lambda item: dist(goal, item[1]))[0]
        correct += guessed == answer
    return correct / len(tasks)


def run_layout(model: SuccessorPredictor, configuration: Configuration,
               seed: int) -> tuple[dict[str, dict[str, Any]], list[Case], str]:
    baseline = new_adapter(model)
    tasks = held_out_cases(model, baseline, configuration, seed + 1)
    frozen = success(tasks)
    results = {"frozen": {"curve": [frozen] * (PROBE_BUDGET + 1)}}
    saved = None
    for arm in ARMS[1:]:
        random = Random(seed + 2)
        adapter = new_adapter(model) if arm.startswith("ridge") else None
        gradient = None if adapter is not None else StochasticGradient(baseline)
        learner = gradient if adapter is None else adapter
        curve, timings = [frozen], []
        for probe in range(1, PROBE_BUDGET + 1):
            state = position(random)
            passive_action = random.randrange(len(PROBES))
            noise = tuple(random.gauss(0, 0.02) for _ in range(DIMENSIONS))
            started = perf_counter()
            snapshot = capture(model, baseline, state)
            action = passive_action
            if arm == "ridge_uncertain":
                variances = adapter.uncertainty(snapshot, actions=range(len(PROBES)))
                action = max(range(len(PROBES)), key=variances.__getitem__)
            measured = tuple(value + error for value, error in zip(consequence(configuration, state, action), noise))
            learner.update(snapshot, action, measured)
            timings.append(perf_counter() - started)
            curve.append(success(tasks, adapter, gradient))
            if arm == "ridge_uncertain" and probe == 8:
                saved = json.dumps(adapter.state_dict(), separators=(",", ":"))
        hit = sustained_hit(curve)
        results[arm] = {"curve": curve, "median_probe_us": median(timings) * 1e6,
                        "p95_probe_us": sorted(timings)[int(0.95 * len(timings))] * 1e6,
                        "compute_to_threshold_us": None if hit is None else sum(timings[:hit]) * 1e6}
    return results, tasks, saved


def sustained_hit(curve: list[float]) -> int | None:
    last_miss = max((probe for probe, value in enumerate(curve) if value < THRESHOLD), default=-1)
    return last_miss + 1 if last_miss + 1 < len(curve) else None


def audit(seed: int, contexts: int) -> dict[str, Any]:
    started = perf_counter()
    model, base_interactions = fit(seed)
    fitting_seconds = perf_counter() - started
    generator = Random(seed + 230)
    layouts = [run_layout(model, layout(generator), seed * 100 + number) for number in range(contexts)]
    restored = new_adapter(model)
    returns, restore_times = [], []
    for results, tasks, state in reversed(layouts):
        started = perf_counter()
        restored.load_state_dict(json.loads(state))
        restore_times.append(perf_counter() - started)
        revisited = success(tasks, restored)
        if revisited != results["ridge_uncertain"]["curve"][8]:
            raise RuntimeError("a returning context lost its learned correction")
        returns.append(revisited)
    comparisons: dict[str, Any] = {}
    for arm in ARMS:
        metrics = [results[arm] for results, _, _ in layouts]
        hits = [sustained_hit(summary["curve"]) for summary in metrics]
        compared = dict(hits=hits, success_at_8=mean(summary["curve"][8] for summary in metrics),
                        final_success=mean(summary["curve"][-1] for summary in metrics))
        if arm != "frozen":
            compared["compute_to_threshold_us"] = [summary["compute_to_threshold_us"] for summary in metrics]
            for key in ("median_probe_us", "p95_probe_us"):
                compared[key] = mean(summary[key] for summary in metrics)
        comparisons[arm] = compared
    return dict(seed=seed, contexts=contexts, base_interactions=base_interactions,
                base_training_seconds=fitting_seconds, restored_context_success=mean(returns), serialized_bytes=max(len(state) for _, _, state in layouts),
                median_restore_us=median(restore_times) * 1e6,
                **comparisons)


# A forecast control is stateless, and a sustained caller repeats it. CPython specializes
# a function's bytecode only after several calls: the first few calls of the adapter's
# Python take several times as long as later ones (up to 10 µs against 1-2 µs at 512
# actions), so each control runs this many ungated calls before its samples.
SUSTAINED_CALLS = 64


def sustain(call: Callable[[], object]) -> None:
    for _ in range(SUSTAINED_CALLS):
        call()


def measure_menu(budget: Budget, extension: ModuleType, *, independent: bool = False) -> None:
    from elisa_learn import _cpu

    count = 512
    descriptors = None if independent else [(i / count, 1., -1.) for i in range(count)]
    predictor = SuccessorPredictor(1, 2, (15,), count, 8, seed=38, action_descriptors=descriptors,
                                   dt=.125, tau_m=.125, tau_r=.125)
    predictor.observe([(.5, .25)])
    adapter = SuccessorAdapter(predictor)
    snapshot = adapter.capture()
    layout = "independent" if independent else "composed"
    for action in range(count if independent else 1):
        adapter.update(snapshot, action, range(8))
    # Reusable arrays filled from live activity are the sustained form, measured first. Fresh
    # packed arrays, tuples of variances, forecast objects and a snapshot captured for every call
    # are conversions of it.
    expected = tuple(adapter.predict(snapshot, actions=(i,))[0] for i in range(count))
    packed = (array("d", (v for row in expected for v in row.features)), array("d", (row.variance for row in expected)))
    native = f"{layout} predict_into actions={count}"
    entry = "correction_predict"
    means, variances = (array("d", [float("nan")]) * len(values) for values in packed)
    with patch.object(_cpu, entry, getattr(extension, entry)):
        sustain(lambda: adapter.predict_into(means, variances))
        budget.check(native, entry, lambda: adapter.predict_into(means, variances), 5)
    if (means, variances) != packed:
        raise RuntimeError(f"{layout} reusable forecasts diverged from scalar forecasts")
    for method in (adapter.predict_packed, adapter.uncertainty, adapter.predict):
        label = f"{layout} {method.__name__} actions={count}"
        reference = packed if method == adapter.predict_packed else tuple(method(snapshot, actions=(i,))[0] for i in range(count))
        durations = []
        for _ in range(5):
            start = perf_counter_ns()
            result = method(snapshot)
            durations.append(perf_counter_ns() - start)
            if result != reference:
                raise RuntimeError(f"{label} diverged from scalar forecasts")
        print(f"  {label} installed wall ns {durations}, {1e9 * count / median(durations):.1f} actions/s")
        samples = []
        with patch.object(_cpu, entry, getattr(extension, entry)):
            sustain(lambda: method(snapshot))
            budget.check(label, entry, lambda: samples.append(method(snapshot)), 5, form=("conversion", native))
        if any(result != reference for result in samples):
            raise RuntimeError(f"instrumentation changed {label}")

    # A fresh capture replaces the packed readout the earlier snapshot shares, so these run last.
    if independent:
        for mode, run in (("direct", adapter.predict_packed),
                          ("fresh", lambda: adapter.predict_packed(adapter.capture()))):
            fresh = []
            with patch.object(_cpu, entry, getattr(extension, entry)):
                sustain(run)
                budget.check(f"independent {mode} predict_packed actions={count}", entry,
                             lambda: fresh.append(run()), 5, form=("conversion", native))
            if any(result != packed for result in fresh):
                raise RuntimeError(f"{mode} forecasts diverged from scalar forecasts")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=60)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--contexts", type=int, default=4)
    args = parser.parse_args()
    if min(args.seeds, args.contexts) < 1:
        parser.error("seeds and contexts must be positive")
    for seed in range(args.seed, args.seed + args.seeds):
        print(json.dumps(audit(seed, args.contexts)), flush=True)


if __name__ == "__main__":
    main()
