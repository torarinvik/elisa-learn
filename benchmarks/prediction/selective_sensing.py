"""Compare adaptive and precommitted sensing on four hidden configurations."""

from __future__ import annotations

import argparse
import json
from itertools import product
from math import comb
from random import Random
from statistics import mean, median
from time import perf_counter
from typing import TYPE_CHECKING, Any

from elisa_learn import ContingentSuccessorPlanner, ObservationOutcome, SuccessorPredictor

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from elisa_learn import ContingentDecision

MODES = range(4)
ACTIONS = tuple(range(6))
SENSORS = (4, 5)
HORIZON = 4
BUDGET = 2700
START = (-1.0, -1.0)


def bit(mode: int, sensor: int) -> int:
    return (mode >> sensor) & 1


def frame(mode: int, quality: tuple[float, float]) -> tuple[float, ...]:
    return tuple(2 * bit(mode, sensor) - 1 for sensor in range(2)) + tuple(4 * (q - 0.75) for q in quality)


def probability_one(mode: int, sensor: int, quality: tuple[float, float]) -> float:
    return quality[sensor] if bit(mode, sensor) else 1.0 - quality[sensor]


def fit(seed: int, passes: int) -> tuple[tuple[SuccessorPredictor, ...], int, float]:
    generator = Random(seed)
    rows = []
    logged = 0
    for mode, first, second in product(MODES, (0.58, 0.76, 0.94), (0.58, 0.76, 0.94)):
        quality = first, second
        for action in ACTIONS:
            if action in SENSORS:
                probability = probability_one(mode, action - 4, quality)
                draws = 128
                target = sum(generator.random() < probability for _ in range(draws)) / draws, 0.0
                logged += draws
            else:
                target = 0.0, float(mode == action)
                logged += 1
            rows.append((frame(mode, quality), action, target))

    batch = 24
    model = SuccessorPredictor(batch, 4, (16, 12), len(ACTIONS), 2, seed=seed,
                               dt=0.125, tau_m=0.125, tau_r=0.125)
    started = perf_counter()
    for epoch in range(passes):
        generator.shuffle(rows)
        rate = 0.002 + 0.014 * (1.0 - epoch / passes)
        for first in range(0, len(rows), batch):
            observations, actions, targets = zip(*rows[first:first + batch])
            model.train_blocks([observations], [actions], [targets], block=1, eta=rate, start=True)
    return tuple(model.with_batch(1) for _ in MODES), logged, perf_counter() - started


def decoder(costs: tuple[float, float], quality: tuple[float, float] | None = None
            ) -> Callable[[int, int, Any], tuple[ObservationOutcome, ...]]:
    def decode(mode: int, action: int, forecast: tuple[float, ...] | None) -> tuple[ObservationOutcome, ...]:
        if action in SENSORS:
            sensor = action - 4
            one = (probability_one(mode, sensor, quality) if quality is not None
                   else min(0.995, max(0.005, forecast[0])))
            return tuple(ObservationOutcome((sensor, reading), chance, -costs[sensor])
                         for reading, chance in enumerate((1 - one, one)))
        reward = float(mode == action) if quality is not None else min(1.0, max(0.0, forecast[1]))
        return (ObservationOutcome((), 1.0, reward, True),)
    return decode


def true_value(decision: ContingentDecision, prior: tuple[float, ...], quality: tuple[float, float],
               costs: tuple[float, float]) -> tuple[float, ...]:
    decode = decoder(costs, quality)

    def measure(node: ContingentDecision | None, mode: int) -> tuple[float, float, float]:
        if node is None:
            return 0.0, 0.0, 0.0
        if node.action not in SENSORS:
            paid = float(mode == node.action)
            return paid, 0.0, paid
        success = inspections = net = 0.0
        for outcome in decode(mode, node.action, None):
            branch = node.after(outcome.observation)
            paid, looks, net_reward = measure(branch.decision, mode)
            success += outcome.probability * paid
            inspections += outcome.probability * (1 + looks)
            net += outcome.probability * (net_reward + outcome.reward)
        return success, inspections, net

    return tuple(sum(weight * value for weight, value in zip(prior, metric))
                 for metric in zip(*(measure(decision, mode) for mode in MODES)))


def fixed_policy(prior: tuple[float, ...], quality: tuple[float, float], costs: tuple[float, float],
                 counts: tuple[int, int]) -> tuple[float, int, float]:
    """Give precommitted sensing the true likelihood and optimal final guess."""
    success = 0.0
    for readings in product(*(range(n + 1) for n in counts)):
        masses = []
        for mode, weight in enumerate(prior):
            for sensor, (count, positives) in enumerate(zip(counts, readings)):
                probability = probability_one(mode, sensor, quality)
                weight *= comb(count, positives) * probability ** positives * (1 - probability) ** (count - positives)
            masses.append(weight)
        success += max(masses)
    return success, sum(counts), success - sum(n * cost for n, cost in zip(counts, costs))


def conditions() -> Iterator[tuple[Any, ...]]:
    priors = (
        (0.25, 0.25, 0.25, 0.25), (0.43, 0.07, 0.07, 0.43), (0.42, 0.24, 0.06, 0.28),
        (0.07, 0.48, 0.33, 0.12), (0.58, 0.16, 0.17, 0.09), (0.13, 0.05, 0.30, 0.52),
    )
    return product(((0.67, 0.85), (0.85, 0.67), (0.85, 0.85), (0.67, 0.67)), priors,
                   ((0.015, 0.04), (0.04, 0.015), (0.06, 0.06), (0.12, 0.12)))


def audit(seed: int, passes: int) -> dict[str, Any]:
    models, logged, fit_seconds = fit(seed, passes)
    results = {name: [] for name in ("no_sensing", "fixed_oracle", "one_reading", "adaptive", "adaptive_oracle")}
    latencies, evaluations, forecasts, imagined = [], [], [], []
    switched = 0
    for quality, prior, costs in conditions():
        for mode, model in enumerate(models):
            model.reset_state()
            model.observe([frame(mode, quality)])
        planner = ContingentSuccessorPlanner(models, max_outcomes=2,
                                            to_observation=lambda mode, _: frame(mode, quality))
        learned_decoder = decoder(costs)
        started = perf_counter()
        learned = planner.plan(START, prior, ACTIONS, learned_decoder, horizon=HORIZON, max_evaluations=BUDGET)
        latencies.append(perf_counter() - started)
        evaluations.append(learned.evaluations)
        forecasts.append(learned.distinct_forecasts)
        imagined.append(learned.imagined_steps)
        shallow = planner.plan(START, prior, ACTIONS, learned_decoder, horizon=2, max_evaluations=BUDGET)
        oracle = planner.plan(START, prior, ACTIONS, decoder(costs, quality), horizon=HORIZON, max_evaluations=BUDGET)
        if learned.completed_depth != HORIZON or oracle.completed_depth != HORIZON:
            raise RuntimeError("insufficient search budget")
        if learned.decision.action in SENSORS:
            continuations = {branch.decision.action for branch in learned.decision.branches}
            switched += len(continuations) > 1 and bool(continuations.intersection(SENSORS))
        results["no_sensing"].append(fixed_policy(prior, quality, costs, (0, 0)))
        preset = (fixed_policy(prior, quality, costs, (left, right))
                  for left in range(HORIZON) for right in range(HORIZON - left))
        results["fixed_oracle"].append(max(preset, key=lambda entry: entry[-1]))
        for key, plan in (("adaptive", learned), ("one_reading", shallow), ("adaptive_oracle", oracle)):
            results[key].append(true_value(plan.decision, prior, quality, costs))
    aggregates = {name: dict(zip(("success", "inspections", "net_reward"), map(mean, zip(*rows))))
                  for name, rows in results.items()}
    return dict(seed=seed, logged_transitions=logged, training_seconds=fit_seconds, tasks=len(latencies),
                conditional_sensing_cases=switched, median_plan_us=median(latencies) * 1e6,
                p95_plan_us=sorted(latencies)[int(0.95 * len(latencies))] * 1e6,
                mean_evaluations=mean(evaluations), mean_distinct_forecasts=mean(forecasts),
                mean_imagined_steps=mean(imagined), **aggregates)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--passes", type=int, default=140)
    args = parser.parse_args()
    if min(args.seeds, args.passes) < 1:
        parser.error("seeds and passes must be positive")
    for seed in range(args.seed, args.seed + args.seeds):
        print(json.dumps(audit(seed, args.passes)), flush=True)


if __name__ == "__main__":
    main()
