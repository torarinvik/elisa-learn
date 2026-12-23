"""Recognize noisy returning controls from action effects when the screen is ambiguous."""

from __future__ import annotations

import argparse
from array import array
from collections import Counter
from itertools import product
import json
from math import dist
from random import Random
from statistics import mean, median
from time import perf_counter
from typing import TYPE_CHECKING, Any

from elisa_learn import SuccessorAdapter, SuccessorContextFilter, SuccessorPredictor

if TYPE_CHECKING:
    from collections.abc import Sequence

    from elisa_learn import SuccessorSnapshot

    # What the hidden control answers to each question.
    Mode = tuple[int, ...]

DEPTH = 4
MODES = tuple(product((0, 1), repeat=DEPTH))
QUESTIONS = tuple(question for size in range(DEPTH) for question in product((0, 1), repeat=size))
PROBES = tuple(range(len(QUESTIONS)))
COMMANDS = tuple(range(len(PROBES), len(PROBES) + len(MODES)))
NOISE = 0.14
THRESHOLD = 0.95
BUDGET = 5
ARMS = ("fixed_oracle", "random", "discriminating")


def effect(mode: Mode, action: int) -> float:
    if action in PROBES:
        prefix = QUESTIONS[action]
        return 1.0 if mode[:len(prefix)] == prefix and mode[len(prefix)] == 1 else -1.0
    return float(COMMANDS[MODES.index(mode)] == action)


def build_bank(seed: int) -> tuple[SuccessorAdapter, dict[Mode, dict[str, Any]]]:
    generator = Random(seed)
    predictor = SuccessorPredictor(1, 1, (3,), len(PROBES) + len(COMMANDS), 1, seed=seed,
                                   dt=0.125, tau_m=0.125, tau_r=0.125)
    head = predictor.network.layers[-1]
    head.weights[:] = array("f", [0.0]) * len(head.weights)
    head.bias[:] = array("f", [0.0]) * len(head.bias)
    adapter = SuccessorAdapter(predictor, hidden_indices=(), observation_variance=NOISE ** 2)
    empty = adapter.state_dict()
    moment = observed(adapter)
    contexts = {}
    for mode in MODES:
        adapter.load_state_dict(empty)
        for action in (*PROBES, *COMMANDS):
            for _ in range(6):
                adapter.update(moment, action, (effect(mode, action) + generator.gauss(0, NOISE),))
        contexts[mode] = adapter.state_dict()
    adapter.load_state_dict(empty)
    return adapter, contexts


def observed(adapter: SuccessorAdapter) -> SuccessorSnapshot:
    adapter.predictor.observe([(0.0,)])
    return adapter.capture()


def fixed_order() -> list[int]:
    """Greedily partition the complete bank using true, noiseless probe signatures."""
    ordered, remaining = [], list(PROBES)
    while remaining:
        def ambiguity(candidate: int) -> int:
            clusters = Counter(tuple(effect(mode, probe) for probe in (*ordered, candidate)) for mode in MODES)
            return sum(count * count for count in clusters.values())
        selected = min(remaining, key=ambiguity)
        remaining.remove(selected)
        ordered.append(selected)
    return ordered


def effective_action(adapter: SuccessorAdapter, moment: SuccessorSnapshot) -> int:
    forecasts = adapter.predict(moment, actions=COMMANDS, uncertainty=False)
    return min(zip(COMMANDS, forecasts), key=lambda entry: dist(entry[1].features, (1.0,)))[0]


def run_trial(detector: SuccessorContextFilter, mode: Mode | None, order: Sequence[int] | None,
              standard_noise: tuple[float, ...]) -> tuple[int, float, bool, float]:
    detector.reset()
    started = perf_counter()
    for attempt, noise in enumerate(standard_noise, start=1):
        moment = observed(detector.adapter)
        if order is None:
            scores = detector.probe_scores(moment, actions=PROBES)
            action = PROBES[max(range(len(scores)), key=scores.__getitem__)]
        else:
            action = order[attempt - 1]
        signal = effect(mode, action) if mode is not None else 4.0
        posterior = detector.observe(moment, action, (signal + noise,))
        context = posterior.resolve(THRESHOLD)
        if context is not None:
            detector.activate(context)
            selected = effective_action(detector.adapter, observed(detector.adapter))
            return attempt, float(mode is not None and effect(mode, selected) == 1), True, perf_counter() - started
        if posterior.unknown_probability >= THRESHOLD:
            return attempt, 0.0, False, perf_counter() - started
    return len(standard_noise), 0.0, False, perf_counter() - started


def switch_trials(adapter: SuccessorAdapter, contexts: dict[Mode, dict[str, Any]],
                  seed: int) -> dict[str, dict[str, float]]:
    generator = Random(seed)
    switch = SuccessorContextFilter(adapter, contexts, switch_probability=0.04, unknown_prior=0.0)
    fixed = SuccessorContextFilter(adapter, contexts, unknown_prior=0.0)
    delays = {"0.0": [], "0.04": []}
    for pair_index, (old, new) in enumerate(zip(MODES, reversed(MODES))):
        for detector in (fixed, switch):
            detector.reset()
        # Both detectors receive the same probe, predecessor activity, and noise.
        for step in range(20):
            moment = observed(adapter)
            scores = switch.probe_scores(moment, actions=PROBES)
            probe = PROBES[max(range(len(scores)), key=scores.__getitem__)]
            measured = (effect(old if step < 12 else new, probe) + generator.gauss(0, NOISE),)
            for key, detector in (("0.0", fixed), ("0.04", switch)):
                belief = detector.observe(moment, probe, measured)
                if step == 11 and max(belief.probabilities, key=lambda entry: entry[1])[0] != old:
                    raise RuntimeError("the initial regime was not identified")
                if step >= 12 and belief.resolve() == new and len(delays[key]) == pair_index:
                    delays[key].append(step - 11)
        for key in delays:
            if len(delays[key]) == pair_index:
                delays[key].append(None)
    return {key: _switch_summary(samples) for key, samples in delays.items()}


def _switch_summary(samples: list[int | None]) -> dict[str, float | None]:
    observed_delays = [value for value in samples if value is not None]
    return dict(recovered=len(observed_delays), cases=len(samples),
                median_probes=median(observed_delays) if observed_delays else None)


def audit(seed: int) -> dict[str, Any]:
    started = perf_counter()
    adapter, contexts = build_bank(seed)
    fitting = perf_counter() - started
    detector = SuccessorContextFilter(adapter, contexts, unknown_prior=0.05, unknown_variance=4)
    generator = Random(seed + 170)
    fixed = fixed_order()
    results = {arm: [] for arm in ARMS}
    full = {arm: [] for arm in ARMS[:-1]}
    for mode in MODES:
        for _ in range(4):
            noise = tuple(generator.gauss(0, NOISE) for _ in PROBES)
            passive = generator.sample(PROBES, len(PROBES))
            for arm, order in zip(ARMS, (fixed, passive, None)):
                short = run_trial(detector, mode, order, noise[:BUDGET])
                results[arm].append(short)
                if arm != "discriminating":
                    full[arm].append(run_trial(detector, mode, order, noise))
    novelty = [run_trial(detector, None, None, tuple(generator.gauss(0, NOISE) for _ in range(BUDGET)))
               for _ in range(24)]
    report: dict[str, Any] = {}
    for arm, rows in results.items():
        completed = [row for row in (full[arm] if arm in full else rows) if row[1]]
        report[arm] = dict(success=mean(row[1] for row in rows),
                           median_probes_when_successful=median(row[0] for row in completed) if completed else None,
                           full_budget_success=len(completed) / len(rows),
                           median_trial_us=median(row[3] for row in rows) * 1e6,
                           median_successful_trial_us=median(row[3] for row in completed) * 1e6 if completed else None,
                           false_commits=sum(row[2] and not row[1] for row in rows))
    return dict(seed=seed, known_trials=len(next(iter(results.values()))), probe_budget=BUDGET,
                bank_transition_count=len(MODES) * (len(PROBES) + len(COMMANDS)) * 6, bank_fit_seconds=fitting,
                bank_bytes=sum(len(json.dumps(state, separators=(",", ":"))) for state in contexts.values()),
                cold_active_us=results["discriminating"][0][3] * 1e6, unknown_trials=len(novelty), unknown_abstentions=sum(not row[2] for row in novelty),
                switch=switch_trials(adapter, contexts, seed + 1350), **report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=81)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("seeds must be positive")
    for seed in range(args.seed, args.seed + args.seeds):
        print(json.dumps(audit(seed)), flush=True)


if __name__ == "__main__":
    main()
