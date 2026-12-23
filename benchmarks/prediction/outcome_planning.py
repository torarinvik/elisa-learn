"""Learn to route around stochastic outcomes from individual logged transitions."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
import json
from random import Random
from statistics import mean, median
from time import perf_counter
from typing import TYPE_CHECKING

from elisa_learn import (ContingentSuccessorPlanner, ObservationOutcome, OutcomeSuccessor,
                                     SuccessorEvent, SuccessorPredictor)

if TYPE_CHECKING:
    from elisa_learn import ContingentDecision
    from elisa_learn._types import Device, Dynamics

    # What was seen, the action, and what it led to.
    Transition = tuple[tuple[float, float], int, SuccessorEvent]


OPEN, ALTERNATE, SETTLE, LEFT, RIGHT = range(5)
FIRST = (OPEN, ALTERNATE, SETTLE)
FINISH = (LEFT, RIGHT)
LEFT_SCREEN, RIGHT_SCREEN = (-1.0, 0.0), (1.0, 0.0)
BRANCHES = (SuccessorEvent(LEFT_SCREEN), SuccessorEvent(RIGHT_SCREEN),
            SuccessorEvent((-2.0, 0.0)), SuccessorEvent((2.0, 0.0)))
SETTLED, MISSED, REACHED = (SuccessorEvent((), reward, True) for reward in (0.55, 0.0, 1.0))
EVENTS = (BRANCHES, BRANCHES, (SETTLED,), (MISSED, REACHED), (MISSED, REACHED))
BATCH, HORIZON, BUDGET = 16, 2, 24
TIMING: Dynamics = {"dt": 0.125, "tau_m": 0.125, "tau_r": 0.125}


def menu(observation: tuple[float, float]) -> tuple[int, ...]:
    if observation[0] == 0.0 and observation[1] != 0.0:
        return FIRST
    if observation in (LEFT_SCREEN, RIGHT_SCREEN):
        return FINISH
    return ()


def probabilities(quality: float, action: int) -> tuple[float, ...]:
    recoverable = 0.54 + 0.36 * quality * (1 if action == OPEN else -1)
    return (recoverable / 2,) * 2 + ((1.0 - recoverable) / 2,) * 2


def collect(seed: int) -> list[Transition]:
    generator = Random(seed)
    rows = [(observation, action, REACHED if (observation == LEFT_SCREEN) == (action == LEFT) else MISSED)
            for observation, action in product((LEFT_SCREEN, RIGHT_SCREEN), FINISH) for _ in range(32)]
    for quality, action in product((-1.0, -0.75, -0.40, 0.40, 0.75, 1.0), FIRST):
        events = ((SETTLED,) * 16 if action == SETTLE
                  else generator.choices(BRANCHES, weights=probabilities(quality, action), k=96))
        rows.extend(((0.0, quality), action, event) for event in events)
    return rows


def point_target(event: SuccessorEvent) -> tuple[float, ...]:
    return (*((0.0, 0.0) if not event.observation else event.observation), event.reward, float(event.terminal))


def point_outcomes(action: int, forecast: tuple[float, ...]) -> tuple[ObservationOutcome, ...]:
    signed_screen, quality, reward, terminal = forecast
    if action in (*FINISH, SETTLE):
        return (ObservationOutcome((), 1.0, reward, True),)
    closest = float(max(-2, min(2, round(signed_screen))))
    return (ObservationOutcome((closest, 0.0), 1.0, reward, terminal >= 0.5),)


@dataclass(frozen=True)
class Fitted:
    predictor: SuccessorPredictor
    outcomes: Callable[[int, tuple], tuple[ObservationOutcome, ...]]
    seconds: float
    training_device_bytes: int | None


def fit(rows: list[Transition], seed: int, passes: int, arm: str, device: Device = "cpu",
        replay: bool = False) -> Fitted:
    generator = Random(seed + 1000)
    order = list(range(len(rows)))
    categorical = arm == "distribution"
    model = (OutcomeSuccessor.from_widths(BATCH, 2, (14,), EVENTS, seed=seed, device=device, **TIMING)
             if categorical else SuccessorPredictor(BATCH, 2, (14,), len(EVENTS), 4,
                                                    seed=seed, device=device, **TIMING))
    started = perf_counter()
    kept = None
    if replay:
        kept = model.keep_replay(*([[value] for value in column] for column in zip(*rows)))
    for _ in range(passes):
        generator.shuffle(order)
        batches = [order[first:first + BATCH] for first in range(0, len(order), BATCH)]
        if kept is not None:
            model.train_replay(kept, batches, eta=0.012)
            continue
        for batch in batches:
            observations, actions, events = zip(*(rows[example] for example in batch))
            targets = events if categorical else tuple(map(point_target, events))
            model.train_blocks([observations], [actions], [targets], block=1, eta=0.012, start=True)
    elapsed = perf_counter() - started
    network = model.predictor.network if categorical else model.network
    device_metrics = network.device_metrics
    memory = None if device_metrics is None else device_metrics["allocated_bytes"] + (0 if kept is None else kept.device_bytes)
    actor = model.with_batch(1, device="cpu")
    return (Fitted(actor.predictor, actor.distribution, elapsed, memory) if categorical
            else Fitted(actor, point_outcomes, elapsed, memory))


def panels() -> tuple[tuple[float, float], ...]:
    return tuple((0.0, sign * (0.48 + index * 0.041))
                 for sign, index in product((-1, 1), range(12)))


def measured_reward(plan: ContingentDecision, observation: tuple[float, float]) -> float:
    if plan.action == SETTLE:
        return SETTLED.reward
    valid = 0.0
    for event, probability in zip(BRANCHES, probabilities(observation[1], plan.action)):
        branch = plan.after(event.observation)
        if event.observation in (LEFT_SCREEN, RIGHT_SCREEN) and branch is not None and branch.decision is not None:
            valid += probability * (branch.decision.action == (LEFT if event.observation == LEFT_SCREEN else RIGHT))
    return valid


def evaluate(model: Fitted, budget: int = BUDGET) -> dict[str, float]:
    planner = ContingentSuccessorPlanner((model.predictor,), max_outcomes=len(BRANCHES))
    rewards, oracles, errors, latencies, forecasts, choices, imagined = [], [], [], [], [], [], []
    for observation in panels():
        started = perf_counter()
        model.predictor.reset_state()
        activity = model.predictor.encode([observation])
        result = planner.plan(observation, (1.0,), menu, lambda _, action, score: model.outcomes(action, score),
                              horizon=HORIZON, max_evaluations=budget)
        latencies.append((perf_counter() - started) * 1e6)
        forecasts.append(result.evaluations)
        imagined.append(result.imagined_steps)
        rewards.append(measured_reward(result.decision, observation))
        best = OPEN if observation[1] > 0 else ALTERNATE
        choices.append(result.decision.action == best)
        oracles.append(sum(probabilities(observation[1], best)[:2]))
        hidden = tuple(activity[0, 0, unit] for unit in range(activity.shape[2]))
        for action, scores in zip((OPEN, ALTERNATE), model.predictor.predict(hidden, actions=(OPEN, ALTERNATE))):
            estimate = {(item.observation, item.terminal): item.probability for item in model.outcomes(action, scores)}
            true = {(event.observation, event.terminal): probability
                    for event, probability in zip(BRANCHES, probabilities(observation[1], action))}
            errors.append(sum((estimate.get(key, 0.0) - true.get(key, 0.0)) ** 2 for key in estimate.keys() | true.keys()))
    return {"expected_reward": mean(rewards), "oracle_reward": mean(oracles), "first_action_accuracy": mean(choices),
            "probability_squared_error": mean(errors), "median_forecasts": median(forecasts),
            "median_imagined_steps": median(imagined),
            "median_decision_us": median(latencies), "p95_decision_us": sorted(latencies)[int(.95 * len(latencies))]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--passes", type=int, default=12)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--replay", action="store_true", help="Add an outcome model fit with GPU-resident replay.")
    parser.add_argument("--device", choices=("cpu", "metal", "cuda", "rocm"), default="cpu")
    args = parser.parse_args()
    if min(args.seeds, args.passes) < 1:
        parser.error("seeds and passes must be positive")
    if args.replay and args.device == "cpu":
        parser.error("--replay requires a GPU")
    if args.budget < len(FIRST):
        parser.error("budget must cover every action at the first decision")
    for seed in range(args.seed, args.seed + args.seeds):
        rows = collect(seed)
        for label in ("point", "distribution", *(("distribution_replay",) if args.replay else ())):
            replay = label == "distribution_replay"
            model = fit(rows, seed, args.passes, "distribution" if replay else label, args.device, replay)
            print(json.dumps({"seed": seed, "arm": label, "device": args.device, "logged_transitions": len(rows),
                              "training_seconds": model.seconds, "training_device_bytes": model.training_device_bytes,
                              "forecast_budget": args.budget, **evaluate(model, args.budget)}))


if __name__ == "__main__":
    main()
