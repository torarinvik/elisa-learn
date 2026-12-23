"""Learn one-step effects, then evaluate navigation across held-out detour routes."""

from __future__ import annotations

import argparse
from collections import deque
import json
from random import Random
from statistics import median
from time import perf_counter
from typing import TYPE_CHECKING

from elisa_learn import SuccessorPlanner, SuccessorPredictor

if TYPE_CHECKING:
    from collections.abc import Sequence

    from elisa_learn._types import Dynamics

LAYOUTS = {
    "aisles": (
        ".......",
        ".#####.",
        ".......",
        ".#####.",
        ".......",
        ".#####.",
        ".......",
    ),
    "staggered": (
        ".......",
        "#####..",
        ".......",
        "..#####",
        ".......",
        ".#####.",
        ".......",
    ),
}
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
ACTIONS = tuple(range(len(MOVES)))
TIME: Dynamics = {"dt": 0.125, "tau_m": 0.125, "tau_r": 0.125}


class Board:
    def __init__(self, layout: tuple[str, ...]) -> None:
        self.cells = tuple((row, col) for row, line in enumerate(layout) for col, symbol in enumerate(line)
                           if symbol == ".")
        lookup = {location: number for number, location in enumerate(self.cells)}
        self.steps = tuple(tuple(lookup.get((row + dr, col + dc), number) for dr, dc in MOVES)
                           for number, (row, col) in enumerate(self.cells))
        self.observations = tuple(tuple(float(other == cell) for other in range(len(self.cells)))
                                  for cell in range(len(self.cells)))

    def distance(self, start: int, goal: int) -> int:
        first, second = self.cells[start], self.cells[goal]
        return abs(first[0] - second[0]) + abs(first[1] - second[1])

    def shortest(self, start: int) -> dict[int, int]:
        distance = {start: 0}
        todo = deque([start])
        while todo:
            cell = todo.popleft()
            for successor in self.steps[cell]:
                if successor not in distance:
                    distance[successor] = distance[cell] + 1
                    todo.append(successor)
        return distance

    def routes(self, seed: int, count: int) -> list[tuple[int, int, int]]:
        matching = [(start, goal, steps) for start in range(len(self.cells))
                    for goal, steps in self.shortest(start).items()
                    if steps >= 6 and steps >= self.distance(start, goal) + 4]
        return Random(seed).sample(matching, min(count, len(matching)))


def position(observation: Sequence[float]) -> int:
    return max(range(len(observation)), key=observation.__getitem__)


def fit(board: Board, seed: int, passes: int) -> tuple[SuccessorPredictor, int, float]:
    """Collect each state-action transition once, with no goal or route in the training data."""
    transitions = [(board.observations[cell], action, board.observations[next_cell])
                   for cell, row in enumerate(board.steps) for action, next_cell in enumerate(row)]
    width, batch = len(board.cells), 16
    learner = SuccessorPredictor(batch, width, (48,), len(ACTIONS), width, seed=seed, **TIME)
    generator = Random(seed)
    started = perf_counter()
    for epoch in range(passes):
        fraction = epoch / passes
        rate = 0.014 * (1.0 - fraction) + 0.001
        generator.shuffle(transitions)
        for first in range(0, len(transitions), batch):
            chosen = transitions[first:first + batch]
            slots = chosen + [(board.observations[0], None, board.observations[0])] * (batch - len(chosen))
            frames, actions, targets = zip(*slots)
            learner.train_blocks([frames], [actions], [targets], block=1, eta=rate, start=True)
    return learner.with_batch(1), len(transitions), perf_counter() - started


def one_step_accuracy(board: Board, predictor: SuccessorPredictor) -> float:
    correct = 0
    for cell, next_cells in enumerate(board.steps):
        predictor.reset_state()
        predictor.encode([board.observations[cell]])
        outcomes = predictor.network.layers[-1].rates
        width = len(board.cells)
        correct += sum(position(outcomes[action * width:(action + 1) * width]) == expected
                       for action, expected in enumerate(next_cells))
    return correct / (len(board.cells) * len(ACTIONS))


def play(board: Board, routes: list[tuple[int, int, int]], predictor: SuccessorPredictor, horizon: int, beam_width: int,
         budget: int, *, prune: bool = True, search: str = "beam", reuse: bool = False,
         slip: bool = False) -> dict[str, float]:
    planner = SuccessorPlanner(predictor, beam_width=beam_width,
                               to_observation=lambda outcome: board.observations[position(outcome)],
                               state_key=position if prune else None)
    trials, latencies = [], []
    evaluations = imagined = decisions = searches = mismatches = 0
    for start, goal, shortest in routes:
        actual = start
        retained = ()
        expected = None
        predictor.reset_state()
        for steps in range(1, shortest + 5):
            observed = board.observations[actual]
            started = perf_counter()
            predictor.observe([observed])
            if retained and actual != expected:
                mismatches += 1
                retained = ()
            if not retained:
                selected = planner.plan(
                    observed, ACTIONS,
                    lambda features, path: -board.distance(position(features), goal) + 0.01 * features[position(features)],
                    terminal=lambda features, path: position(features) == goal,
                    horizon=horizon, max_evaluations=budget, search=search,
                )
                searches += 1
                if selected is not None:
                    evaluations += selected.evaluations
                    imagined += selected.imagined_steps
                    retained = tuple(zip(selected.actions, map(position, selected.predictions)))
            latencies.append(perf_counter() - started)
            decisions += 1
            if not retained:
                break
            action, expected = retained[0]
            retained = retained[1:] if reuse else ()
            if not slip or steps != 2:
                actual = board.steps[actual][action]
            if actual == goal:
                break
        trials.append((actual == goal, steps, shortest))
    return {"success": sum(trial[0] for trial in trials) / len(trials),
            "searches_per_route": searches / len(routes), "observed_prediction_mismatches": mismatches,
            "forecast_evaluations_per_route": evaluations / len(routes),
            "mean_extra_moves_on_success": (sum(steps - shortest for ok, steps, shortest in trials if ok)
                                            / max(1, sum(ok for ok, _, _ in trials))),
            "median_decision_us": median(latencies) * 1e6,
            "p95_decision_us": sorted(latencies)[int(0.95 * len(latencies))] * 1e6,
            "mean_evaluations_per_decision": evaluations / decisions,
            "mean_imagined_steps_per_decision": imagined / decisions}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--routes", type=int, default=60)
    parser.add_argument("--passes", type=int, default=96)
    parser.add_argument("--beam", type=int, default=6)
    parser.add_argument("--budget", type=int, default=192)
    parser.add_argument("--horizon", type=int, default=22)
    args = parser.parse_args()
    if min(args.seeds, args.routes, args.passes, args.beam, args.budget, args.horizon) < 1:
        parser.error("seeds, routes, passes, beam, budget and horizon must be positive")
    for seed in range(args.seed, args.seed + args.seeds):
        for name, layout in LAYOUTS.items():
            board = Board(layout)
            routes = board.routes(seed + 500, args.routes)
            predictor, count, seconds = fit(board, seed, args.passes)
            result = {"seed": seed, "layout": name, "routes": len(routes), "one_step_training_transitions": count,
                      "training_seconds": seconds, "one_step_accuracy": one_step_accuracy(board, predictor),
                      "beam": args.beam, "budget": args.budget, "horizon": args.horizon}
            result["greedy"] = play(board, routes, predictor, 1, args.beam, args.budget)
            result["two_steps"] = play(board, routes, predictor, 2, args.beam, args.budget)
            result["beam_search"] = play(board, routes, predictor, args.horizon, args.beam, args.budget)
            result["graph_search"] = play(board, routes, predictor, args.horizon, args.beam, args.budget,
                                                 search="graph")
            result["verify_and_reuse"] = play(board, routes, predictor, args.horizon, args.beam, args.budget,
                                                    search="graph", reuse=True)
            result["interrupted_reuse"] = play(board, routes, predictor, args.horizon, args.beam, args.budget,
                                                     search="graph", reuse=True, slip=True)
            result["without_state_key"] = play(board, routes, predictor, args.horizon, args.beam, args.budget,
                                                         prune=False)
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
