"""Learn models of a world, follow it, plan in it and recognize contexts: the time of each and what of it is Python's."""

from __future__ import annotations

import gc
from argparse import ArgumentParser
from array import array
from random import Random
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import TYPE_CHECKING, Final, NamedTuple

from benchmarks import _cpu_budget, _library_budget
from elisa_learn import SuccessorAdapter, SuccessorContextFilter, SuccessorPredictor
from elisa_learn.models import BeliefPlanner, WorldModel

if TYPE_CHECKING:
    from collections.abc import Callable

    from benchmarks._cpu_budget import Budget

ACTIONS: Final = 4
WINDOWS: Final = 7


class Size(NamedTuple):
    """How much one call works on."""

    features: int
    hidden: int
    batch: int
    steps: int
    candidates: int


SIZES: Final = {"small": Size(4, 16, 8, 16, 16), "large": Size(32, 256, 64, 32, 128)}


class Control(NamedTuple):
    """One public call, the function of the library that it enters last, and what it is where that is not sustained work."""

    entry: str
    run: Callable[[], object]
    kind: tuple[str, str] | None = None
    # How often it enters which functions, or None for that one alone.
    crossings: dict[str, int] | None = None


def noise(length: int, seed: int) -> array[float]:
    random = Random(seed)
    return array("f", (random.gauss(0, 1) for _ in range(length)))


def choices(length: int, seed: int) -> list[int]:
    random = Random(seed)
    return [random.randrange(ACTIONS) for _ in range(length)]


def controls(size: Size) -> dict[str, Control]:
    """Every workload of this size, with models of its own."""
    features, hidden, batch, steps, candidates = size
    model, other = (WorldModel(features, actions=ACTIONS, state=hidden, hidden=(hidden,), batch=batch, seed=seed, threads=1)
                    for seed in range(2))
    shown, taken = noise((steps + 1) * batch * features, 1), model.actions.encode(choices(steps * batch, 2))
    rewards, stretch = noise(steps * batch, 3), noise(batch * steps * features, 4)
    planner, plans = BeliefPlanner([model, other], curiosity=0.1), [choices(8, seed) for seed in range(candidates)]
    scores = array("d", bytes(8 * candidates))
    predictor = SuccessorPredictor(1, features, (hidden,), ACTIONS, 4, dt=0.5, tau_m=1.0, tau_r=1.0)
    adapter = SuccessorAdapter(predictor, hidden_indices=range(4))
    contexts = {}
    for name in range(4):
        predictor.observe([noise(features, 10 + name)])
        adapter.update(adapter.capture(), 0, noise(4, 20 + name))
        contexts[name] = adapter.state_dict()
    known, moment, length = SuccessorContextFilter(adapter, contexts, switch_probability=0.05), adapter.capture(), steps * batch
    activity, said, outcomes = noise(length * hidden, 30), noise(length * ACTIONS * 4, 31), noise(length * 4, 32)
    done = array("Q", choices(length, 2))
    return {
        "corrections, learning a stretch": Control("correction_follow", lambda: adapter.follow(activity, said, done, outcomes), crossings={
            "correction_grown": 1, "correction_follow": 1}),
        "contexts, following a stretch": Control("context_read", lambda: known.follow(activity, said, done, outcomes), crossings={
            "context_follow": 1, "context_read": 1}),
        "contexts, one probe": Control("context_probe", lambda: known.probe_scores(moment, actions=range(ACTIONS)),
                                       ("single step", "contexts, following a stretch")),
        "world, learning a block": Control("world_learn", lambda: model.learn(shown, taken, rewards=rewards, eta=1e-4)),
        "world, following a stretch": Control("world_follow", lambda: model.follow(stretch, taken)),
        "world, planning four rounds": Control("world_imagine", lambda: planner.plan(8, candidates=candidates, rounds=4), crossings={
            "plans_cells": 1, "plans_begin": 1, "worlds_plan": 1, "plans_best": 1, "world_imagine": 2}),
        "world, one prediction": Control("world_predict", lambda: model.predict(1), ("single step", "world, following a stretch")),
        "world, scores of listed plans": Control("worlds_score", lambda: planner.scores_into(plans, scores),
                                                 ("conversion", "world, planning four rounds")),
    }


def measure(size: str, budget: Budget | None = None) -> None:
    """Print the time of each call or, with a budget, check what of it is Python's."""
    for name, (entry, run, kind, crossings) in controls(SIZES[size]).items():
        run()
        gc.collect()
        if budget:
            form = None if kind is None else (kind[0], f"{size}: {kind[1]}")
            budget.check(f"{size}: {name}", entry, run, WINDOWS, expected_calls=crossings or 1, form=form)
            continue
        durations = []
        for _ in range(WINDOWS):
            started = perf_counter_ns()
            run()
            durations.append(perf_counter_ns() - started)
        print(f"{size:6} {name:32} {median(durations) / 1000:10.1f} µs")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-budget", type=int, choices=(1, 5, 10), help="fail where Python takes more percent of the CPU")
    options = parser.parse_args()
    if not options.cpu_budget:
        for size in SIZES:
            measure(size)
        return
    with TemporaryDirectory() as directory:
        clocks = _library_budget.build(directory)
        budget = _cpu_budget.Budget(clocks, options.cpu_budget)
        with _library_budget.timed(clocks):
            for size in SIZES:
                measure(size, budget)
    if not budget.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
