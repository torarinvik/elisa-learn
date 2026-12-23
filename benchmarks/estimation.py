"""CPU budgets for batched filters, trust updates, plan scores and bandit policies."""

from __future__ import annotations

import argparse
import os
from array import array
from functools import partial
from math import prod
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from elisa_learn import _cpu
from elisa_learn.estimation import CategoricalFilter, KalmanFilter, MixtureEstimator, ParticleWalk
from elisa_learn.exploration import LinearBandit, ThompsonSampling, UCB
from elisa_learn.models import BeliefPlanner, Imagined

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


def kalman(width: int, steps: int = 2048) -> tuple[Callable[[], object], Callable[[], object]]:
    transition = [[0.9 if i == j else 0.01 for i in range(width)] for j in range(width)]
    model = KalmanFilter(transition, [[1.0] + [0.0] * (width - 1)], mean=[0.5] * width,
                         covariance=[2.0] * width, noise=[0.01] * width, observation_noise=[0.25])
    observations = array("d", (float(i % 9) if i % 4 else float("nan") for i in range(steps)))
    scores = array("d", [0.0]) * steps

    def run() -> None:
        model.reset()
        model.filter_into(observations, scores)

    return run, lambda: (scores.tolist(), model.belief())


def particles(renew: float, count: int = 1024, steps: int = 512) -> tuple[Callable[[], object], Callable[[], object]]:
    model = ParticleWalk([(i % 4) * 0.01 for i in range(count)], variance=1.0, renew=renew)
    increments = array("d", [0.001]) * (count * steps)
    readings = array("d", [0.25]) * steps
    random = Random(0)
    draws = array("d", (random.random() for _ in readings))
    scores = array("d", [0.0]) * steps
    return (lambda: model.filter_into(increments, readings, draws, scores),
            lambda: (scores.tolist(), model.guesses))


def _transition(states: int) -> list[list[float]]:
    return [[0.75 if row == column else 0.25 / (states - 1) for column in range(states)] for row in range(states)]


def categorical(states: int, steps: int = 16384) -> tuple[Callable[[], object], Callable[[], object]]:
    model = CategoricalFilter(_transition(states), [[1.0]] * states, prior=array("d", [1.0] + [0.0] * (states - 1)))
    return (lambda: model.predict(dt=steps)), (lambda: model.belief().probabilities)


def categorical_smoothing(states: int, steps: int = 16384) -> tuple[Callable[[], object], Callable[[], object]]:
    model = CategoricalFilter(_transition(states), [[0.2, 0.8] if i % 2 else [0.8, 0.2] for i in range(states)])
    codes = array("I", ([0, 1, 2, 1] * ((steps + 3) // 4))[:steps])
    rows = array("d", [0.0]) * (states * steps)
    return (lambda: model.smooth_into(codes, rows)), rows.tolist


def mixture(count: int = 4, steps: int = 8192) -> tuple[Callable[[], object], Callable[[], object]]:
    random = Random(17)
    likelihoods = array("d", (-random.random() for _ in range(count * steps)))
    scores = array("d", [0.0]) * steps
    model = MixtureEstimator([None] * count, switch=0.0123)
    return model.prepare_combination(likelihoods, scores), lambda: (scores.tolist(), model.trust)


def plan_scores(members: int = 4, steps: int = 16, count: int = 128,
                features: int = 8) -> tuple[Callable[[], object], Callable[[], object]]:
    random = Random(7)

    def frame(*shape: object) -> memoryview[float]:
        values = array("f", (random.random() for _ in range(prod(shape))))
        return memoryview(values).cast("B").cast("f", shape)

    def predictor() -> SimpleNamespace:
        forecast = Imagined(frame(steps, count, features), frame(steps, count, features),
                            frame(steps, count), frame(steps, count))
        return SimpleNamespace(imagine=lambda plans: forecast)

    planner = BeliefPlanner([predictor() for _ in range(members)], gamma=0.93, caution=0.3, curiosity=0.2)
    plans, scores = range(count), array("d", [0.0]) * count
    return (lambda: planner.scores_into(plans, scores)), scores.tolist


def bandit(kind: type[LinearBandit] | type[ThompsonSampling] | type[UCB], steps: int = 16384, arms: int = 16,
           features: int = 4) -> tuple[Callable[[], object], Callable[[], object]]:
    random = Random(3)
    rewards = array("d", (random.random() for _ in range(steps * arms)))
    draws = array("d", (random.random() for _ in range(steps)))
    settings: dict[str, Any]
    settings, extra = dict(discount=0.98), {}
    if kind is ThompsonSampling:
        extra: dict[str, Any] = dict(samples=array("d", (random.gauss(0, 1) for _ in rewards)))
    if kind is LinearBandit:
        settings.update(features=features, drift=0.01)
        extra = dict(contexts=array("d", (random.uniform(-1, 1) for _ in range(steps * features))))
    policy = kind(arms, **settings)
    choices = array("I", [0]) * steps
    return policy.prepare_batch(rewards, draws, choices, **extra), lambda: (choices.tolist(), policy.counts)


# Each control is one public batched call at the sizes of benchmarks/prediction.
# Specify its name, the native entry it must cross into exactly once,
# and a builder of the call and of the state that call leaves behind.
CONTROLS = (
    *((f"Kalman filtering, width {width} x 2,048 steps", "track_filter", partial(kalman, width))
      for width in (2, 8)),
    *((f"particle walk, 1,024 particles x 512 steps, renew {renew}", "particle_walk", partial(particles, renew))
      for renew in (0.5, 1.0)),
    *((f"categorical prediction, {states} states x 16,384 transitions", "advance_belief_steps",
       partial(categorical, states)) for states in (2, 16)),
    *((f"categorical smoothing, {states} states x 16,384 steps", "smooth_situations",
       partial(categorical_smoothing, states)) for states in (2, 16)),
    ("mixture trust, 4 members x 8,192 steps", "combine_sequence", mixture),
    ("plan scores, 4 models x 128 plans", "plan_scores", plan_scores),
    ("UCB, 16,384 steps", "ucb_batch", partial(bandit, UCB)),
    ("Thompson sampling, 16,384 steps", "thompson_batch", partial(bandit, ThompsonSampling)),
    ("linear bandit, 4,096 steps", "linear_batch", partial(bandit, LinearBandit, steps=4096, arms=8)),
)


WARM_RUNS = 32


def first_state(build: Callable[[], tuple[Callable[[], object], Callable[[], Any]]]) -> Sequence[Any]:
    run, state = build()
    run()
    return state()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--cpu-budget", type=int, choices=(1, 5, 10), default=5)
    parser.add_argument("--compiler", default=os.environ.get("ELISAC", "elisac-stage1"))
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must include a warm-up and at least one measured sample")
    from benchmarks import _cpu_budget

    # The installed backend supplies the reference state of every control.
    expected = {name: first_state(build) for name, _, build in CONTROLS}
    entries = tuple(dict.fromkeys(entry for _, entry, _ in CONTROLS))
    with TemporaryDirectory() as directory:
        source = Path(__file__).resolve().parents[1] / "src/cpu.elisa"
        extension, clock = _cpu_budget.build(args.compiler, directory, source, "_cpu", entries)
        budget = _cpu_budget.Budget(clock, args.cpu_budget)
        with patch.multiple(_cpu, **{entry: getattr(extension, entry) for entry in entries}):
            for name, entry, build in CONTROLS:
                run, state = build()
                run()
                if state() != expected[name]:
                    raise RuntimeError(f"{name}: the instrumented backend differs from the installed one")
                # A sustained caller runs on specialized bytecode and warm caches.
                for _ in range(WARM_RUNS):
                    run()
                budget.check(name, entry, run, args.repeats)
        if not budget.passed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
