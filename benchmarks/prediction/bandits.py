"""Time interactive choices beside native batches with the same rewards.

The interactive policies draw their own random numbers, so their choices differ
from those of the batches, which must agree with each other.
"""

from __future__ import annotations

from array import array
from random import Random
from statistics import median
from time import process_time_ns
from typing import Any

from elisa_learn.exploration import LinearBandit, ThompsonSampling, UCB


def measure(kind: type[LinearBandit] | type[ThompsonSampling] | type[UCB], steps: int = 16384, arms: int = 16,
            repeats: int = 3) -> None:
    rng = Random(3)
    rewards = array("d", (rng.random() for _ in range(steps * arms)))
    draws = array("d", (rng.random() for _ in range(steps)))
    samples = array("d", (rng.gauss(0, 1) for _ in rewards))
    extra: dict[str, Any] = dict(samples=samples) if kind is ThompsonSampling else {}
    settings: dict[str, Any] = dict(discount=0.98)
    width = 4
    contexts = None
    if kind is LinearBandit:
        settings.update(features=width, drift=0.01)
        contexts = array("d", (rng.uniform(-1, 1) for _ in range(steps * width)))
        extra = dict(contexts=contexts)
    actual, output = array("I", [0]) * steps, array("I", [0]) * steps
    scalar, batch, prepared = [], [], []
    for _ in range(repeats):
        policy = kind(arms, **settings)
        start = process_time_ns()
        for step in range(steps):
            row = contexts[step * width:(step + 1) * width] if contexts is not None else None
            arm = policy.choose(row)
            policy.learn(arm, rewards[step * arms + arm], context=row)
        scalar.append(process_time_ns() - start)
        native = kind(arms, **settings)
        start = process_time_ns()
        native.run_into(rewards, draws, actual, **extra)
        batch.append(process_time_ns() - start)
        bound = kind(arms, **settings)
        run = bound.prepare_batch(rewards, draws, output, **extra)
        start = process_time_ns()
        run()
        prepared.append(process_time_ns() - start)
        if output != actual or bound.counts != native.counts:
            raise AssertionError("different choices or counts")
    print(kind.__name__, steps, arms, "interactive_ms", median(scalar) / 1e6,
          "batch_ms", median(batch) / 1e6, "prepared_ms", median(prepared) / 1e6,
          "speedup", median(scalar) / median(batch))


if __name__ == "__main__":
    for policy in UCB, ThompsonSampling:
        measure(policy)
    measure(LinearBandit, steps=4096, arms=8)
