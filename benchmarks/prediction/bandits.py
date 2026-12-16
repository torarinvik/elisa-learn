"""Compare interactive and native policies with the same rewards and draws."""

from array import array
from random import Random
from statistics import median
from time import process_time_ns

from elisa_latent_equilibrium.exploration import ThompsonSampling, UCB


class Replay:
    def __init__(self, draws, samples, arms):
        self.draws, self.samples, self.arms = draws, samples, arms
        self.step = self.arm = 0

    def choice(self, options):
        return options[int(self.draws[self.step] * len(options))]

    def gauss(self, mean, scale):
        sample = self.samples[self.step * self.arms + self.arm]
        self.arm += 1
        return mean + sample * scale


def measure(kind, steps=16384, arms=16, repeats=3):
    rng = Random(3)
    rewards = array("d", (rng.random() for _ in range(steps * arms)))
    draws = array("d", (rng.random() for _ in range(steps)))
    samples = array("d", (rng.gauss(0, 1) for _ in rewards))
    extra = dict(samples=samples) if kind is ThompsonSampling else {}
    expected = array("I", [0]) * steps
    actual = expected[:]
    scalar, batch, prepared = [], [], []
    for _ in range(repeats):
        policy = kind(arms, discount=0.98)
        replay = Replay(draws, samples, arms)
        policy._random = replay
        start = process_time_ns()
        for step in range(steps):
            replay.step, replay.arm = step, 0
            arm = policy.choose()
            expected[step] = arm
            policy.learn(arm, rewards[step * arms + arm])
        scalar.append(process_time_ns() - start)
        native = kind(arms, discount=0.98)
        start = process_time_ns()
        native.run_into(rewards, draws, actual, **extra)
        batch.append(process_time_ns() - start)
        bound = kind(arms, discount=0.98)
        output = array("I", [0]) * steps
        run = bound.prepare_batch(rewards, draws, output, **extra)
        start = process_time_ns()
        run()
        prepared.append(process_time_ns() - start)
        if output != expected or actual != expected or policy.counts != native.counts or bound.counts != policy.counts:
            raise AssertionError("different choices or counts")
    print(kind.__name__, steps, arms, "interactive_ms", median(scalar) / 1e6,
          "batch_ms", median(batch) / 1e6, "prepared_ms", median(prepared) / 1e6,
          "speedup", median(scalar) / median(batch))


if __name__ == "__main__":
    for policy in UCB, ThompsonSampling:
        measure(policy)
