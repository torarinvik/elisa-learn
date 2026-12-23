"""Rewards that come late, among much that does not matter."""

from __future__ import annotations

from array import array
from random import Random
from typing import TYPE_CHECKING

from elisa_learn import PolicyTrainer, RowTrainer

from .harness import Benchmark, network

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics
    from .harness import Arm, Meter

INPUTS, HIDDEN, ENVIRONMENTS, WAITS = 32, 8, 64, 3
TIMING: Dynamics = {"dt": 0.1, "tau_m": 0.1, "tau_r": 0.1}


class LateReward:
    """The first input says which of two actions is right, all others change at random, and the reward comes later."""

    def __init__(self, seed: int) -> None:
        self._generator = Random(seed)

    def noise(self) -> array[float]:
        return array("f", (self._generator.gauss(0, 1) for _ in range(ENVIRONMENTS * INPUTS)))

    def begin(self) -> tuple[array[float], list[int]]:
        """Every environment's first screen, and the actions that are right."""
        screens, right = self.noise(), [self._generator.randrange(2) for _ in range(ENVIRONMENTS)]
        for row, action in enumerate(right):
            screens[row * INPUTS] = 2.0 * action - 1.0
        return screens, right


def late_reward(hidden: bool) -> Arm:
    def arm(meter: Meter, seed: int, rollouts: int = 400) -> None:
        model = network((INPUTS, HIDDEN, 3), batch=ENVIRONMENTS, seed=seed)
        if not hidden:
            model.set_eta_scale(0, 0.0)
        policy, reader = PolicyTrainer(model, **TIMING, gamma=0.95, optimizer="adam", seed=seed), RowTrainer(model)
        world, silence = LateReward(seed), array("f", [0.0]) * ENVIRONMENTS
        unseen = LateReward(seed + 1000)
        for rollout in range(rollouts):
            screens, right = world.begin()
            with meter.learning():
                chosen = policy.start(screens)
                for wait in range(WAITS):
                    late = wait == WAITS - 1
                    policy.step([1.0 if own == best else -1.0 for own, best in zip(chosen, right)] if late else silence,
                                world.noise(), [late] * ENVIRONMENTS)
                policy.learn(0.01)
            if rollout % 20 == 19:
                correct = 0
                for _ in range(4):
                    screens, right = unseen.begin()
                    rates = reader.rows(screens)
                    correct += sum((rates[3 * row + 1] > rates[3 * row]) == best for row, best in enumerate(right))
                meter.score(correct / (4 * ENVIRONMENTS), (rollout + 1) * ENVIRONMENTS * WAITS)
        meter.answer(lambda: reader.rows(screens))
        meter.holds(model)
    return arm


BENCHMARKS = {
    "late-reward": Benchmark("which of 32 inputs a reward three steps later was about", 0.9,
                             {"hidden layer fixed": late_reward(False), "hidden layer learns": late_reward(True)}),
}
