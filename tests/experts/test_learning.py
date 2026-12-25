"""What networks of experts learn from signals and from rewards."""

from __future__ import annotations

from array import array
from random import Random
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn.experts import ExpertNetwork

from .members import networks, put_back
from .test_network import INPUTS, OUTPUTS, ROWS, network, noise, team

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from elisa_learn import MultilayerGLE
    from elisa_learn._types import Floats


def parameters(model: MultilayerGLE) -> list[Floats]:
    """A network's weights and biases themselves."""
    return [buffer for layer in model.layers for buffer in (layer.weights, layer.bias)]


class GradientTests(unittest.TestCase):
    def check(self, build: Callable[..., Any]) -> None:
        inputs, signals = noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, 2)

        def total(experts: ExpertNetwork, values: array[float] = inputs) -> float:
            return sum(map(float.__mul__, experts.rows(values), signals)) / ROWS

        experts = build()
        total(experts)
        before = list(networks(experts))
        experts.signals[:] = signals
        below = experts.backward(input_signals=True)
        experts.step(1.0)
        nudged = build()
        for number, (old, new) in enumerate(zip(before, networks(experts))):
            for which, (start, end) in enumerate(zip(parameters(old), parameters(new))):
                for place in range(0, len(start), 3):
                    totals = []
                    for nudge in (1e-2, -1e-2):
                        other = old.copy()
                        parameters(other)[which][place] += nudge
                        put_back(nudged, number, other)
                        totals.append(total(nudged))
                    self.assertAlmostEqual(end[place] - start[place], (totals[0] - totals[1]) / 2e-2, delta=2e-3)
            put_back(nudged, number, old)
        for place in range(len(inputs)):
            totals = []
            for nudge in (1e-2, -1e-2):
                values = inputs[:]
                values[place] += nudge
                totals.append(total(nudged, values))
            self.assertAlmostEqual(below[place] / ROWS, (totals[0] - totals[1]) / 2e-2, delta=2e-3)

    def test_one_answer(self) -> None:
        self.check(lambda: team(keep=1))

    def test_mixed_answers(self) -> None:
        self.check(lambda: team(keep=2))
        self.check(lambda: team(keep=3))

    def test_sleeping_layers_keep_their_slots_between_active_and_nested_members(self) -> None:
        def build() -> ExpertNetwork:
            members = [network(INPUTS, OUTPUTS, seed=1), network(INPUTS, 5, 4, OUTPUTS, seed=2),
                       team(seed=3), network(INPUTS, 3, OUTPUTS, seed=4)]
            experts = ExpertNetwork(members, network(INPUTS, len(members), seed=6), keep=3)
            experts.sleep(1)
            return experts

        self.check(build)

    def test_networks_of_networks(self) -> None:
        self.check(lambda: ExpertNetwork([team(seed=1), network(INPUTS, 4, OUTPUTS, seed=20), team(seed=30)],
                                         network(INPUTS, 3, seed=40), keep=2))


class RewardTests(unittest.TestCase):
    def train(self, experts: ExpertNetwork, updates: int, target: Callable[..., Any], rewards: Sequence[float] | None = None,
              eta: float = 0.02, size: int = ROWS * 2) -> float:
        generator = Random(3)
        for _ in range(updates):
            rows = [[generator.uniform(-1, 1) for _ in range(INPUTS)] for _ in range(size)]
            answers = experts.rows(array("f", (value for row in rows for value in row)), explore=True)
            wanted = [value for row in rows for value in target(row)]
            misses = array("f", (goal - answer for goal, answer in zip(wanted, answers)))
            earned = [-sum(miss * miss for miss in misses[row * OUTPUTS:(row + 1) * OUTPUTS]) for row in range(size)]
            experts.learn(eta, misses, rewards=earned)
        return sum(earned) / size

    def test_the_router_learns_who_knows(self) -> None:
        """Two experts already know one half of the world each; only the rewards say which."""
        knowing = [network(INPUTS, OUTPUTS, seed=place) for place in range(2)]
        for expert, sign in zip(knowing, (1.0, -1.0)):
            expert.layers[0].weights[:] = array("f", [0.0, sign, 0.0, 0.0, 0.0, sign])
            expert.layers[0].bias[:] = array("f", [0.0, 0.0])
            expert.set_eta_scale(0, 0.0)
        experts = ExpertNetwork(knowing, network(INPUTS, 8, 2), optimizer="adam")

        def target(row: list[float]) -> tuple[float, float]:
            return (row[1], row[2]) if row[0] > 0 else (-row[1], -row[2])

        self.train(experts, 600, target)
        experts.rows(array("f", [0.8, 0.5, 0.5, -0.8, 0.5, 0.5]))
        self.assertEqual(experts.chosen, [[0], [1]])

    def test_costly_experts_are_kept_for_what_needs_them(self) -> None:
        """Both could answer, but the large one costs more."""
        used = []
        for price in (0.0, 0.3):
            experts = ExpertNetwork([network(INPUTS, 64, OUTPUTS, seed=1), network(INPUTS, OUTPUTS, seed=2)],
                                    network(INPUTS, 2), price=price, optimizer="adam", seed=4)
            self.train(experts, 400, lambda row: (row[0], row[1]))
            start = experts.usage
            self.train(experts, 20, lambda row: (row[0], row[1]))
            used.append((experts.usage[0] - start[0]) / sum(now - then for now, then in zip(experts.usage, start)))
        self.assertLess(used[1], 0.1)
        self.assertLess(used[1], used[0])

    def test_indecision_can_be_kept_up(self) -> None:
        chances = []
        for entropy in (0.0, 1.0):
            experts = team(keep=1, optimizer="adam", entropy=entropy)
            for _ in range(300):
                experts.rows(noise(ROWS * INPUTS), explore=True)
                experts.learn(0.02, rewards=[float(row[0] == 1) for row in experts.chosen])
            experts.usage = [0] * 3
            for _ in range(50):
                experts.rows(noise(ROWS * INPUTS), explore=True)
            chances.append(experts.usage[1] / sum(experts.usage))
        self.assertGreater(chances[0], 0.9)
        self.assertLess(chances[1], 0.9)
        self.assertGreater(chances[1], 0.4)

    def test_rewards_reach_the_routers_below(self) -> None:
        """Only one expert, two routers down, is ever rewarded."""
        below = ExpertNetwork([network(INPUTS, OUTPUTS, seed=place) for place in range(2)], network(INPUTS, 2),
                              optimizer="adam")
        experts = ExpertNetwork([network(INPUTS, OUTPUTS, seed=7), below], network(INPUTS, 2), optimizer="adam")
        inner = experts.inner(1)
        for _ in range(400):
            experts.rows(noise(ROWS * INPUTS), explore=True)
            asked = iter(inner.chosen)
            inside = [next(asked)[0] if row == [1] else None for row in experts.chosen]
            experts.learn(0.02, rewards=[float(place == 1) for place in inside])
        experts.rows(noise(ROWS * INPUTS))
        self.assertEqual(experts.chosen, [[1]] * ROWS)
        self.assertEqual(inner.chosen, [[1]] * ROWS)
        with self.assertRaisesRegex(ValueError, "shape"):
            experts.reward([1.0])


if __name__ == "__main__":
    unittest.main()
