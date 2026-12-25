"""Experts that compete, specialise and multiply."""

from __future__ import annotations

from array import array
from random import Random
from statistics import median
from typing import Any
import unittest

from elisa_learn import MultilayerGLE
from elisa_learn.experts import ExpertNetwork, SpecialisingExperts

from .members import networks


def network(*widths: int, batch: int = 64, seed: int = 0) -> MultilayerGLE:
    return MultilayerGLE.from_widths(batch, widths, seed=seed)


def experts(count: int, seed: int = 1, **options: Any) -> ExpertNetwork:
    settings: dict[str, Any] = {"optimizer": "adam", **options}
    return ExpertNetwork([network(2, 1, seed=seed + place) for place in range(count)],
                         network(2, 16, count, seed=seed), **settings)


def first_weights(team: ExpertNetwork) -> list[list[float]]:
    return [list(team.network(place).layers[0].weights) for place in range(len(team))]


class Quarters:
    """A different line in each quarter of the plane."""

    LINES = ((2.0, -1.0, 0.0), (-2.0, 3.0, 1.0), (1.0, 1.0, -1.0), (-3.0, 0.5, 0.0))

    def __init__(self, seed: int = 1, spread: float = 0.0) -> None:
        self._generator, self._spread = Random(seed), spread

    def rows(self, count: int = 64) -> tuple[array[float], array[float]]:
        generator, inputs, targets = self._generator, array("f"), array("f")
        for _ in range(count):
            across, up = generator.uniform(-1, 1), generator.uniform(-1, 1)
            inputs.extend((across, up))
            own = self.LINES[2 * (across > 0) + (up > 0)]
            targets.append(own[0] * across + own[1] * up + own[2] + generator.gauss(0, self._spread))
        return inputs, targets

    @staticmethod
    def error(team: ExpertNetwork) -> float:
        inputs, targets = Quarters(99).rows(2000)
        return sum((aim - own) ** 2 for aim, own in zip(targets, team.rows(inputs))) / 2000


class CompetingTests(unittest.TestCase):
    def test_experts_divide_the_work(self) -> None:
        team, world = experts(4, seed=2), Quarters()
        learner = SpecialisingExperts(team, most=0)
        errors = [learner.learn(0.01, *world.rows()) for _ in range(4000)]
        self.assertLess(Quarters.error(team), 0.05)
        self.assertLess(errors[-1], 0.2 * errors[0])
        for share in learner.shares:
            self.assertAlmostEqual(share, 0.25, delta=0.1)

    def test_one_candidate_answers_and_learns_alone(self) -> None:
        team, world = experts(3), Quarters()
        learner = SpecialisingExperts(team, candidates=1, most=0)
        before = first_weights(team)
        learner.learn(0.01, *world.rows(1))
        self.assertEqual(sorted(team.usage), [0, 0, 1])
        self.assertEqual([own == other for own, other in zip(first_weights(team), before)], [not used for used in team.usage])

    def test_missing_targets_teach_nothing(self) -> None:
        team = experts(2, optimizer="sgd")
        before = first_weights(team)
        error = SpecialisingExperts(team, most=0).learn(0.5, Quarters().rows(5)[0], [float("nan")] * 5)
        self.assertEqual(error, 0.0)
        self.assertEqual(first_weights(team), before)

    def test_shares_and_errors_are_averages_over_lessons(self) -> None:
        learner, world = SpecialisingExperts(experts(3), most=0), Quarters()
        for rows in (9, 31, 5):
            learner.learn(.01, *world.rows(rows))
            self.assertAlmostEqual(sum(learner.shares), 1., places=5)
            self.assertGreater(sum(learner.errors), 0.)
        learner.shares = [0.] * 3
        learner.learn(.01, *world.rows(8))
        self.assertAlmostEqual(sum(learner.shares), .25, places=5)
        with self.assertRaises(ValueError):
            learner.errors = [0.] * 2

    def test_a_refused_lesson_leaves_nothing_to_learn_from(self) -> None:
        learner = SpecialisingExperts(experts(3), candidates=2)
        with self.assertRaisesRegex(ValueError, "targets"):
            learner.learn(.01, [1., 2.], [])
        learner.learn(.01, *Quarters().rows(8))
        with self.assertRaisesRegex(RuntimeError, "answered"):
            learner.experts.backward()
        # As many experts as before answer a row.
        learner.experts.rows([1., 2.])
        self.assertEqual(len(learner.experts.chosen[0]), 1)

    def test_as_many_experts_stay_as_were_asked_for(self) -> None:
        for least, left in ((None, 1), (3, 3)):
            with self.subTest(least=least):
                team = experts(4)
                # Nobody wins every row, so all but those who have to stay are idle.
                learner = SpecialisingExperts(team, candidates=1, least=least, good=1e9, most=4, idle=1.0, settle=2)
                inputs, targets = Quarters().rows(16)
                for _ in range(400):
                    learner.learn(0.001, inputs, targets)
                self.assertEqual((len(team), len(team.rows(inputs))), (left, 16))

    def test_bad_arguments_are_refused(self) -> None:
        learner = SpecialisingExperts(experts(2))
        with self.assertRaisesRegex(ValueError, "targets"):
            learner.learn(0.1, [0.0] * 4, [0.0])
        with self.assertRaisesRegex(ValueError, "compete"):
            SpecialisingExperts(ExpertNetwork([experts(2)], network(2, 1)))
        for settings in ({"candidates": 0}, {"settle": 0}, {"least": 0}, {"good": float("nan")}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                SpecialisingExperts(experts(2), **settings)


class ChangingTests(unittest.TestCase):
    def test_layout_changes_preserve_pending_gradients_until_step(self) -> None:
        inputs, _ = Quarters().rows(8)
        for operation in ("split", "remove"):
            for mode in ("direct", "accumulated", "router"):
                with self.subTest(operation=operation, mode=mode):
                    team = experts(2)
                    team.rows(inputs, explore=True)
                    if mode == "router":
                        team.reward([1.] * 8)
                    else:
                        team.backward([1.] * 8)
                        if mode == "accumulated":
                            team.rows(inputs)
                    before = [network.state_dict() for network in networks(team)]
                    with self.assertRaisesRegex(RuntimeError, "step"):
                        getattr(team, operation)(0)
                    self.assertEqual([network.state_dict() for network in networks(team)], before)
                    team.step(.01)
                    if mode == "router":
                        self.assertEqual(team.router()._adam_steps, 1)
                    else:
                        self.assertTrue(any(team.network(place)._adam_steps for place in range(2)))
                    getattr(team, operation)(0)
                    self.assertEqual(len(team), 3 if operation == "split" else 1)

    def test_a_copy_answers_alike(self) -> None:
        team, (inputs, _) = experts(3), Quarters().rows(100)
        answers, chosen = list(team.rows(inputs)), team.chosen
        self.assertEqual(team.split(1, nudge=0.0), 3)
        self.assertEqual(list(team.rows(inputs)), answers)
        self.assertEqual([row if row != [3] else [1] for row in team.chosen], chosen)
        team.remove(1)
        self.assertEqual(list(team.rows(inputs)), answers)
        self.assertEqual(len(team.usage), 3)
        team.remove(0)
        team.remove(0)
        with self.assertRaisesRegex(ValueError, "left"):
            team.remove(0)

    def test_a_copy_differs_by_normal_draws_of_the_asked_size(self) -> None:
        team = ExpertNetwork([network(40, 50, 1, seed=1), network(40, 50, 1, seed=2)], network(40, 2, seed=3))
        for seed in (5, 5, 6):
            team.split(0, nudge=0.25, seed=seed)
        original, _, *copies = first_weights(team)
        first, same, other = ([a - b for a, b in zip(copy, original)] for copy in copies)
        self.assertEqual(first, same)
        size = 0.25 * (sum(weight * weight for weight in original) / 2000) ** 0.5
        for drawn in (first, other):
            shares = [value / size for value in drawn]
            for power, moment, slack in ((1, 0.0, 0.1), (2, 1.0, 0.15), (3, 0.0, 0.35), (4, 3.0, 0.9)):
                self.assertAlmostEqual(sum(share ** power for share in shares) / len(shares), moment, delta=slack)
        together = sum(a * b for a, b in zip(first, other)) / len(first) / size ** 2
        self.assertAlmostEqual(together, 0.0, delta=0.1)

    def test_costs_follow_the_experts(self) -> None:
        inputs, _ = Quarters().rows(8)
        team = experts(2, price=1.0, costs=[0.25, 0.5])
        for change, costs in ((lambda: None, (0.25, 0.5)), (lambda: team.split(0), (0.25, 0.5, 0.25)), (lambda: team.remove(1), (0.25, 0.25))):
            change()
            team.rows(inputs, explore=True)
            # Rewards of nought earn less by what the experts cost.
            self.assertAlmostEqual(team.reward([0.] * 8), -sum(costs[expert] for expert, in team.chosen) / 8, places=6)
            team.step(0.0)

    def test_experts_are_made_where_they_are_needed(self) -> None:
        for spread in (0.0, 1.0):
            team, world = experts(1), Quarters(spread=spread)
            lessons, learner = [world.rows() for _ in range(200)], SpecialisingExperts(team, good=0.001, settle=200)
            alone = Quarters.error(team)
            for step in range(4000):
                learner.learn(0.01, *lessons[step % 200])
            self.assertGreaterEqual(len(team), 3)
            self.assertLess(Quarters.error(team), 0.1 * alone)

    def test_one_expert_that_is_enough_stays_alone(self) -> None:
        def grown(spread: float, seed: int) -> int:
            generator, team = Random(3), experts(1)
            learner = SpecialisingExperts(team, good=0.001, seed=seed)
            for _ in range(2500):
                inputs = array("f", (generator.uniform(-1, 1) for _ in range(128)))
                learner.learn(0.01, inputs, array("f", (inputs[row] - inputs[row + 1] + generator.gauss(0, spread)
                                                        for row in range(0, 128, 2))))
            return len(team)

        self.assertEqual(grown(0.0, 1), 1)
        # A split that hits on the noise may last, so ask what most of them come to.
        self.assertLessEqual(median(grown(0.5, seed) for seed in range(0, 700, 100)), 2)


if __name__ == "__main__":
    unittest.main()
