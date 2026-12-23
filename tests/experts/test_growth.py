"""Experts that compete, specialise and multiply."""

from __future__ import annotations

from array import array
from random import Random
from typing import Any
import unittest

from elisa_learn import MultilayerGLE
from elisa_learn.experts import ExpertNetwork, SpecialisingExperts


def network(*widths: int, batch: int = 64, seed: int = 0) -> MultilayerGLE:
    return MultilayerGLE.from_widths(batch, widths, seed=seed)


def experts(count: int, seed: int = 1, **options: Any) -> ExpertNetwork:
    settings: dict[str, Any] = {"optimizer": "adam", **options}
    return ExpertNetwork([network(2, 1, seed=seed + place) for place in range(count)],
                         network(2, 16, count, seed=seed), **settings)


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
        before = [list(expert.network.layers[0].weights) for expert in team.experts]
        learner.learn(0.01, *world.rows(1))
        (chosen,), = team.chosen
        for place, expert in enumerate(team.experts):
            self.assertEqual(list(expert.network.layers[0].weights) == before[place], place != chosen)

    def test_missing_targets_teach_nothing(self) -> None:
        team = experts(2, optimizer="sgd")
        before = [list(expert.network.layers[0].weights) for expert in team.experts]
        error = SpecialisingExperts(team, most=0).learn(0.5, Quarters().rows(5)[0], [float("nan")] * 5)
        self.assertEqual(error, 0.0)
        self.assertEqual([list(expert.network.layers[0].weights) for expert in team.experts], before)

    def test_competition_reuses_scratch_and_keeps_exposed_statistics_live(self) -> None:
        learner = SpecialisingExperts(experts(3), most=0)
        shares, errors = learner.shares, learner.errors
        first = learner._takings["rows"]
        second = learner._takings["misses"]
        world = Quarters()
        for rows in (9, 31, 5):
            learner.learn(.01, *world.rows(rows))
            self.assertIs(learner._takings["rows"], first)
            self.assertIs(learner._takings["misses"], second)
            self.assertIs(learner.shares, shares)
            self.assertIs(learner.errors, errors)
            self.assertAlmostEqual(sum(first), rows, places=4)
            self.assertAlmostEqual(sum(shares), 1., places=5)
            self.assertGreater(sum(errors), 0.)
        learner.shares = [0.] * 3
        learner.learn(.01, *world.rows(8))
        self.assertAlmostEqual(sum(learner.shares), .25, places=5)

    def test_failed_competition_cannot_leave_a_tape_for_another_route(self) -> None:
        learner = SpecialisingExperts(experts(3), candidates=2)
        with self.assertRaisesRegex(ValueError, "targets"):
            learner.learn(.01, [1., 2.], [])
        self.assertEqual(learner.experts._choice["kept"], 1)
        with self.assertRaisesRegex(RuntimeError, "forward"):
            learner.experts.backward()
        learner.learn(.01, *Quarters().rows(8))

    def test_bad_arguments_are_refused(self) -> None:
        learner = SpecialisingExperts(experts(2))
        with self.assertRaisesRegex(ValueError, "targets"):
            learner.learn(0.1, [0.0] * 4, [0.0])
        with self.assertRaisesRegex(ValueError, "compete"):
            SpecialisingExperts(ExpertNetwork([experts(2)], network(2, 1)))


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
                    before = team.router, tuple(team.experts), team._gradients[:]
                    with self.assertRaisesRegex(RuntimeError, "step"):
                        getattr(team, operation)(0)
                    self.assertEqual((team.router, tuple(team.experts), team._gradients), before)
                    team.step(.01)
                    if mode == "router":
                        self.assertEqual(team.router.network._adam_steps, 1)
                    else:
                        self.assertTrue(any(member.network._adam_steps for member in team.experts))
                    getattr(team, operation)(0)
                    self.assertEqual(len(team.experts), 3 if operation == "split" else 1)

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

    def test_costs_follow_the_experts(self) -> None:
        team = experts(2, price=1.0, costs=[0.25, 0.5])
        team.split(0)
        self.assertEqual(list(team._costs), [0.25, 0.5, 0.25])
        team.remove(1)
        self.assertEqual(list(team._costs), [0.25, 0.25])

    def test_experts_are_made_where_they_are_needed(self) -> None:
        for spread in (0.0, 1.0):
            team, world = experts(1), Quarters(spread=spread)
            lessons, learner = [world.rows() for _ in range(200)], SpecialisingExperts(team, good=0.001, settle=200)
            alone = Quarters.error(team)
            for step in range(4000):
                learner.learn(0.01, *lessons[step % 200])
            self.assertGreaterEqual(len(team.experts), 3)
            self.assertLess(Quarters.error(team), 0.1 * alone)

    def test_one_expert_that_is_enough_stays_alone(self) -> None:
        generator = Random(3)
        for spread in (0.0, 0.5):
            team = experts(1)
            learner = SpecialisingExperts(team, good=0.001)
            for _ in range(2500):
                inputs = array("f", (generator.uniform(-1, 1) for _ in range(128)))
                learner.learn(0.01, inputs, array("f", (inputs[row] - inputs[row + 1] + generator.gauss(0, spread)
                                                        for row in range(0, 128, 2))))
            self.assertLessEqual(len(team.experts), 2)


if __name__ == "__main__":
    unittest.main()
