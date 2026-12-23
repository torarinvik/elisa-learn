"""World models that go on from what they last saw, and planning with them."""

from __future__ import annotations

from array import array
from functools import partial
from math import sin
from random import Random
from typing import TYPE_CHECKING, Any
import signal
import time
import unittest

from elisa_learn import _cpu
from elisa_learn.estimation import KalmanFilter
from elisa_learn.models import BeliefPlanner, WorldModel

if TYPE_CHECKING:
    from types import FrameType

BATCH = 16


class ForecastTests(unittest.TestCase):
    def test_another_plan_keeps_previous_forecast_and_belief(self) -> None:
        for futures in (1, 3):
            model = WorldModel(2, actions=2, futures=futures, seed=5)
            model.predict(0)
            before = model.belief()
            first = model.imagine([[0, 1], [1, 0]])
            expected = [values.tolist() for values in first]
            second = model.imagine([[1, 1], [0, 0]])
            self.assertNotEqual(second.observations.tolist(), expected[0])
            self.assertEqual([values.tolist() for values in first], expected)
            self.assertEqual(model.belief(), before)

    def test_opposing_forecasts_preserve_small_component(self) -> None:
        model = WorldModel(1, actions=1, futures=3)
        for guesses in ([1e16, 1, -1e16], [1, 1e16, -1e16], [-1e16, 1e16, 1]):
            rates = array("f", [0] * model._spread_at + [0] * 3 + guesses + [0] * 5)
            outputs = [array("f", [0]) for _ in range(4)]
            self.assertTrue(_cpu.forecast(rates, model._spread_at, model.floor, model._shares, *outputs))
            self.assertEqual(outputs[0], array("f", [1 / 3]))
            self.assertEqual(outputs[1], array("f", model._expected(rates)[1]))

    def test_batched_moments_match_individual_outcomes(self) -> None:
        random = Random(11)
        for futures in (1, 2, 4, 9):
            model = WorldModel(3, actions=2, futures=futures, floor=0.02)
            rates, expected, variance = array("f"), array("f"), array("f")
            rewards, logits = array("f"), array("f")
            for step in range(32):
                row = array("f", (random.uniform(-10, 10) for _ in range(model._outputs)))
                if futures > 1 and step < 2:
                    start = model._spread_at
                    row[start:start + futures] = array("f", [1000] * futures)
                    row[start] = -1000 if step else 1000
                mean, spread = model._expected(row)
                expected.extend(mean)
                variance.extend(spread)
                rewards.append(row[-2])
                logits.append(row[-1])
                rates.extend(row)
            ends = array("f", [0]) * len(logits)
            self.assertTrue(_cpu.yes_chances(logits, ends))
            outputs = [array("f", [0]) * len(values) for values in (expected, variance, rewards, ends)]
            self.assertTrue(_cpu.forecast(rates, model._spread_at, model.floor, model._shares, *outputs))
            self.assertEqual(outputs, [expected, variance, rewards, ends])
            before = [values[:] for values in outputs]
            self.assertFalse(_cpu.forecast(rates, model._spread_at + 1, model.floor, model._shares, *outputs))
            self.assertEqual(outputs, before)


class VanishingTests(unittest.TestCase):
    """Something swings from side to side and is sometimes out of sight."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.random = Random(2)
        cls.model = WorldModel(1, actions=1, state=12, hidden=(48,), batch=BATCH, withhold=0.4, seed=3)
        for _ in range(700):
            paths = [cls.path(16) for _ in range(BATCH)]
            cls.model.learn([[[path[step]] for path in paths] for step in range(16)], [0] * (15 * BATCH), eta=0.004)

    @classmethod
    def path(cls, steps: int) -> list[float]:
        start = cls.random.uniform(0, 6.3)
        return [sin(start + 0.5 * step) + cls.random.gauss(0, 0.02) for step in range(steps)]

    def follow(self, path: list[float], shown: int) -> tuple[list[float], list[float]]:
        self.model.reset()
        misses, unsure = [], []
        for step, place in enumerate(path):
            if step:
                self.model.predict(0)
                belief = self.model.belief()
                misses.append(abs(belief.mean[0] - place))
                unsure.append(belief.variance[0])
            self.model.correct([place] if step < shown else None)
        return misses[shown - 1:], unsure[shown - 1:]

    def test_it_follows_what_it_cannot_see(self) -> None:
        gone, still, unsure = [0.0] * 5, 0.0, [0.0] * 5
        for _ in range(30):
            path = self.path(13)
            misses, spreads = self.follow(path, 8)
            for step in range(5):
                gone[step] += misses[step] / 30
                unsure[step] += spreads[step] / 30
                still += abs(path[8 + step] - path[7]) / 150
        self.assertLess(sum(gone) / 5, 0.4 * still)
        self.assertGreater(unsure[4], unsure[0])

    def test_likelihoods_tell_what_fits(self) -> None:
        path = self.path(6)
        self.model.reset()
        self.assertEqual(self.model.correct([path[0]]), 0.0)
        for place in path[1:5]:
            self.model.predict(0)
            self.model.correct([place])
        self.model.predict(0)
        self.assertGreater(self.model.correct([path[5]]), self.model.correct([path[5] + 1.0]))
        self.assertEqual(self.model.correct(None), 0.0)
        self.assertAlmostEqual(self.model.belief().mean[0], path[5] + 1.0, places=5)

    def test_imagining_moves_nothing(self) -> None:
        path = self.path(10)
        self.model.reset()
        for step in range(6):
            if step:
                self.model.predict(0)
            self.model.correct([path[step]])
        imagined = self.model.imagine([[0, 0, 0]] * 2)
        self.assertEqual(imagined.observations.shape, (3, 2, 1))
        self.assertEqual(imagined.observations.tolist()[0][0], imagined.observations.tolist()[0][1])
        self.model.predict(0)
        self.assertAlmostEqual(self.model.belief().mean[0], imagined.observations.tolist()[0][0][0], places=5)
        self.model.predict(0)
        self.assertAlmostEqual(self.model.belief().mean[0], imagined.observations.tolist()[1][0][0], places=5)

    def test_it_comes_near_the_filter_that_knows_the_rule(self) -> None:
        """A Kalman filter that was told how the thing swings is the best there can be."""
        turn = 2 - 0.25
        own = best = 0.0
        for _ in range(20):
            path = self.path(13)
            exact = KalmanFilter([[turn, -1.0], [1.0, 0.0]], [[1.0, 0.0]], mean=[0.0, 0.0], covariance=[1.0, 1.0],
                                 noise=[1e-6, 1e-6], observation_noise=[4e-4])
            for step, place in enumerate(path):
                if step:
                    exact.predict()
                if step >= 8:
                    best += abs(exact.belief().mean[0] - place) / 100
                elif step:
                    exact.correct([place])
            own += sum(self.follow(path, 8)[0]) / 100
        self.assertLess(best, own)
        self.assertLess(own, 0.25)


class ChoosingTests(unittest.TestCase):
    """Two buttons: the first moves a light, the second pays if the light is on."""

    @staticmethod
    def play(lit: bool, action: int) -> tuple[bool, float]:
        return (not lit, 0.0) if action == 0 else (lit, float(lit))

    @classmethod
    def experience(cls, generator: Random, steps: int = 6) -> tuple[list[list[list[float]]], list[int], list[float]]:
        lit = [generator.random() < 0.5 for _ in range(BATCH)]
        observations, actions, rewards = [[[float(light)] for light in lit]], [], []
        for _ in range(steps):
            taken = [generator.randrange(2) for _ in lit]
            results = [cls.play(light, action) for light, action in zip(lit, taken)]
            lit = [light for light, _ in results]
            observations.append([[float(light)] for light in lit])
            actions.extend(taken)
            rewards.extend(reward for _, reward in results)
        return observations, actions, rewards

    @classmethod
    def setUpClass(cls) -> None:
        generator = Random(1)
        cls.models = [WorldModel(1, actions=2, state=4, hidden=(24,), batch=BATCH, seed=seed) for seed in (1, 2)]
        for _ in range(250):
            observations, actions, rewards = cls.experience(generator)
            for model in cls.models:
                losses = model.learn(observations, actions, rewards=rewards, ended=[0.0] * len(actions), eta=0.01)
        cls.losses = losses

    def test_it_learned_the_rules(self) -> None:
        self.assertLess(self.losses["reward"], 0.02)
        self.assertLess(self.losses["ended"], 0.1)

    def test_plans_that_pay_are_found(self) -> None:
        for start, wanted in ((1.0, [1, 1, 1]), (0.0, [0, 1, 1])):
            planner = BeliefPlanner(self.models, seed=2)
            for model in self.models:
                model.reset()
            planner.correct([start])
            plan = planner.plan(3)
            self.assertEqual(plan.actions, wanted)
            self.assertEqual(len(plan.expected), 2)
            planner.predict(plan.actions[0])
            planner.correct([1.0])
            self.assertAlmostEqual(sum(planner.belief.trust), 1.0)

    def test_a_search_in_one_call_finds_what_calls_for_every_round_do(self) -> None:
        settings: dict[str, Any]
        for settings in ({"actions": 3}, {"action_width": 2}, {"actions": 2, "futures": 2, "timed": True}):
            models = [WorldModel(2, state=3, hidden=hidden, batch=2, seed=3, dt=0.5, **settings) for hidden in ((5,), ())]
            action = 1 if "actions" in settings else [0.5, -1.0]
            found = []
            for called in (False, True):
                planner = BeliefPlanner(models, caution=0.2, curiosity=0.5, seed=6)
                for model in models:
                    model.reset()
                    # A model with an imagine() of its own is asked in every round.
                    if called:
                        model.imagine = partial(WorldModel.imagine, model)
                planner.predict(action)
                for seen in ([0.5, None], None):
                    planner.correct(seen)
                    found.append(planner.plan(4, candidates=9, rounds=3))
                    planner.predict(action)
            self.assertEqual(found[:2], found[2:])
        with self.assertRaises(ValueError):
            BeliefPlanner([WorldModel(1, actions=2), WorldModel(2, actions=2)]).plan(2)

    @unittest.skipUnless(hasattr(signal, "setitimer"), "needs a timer that sends signals")
    def test_a_signal_ends_a_search_between_its_rounds(self) -> None:
        def stop(number: int, frame: FrameType) -> None:
            raise KeyboardInterrupt

        # The call keeps the interpreter to itself, so the system sends the signal rather than a thread.
        planner, before = BeliefPlanner(self.models, seed=2), signal.signal(signal.SIGALRM, stop)
        self.addCleanup(signal.signal, signal.SIGALRM, before)
        began = time.process_time()
        signal.setitimer(signal.ITIMER_REAL, 0.1)
        with self.assertRaises(KeyboardInterrupt):
            planner.plan(3, rounds=10**6)
        self.assertLess(time.process_time() - began, 5)
        self.assertEqual(len(planner.plan(3).actions), 3)

    def test_a_model_may_know_more_choices_than_the_first(self) -> None:
        first, wider = (WorldModel(2, actions=actions, state=3, hidden=(4,), batch=2, seed=1) for actions in (2, 5))
        calls = BeliefPlanner([first, wider], seed=4, score=lambda seen: [-abs(value) for value in seen.rewards.tolist()[0]])
        self.assertEqual(len(calls.plan(2).actions), 2)
        plan = BeliefPlanner([first, wider], seed=4).plan(2)
        self.assertTrue(set(plan.actions) <= {0, 1})
        with self.assertRaises(ValueError):
            BeliefPlanner([wider, first], seed=4).plan(2)

    def test_curiosity_prefers_what_the_models_disagree_on(self) -> None:
        stranger = WorldModel(1, actions=2, state=4, hidden=(24,), batch=BATCH, seed=9)
        generator = Random(5)
        for _ in range(250):
            observations, actions, rewards = self.experience(generator)
            # This one never saw what the second button does.
            hidden = [None if action == 1 else action for action in actions]
            for step in range(len(actions) // BATCH):
                for row in range(BATCH):
                    if hidden[step * BATCH + row] is None:
                        observations[step + 1][row] = [None]
            stranger.learn(observations, hidden, eta=0.01)
        planner = BeliefPlanner([self.models[0], stranger], curiosity=1.0, score=lambda seen: [0.0] * 2)
        for model in planner.models:
            model.reset()
        planner.correct([1.0])
        known, unknown = planner.scores([[0], [1]])
        self.assertGreater(unknown, known)


class VariantTests(unittest.TestCase):
    def test_several_futures(self) -> None:
        """A coin lands on either side: one guess in the middle would never come true."""
        generator, scores = Random(3), []
        for futures in (1, 2):
            model = WorldModel(1, action_width=1, state=2, hidden=(16,), batch=BATCH, futures=futures, seed=2)
            for _ in range(300):
                coins = [[[generator.choice((-1.0, 1.0)) + generator.gauss(0, 0.05)] for _ in range(BATCH)]
                         for _ in range(4)]
                model.learn(coins, [0.0] * (3 * BATCH), eta=0.01)
            model.predict([0.0])
            scores.append(model.correct([1.0]))
            self.assertAlmostEqual(model._expected(model._latest)[0][0], 0.0, delta=0.3)
            self.assertEqual(model.imagine([[[0.0]] * 2]).observations.shape, (2, 1, 1))
        self.assertGreater(scores[1], scores[0] + 1.0)

    def test_time_between_looks(self) -> None:
        """Something moves steadily; only the time that passed says how far."""
        generator = Random(4)
        model = WorldModel(1, actions=1, state=4, hidden=(24,), batch=BATCH, timed=True, seed=1)
        for _ in range(400):
            lengths = [generator.choice((0.5, 1.0, 2.0)) for _ in range(5)]
            rows = [[generator.uniform(-1, 1)] for _ in range(BATCH)]
            observations = [[list(row) for row in rows]]
            for length in lengths:
                rows = [[place + 0.2 * length] for place, in rows]
                observations.append(rows)
            model.learn(observations, [0] * (5 * BATCH), eta=0.005, elapsed=lengths)
        for length in (0.5, 2.0):
            model.reset()
            model.correct([0.1])
            model.predict(0, dt=length)
            self.assertAlmostEqual(model.belief().mean[0], 0.1 + 0.2 * length, delta=0.08)

    def test_bad_arguments_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "withhold"):
            WorldModel(1, actions=1, withhold=1.0)
        model = WorldModel(2, actions=1, batch=1, hidden=(4,))
        with self.assertRaisesRegex(ValueError, "every environment"):
            model.learn([[[0.0, 0.0]]], [], eta=0.1)
        with self.assertRaisesRegex(ValueError, "equally long"):
            model.imagine([[0], [0, 0]])
        self.assertEqual(model.belief().variance, (float("inf"),) * 2)


if __name__ == "__main__":
    unittest.main()
