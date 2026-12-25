"""Encoders that learn from what happens next and from what was done, and getting to goals with them."""

from __future__ import annotations

import pickle
from random import Random
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import MultilayerGLE, RowTrainer
from elisa_learn.models import GoalController, GoalPolicy, PredictiveEncoder
from elisa_learn.objectives import Decorrelation, Objectives, VarianceFloor, measure

if TYPE_CHECKING:

    from elisa_learn._types import Dynamics, Floats

INSTANT: Dynamics = {"dt": 0.1, "tau_m": 0.1, "tau_r": 0.1}
BATCH, PLACES = 16, 5


def network(*widths: int, batch: int = BATCH, seed: int = 0, **options: Any) -> MultilayerGLE:
    return MultilayerGLE.from_widths(batch, widths, seed=seed, **options)


def parameters(model: MultilayerGLE) -> list[Floats]:
    return [buffer for layer in model.layers for buffer in (layer.weights, layer.bias)]


class Line:
    """Places in a row with walls at both ends: 0 goes left, 1 stays, 2 goes right. Half of what is seen is noise."""

    def __init__(self, seed: int = 1) -> None:
        self.random = Random(seed)

    def look(self, place: int) -> list[float]:
        return [float(place == other) for other in range(PLACES)] + [self.random.gauss(0, 1) for _ in range(3)]

    def block(self, steps: int = 8) -> tuple[list[list[list[float]]], list[int], list[list[int]]]:
        places = [[self.random.randrange(PLACES) for _ in range(BATCH)]]
        actions = []
        for _ in range(steps):
            actions.extend(self.random.randrange(3) for _ in range(BATCH))
            places.append([min(max(place + action - 1, 0), PLACES - 1)
                           for place, action in zip(places[-1], actions[-BATCH:])])
        return [[self.look(place) for place in row] for row in places], actions, places


class GradientTests(unittest.TestCase):
    """The encoder's step against how the loss changes as its weights do."""

    def check(self, options: dict[str, Any], actions: list[float], *, heads: dict[str, tuple[int, int, int]]) -> None:
        generator = Random(3)
        observations = [[[generator.gauss(0, 1) for _ in range(3)] for _ in range(2)] for _ in range(4)]

        def learner() -> PredictiveEncoder:
            made: dict[str, Any] = {name: network(*widths, batch=2, seed=6) for name, widths in heads.items()}
            return PredictiveEncoder(network(3, 4, 2, batch=2, seed=5), **INSTANT, optimizer="sgd", **options, **made)

        stepped = learner()
        stepped.learn(observations, actions, eta=1e-3)
        fresh = parameters(learner().encoder.network)
        for which, (moved, start) in enumerate(zip(parameters(stepped.encoder.network), fresh)):
            for place in range(0, len(start), 2):
                losses = []
                for nudge in (1e-2, -1e-2):
                    nudged = learner()
                    parameters(nudged.encoder.network)[which][place] += nudge
                    if nudged.slow is not None:
                        # What the slow copy says is taken as given.
                        nudged.slow.network = learner().encoder.network
                    losses.append(sum(nudged.learn(observations, actions, eta=0.0).values()))
                self.assertAlmostEqual((moved[place] - start[place]) / 1e-3, -(losses[0] - losses[1]) / 2e-2,
                                       delta=2e-2)

    def test_choices(self) -> None:
        self.check(dict(actions=2), [0, 1, 1, 0, 1, 1], heads=dict(forward=(4, 5, 2), inverse=(4, 5, 2)))

    def test_vectors(self) -> None:
        self.check(dict(action_width=1, guesses=2), [0.3, -0.2, 0.7, 0.5, 0.1, -0.9],
                   heads=dict(forward=(3, 5, 2), inverse=(4, 5, 6)))

    def test_unknown_actions_teach_nothing(self) -> None:
        options: dict[str, Any]
        for options, unknown in ((dict(actions=2), [None, None]),
                                 (dict(action_width=1, guesses=1), [float("nan")] * 2)):
            heads = dict(actions=((4, 2), (4, 2)), action_width=((3, 2), (4, 3)))["actions" if "actions" in options
                                                                                  else "action_width"]
            learner = PredictiveEncoder(network(3, 2, batch=2), forward=network(*heads[0], batch=2),
                                        inverse=network(*heads[1], batch=2), **options, **INSTANT)
            before = [buffer[:] for buffer in parameters(learner.encoder.network)]
            learner.learn([[[1.0, 2.0, 3.0]] * 2] * 2, unknown, eta=0.1)
            self.assertEqual(parameters(learner.encoder.network), before)


class LessonTests(unittest.TestCase):
    """What a lesson does as a whole, and what it refuses."""

    SEEN = [[[1.0, 2.0, 3.0], [0.5, -1.0, 0.0]], [[0.0, 1.0, -1.0], [2.0, 0.0, 1.0]], [[1.0, 1.0, 0.0], [0.0, 0.5, 0.5]]]

    def made(self, objectives: Objectives | None = None, **options: Any) -> PredictiveEncoder:
        return PredictiveEncoder(network(3, 4, 2, batch=2), forward=network(4, 2, batch=2, seed=1), inverse=network(4, 2, batch=2, seed=2),
                                 actions=2, objectives=objectives, **INSTANT, **options)

    @staticmethod
    def values(encoder: PredictiveEncoder) -> list[list[float]]:
        assert encoder.forward is not None and encoder.inverse is not None and encoder.slow is not None
        return [list(buffer) for trainer in (encoder.encoder, encoder.forward, encoder.inverse, encoder.slow)
                for buffer in parameters(trainer.network)]

    def test_nothing_moves_where_an_objective_fails(self) -> None:
        class Failing(VarianceFloor):
            def _add(self, *arguments: Any) -> float:
                raise KeyError("not today")

        encoder = self.made(Objectives(failing=Failing(1.0)))
        before = self.values(encoder)
        with self.assertRaisesRegex(KeyError, "not today"):
            encoder.learn(self.SEEN, [0, 1, 1, 0], eta=0.1)
        self.assertEqual(self.values(encoder), before)

    def test_an_objective_may_not_teach_the_encoder_that_asks_it(self) -> None:
        class Eager(VarianceFloor):
            def _add(self, *arguments: Any) -> float:
                encoder.learn(LessonTests.SEEN, [0, 1, 1, 0], eta=0.1)
                return 0.0

        encoder = self.made(Objectives(eager=Eager(1.0)))
        with self.assertRaisesRegex(RuntimeError, "still running"):
            encoder.learn(self.SEEN, [0, 1, 1, 0], eta=0.1)

    def test_a_pickled_encoder_goes_on_as_it_would_have(self) -> None:
        encoder = self.made(Objectives(variance=VarianceFloor(1.0)), optimizer="adam")
        encoder.learn(self.SEEN, [0, 1, 1, 0], eta=0.1)
        other = pickle.loads(pickle.dumps(encoder))
        self.assertEqual(other.learn(self.SEEN, [1, 1, None, 0], eta=0.1), encoder.learn(self.SEEN, [1, 1, None, 0], eta=0.1))
        self.assertEqual(self.values(other), self.values(encoder))

    def test_settings_count_from_the_next_lesson_on(self) -> None:
        encoder, still = self.made(), self.made(slow_rate=0.0)
        assert encoder.slow is not None
        encoder.learn(self.SEEN, [0, 1, 1, 0], eta=0.1)
        encoder.slow.rate = 0.0
        slow = [list(buffer) for buffer in parameters(encoder.slow.network)]
        encoder.learn(self.SEEN, [0, 1, 1, 0], eta=0.1)
        self.assertEqual([list(buffer) for buffer in parameters(encoder.slow.network)], slow)
        with self.assertRaisesRegex(ValueError, "eta"):
            still.learn(self.SEEN, [0, 1, 1, 0], eta=float("nan"))

    def test_lessons_refuse_what_the_library_would_pass_over(self) -> None:
        encoder = self.made()
        for seen, done, wrong in ((self.SEEN[:1], [], "two observations"), (self.SEEN, [0, 1, 1], "each of 4 rows"),
                                  (self.SEEN, [0, 1, 2, 0], "outside")):
            with self.assertRaisesRegex(ValueError, wrong):
                encoder.learn(seen, done, eta=0.1)
        with self.assertRaisesRegex(ValueError, "traces"):
            self.made(credit="traces").learn(self.SEEN, [0, 1, 1, 0], eta=0.1)

        class Counting(RowTrainer):
            def step(self, eta: float) -> None:
                super().step(eta)

        encoder.forward = Counting(network(4, 2, batch=2, seed=1))
        with self.assertRaisesRegex(TypeError, "own step"):
            encoder.learn(self.SEEN, [0, 1, 1, 0], eta=0.1)


class HabitTests(unittest.TestCase):
    def test_an_unknown_vector_teaches_nothing(self) -> None:
        policy = GoalPolicy(network(2, 3, seed=3), 1, action_width=1, guesses=1)
        before = [list(buffer) for buffer in parameters(policy.network.network)]
        self.assertEqual(policy.practise([0.0, 1.0, 2.0], [None, float("nan")], eta=0.1), 0.0)
        self.assertEqual([list(buffer) for buffer in parameters(policy.network.network)], before)

    def test_what_a_habit_refuses(self) -> None:
        policy = GoalPolicy(network(4, 2, seed=3), 2, actions=2)
        for way, done, wrong in (([[0.0, 1.0]] * 2, [0, 1], "one code more"), ([[0.0, 1.0]], [], "one code more"),
                                 ([[0.0, 1.0]] * 2, [2], "outside")):
            with self.assertRaisesRegex(ValueError, wrong):
                policy.practise(way, done, eta=0.1)
        with self.assertRaisesRegex(ValueError, "as many rows"):
            policy.choose([0.0, 1.0], [0.0, 1.0, 2.0, 3.0])
        policy.horizon = 0
        with self.assertRaisesRegex(ValueError, "horizon"):
            policy.practise([[0.0, 1.0]] * 2, [1], eta=0.1)

    def test_choosing_leaves_the_network_without_moments(self) -> None:
        policy = GoalPolicy(network(4, 2, seed=3), 2, actions=2, optimizer="adam")
        self.assertIn(policy.choose([0.0, 1.0], [1.0, 0.0]), (0, 1))
        self.assertEqual(len(policy.network.network.layers[0].velocity), 0)


class LineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.line = Line()
        cls.encoder = PredictiveEncoder(
            network(PLACES + 3, 16, 4, output_activation="tanh"), forward=network(7, 32, 4, seed=1),
            inverse=network(8, 32, 3, seed=2), actions=3, optimizer="adam", **INSTANT,
            objectives=Objectives(variance=VarianceFloor(1.0, floor=0.5), decorrelation=Decorrelation(0.1)))
        for _ in range(500):
            observations, actions, _ = cls.line.block()
            cls.losses = cls.encoder.learn(observations, cls.encoder.actions.encode(actions), eta=0.005)

    def codes(self, places: list[int] | range) -> list[tuple[float, ...]]:
        padded = list(places) + [0] * (-len(places) % BATCH)
        rates = self.encoder.encode([[self.line.look(place) for place in padded]]).cast("B").cast("f")
        return [tuple(rates[4 * row:4 * row + 4]) for row in range(len(places))]

    def test_codes_do_not_collapse(self) -> None:
        self.encoder.encode([[self.line.look(place % PLACES) for place in range(BATCH)]])
        found = measure(self.encoder.encoder.rates())
        self.assertEqual(found.quiet_share, 0.0)
        self.assertGreater(found.dimensions, 2.0)

    def test_the_inverse_model_tells_what_was_done(self) -> None:
        for place in (1, 2, 3):
            own, *others = self.codes([place, place - 1, place, place + 1])
            for action, later in enumerate(others):
                chances = self.encoder.infer(own, later)[0]
                self.assertGreater(chances[action], 0.8)

    def test_where_two_actions_look_alike_both_are_right(self) -> None:
        """Against the wall, going left and staying do the same."""
        own, later = self.codes([0, 0])
        left, stay, right = self.encoder.infer(own, later)[0]
        self.assertGreater(min(left, stay), 0.25)
        self.assertLess(right, 0.1)

    def test_the_forward_model_tells_what_comes(self) -> None:
        codes = self.codes(range(PLACES))
        for place in (1, 2, 3):
            for action in range(3):
                guess = self.encoder.predict(codes[place], [action])
                nearest = min(range(PLACES), key=lambda other: sum((a - b) ** 2 for a, b in zip(guess, codes[other])))
                self.assertEqual(nearest, place + action - 1)

    def test_routes_lead_to_goals(self) -> None:
        controller = GoalController(self.encoder)
        arrived = 0
        for start in range(PLACES):
            for goal in range(PLACES):
                route = controller.route(*self.codes([start, goal]), steps=4, close=0.3)
                place = start
                for action in route.actions:
                    place = min(max(place + action - 1, 0), PLACES - 1)
                arrived += place == goal
        self.assertGreaterEqual(arrived, 22)

    def test_routes_are_refused_as_ever(self) -> None:
        start, goal = self.codes([0, 3])
        lost = [float("nan"), *start[1:]]
        settings: dict[str, Any]
        for settings, code, error in (({}, lost, RuntimeError), ({"proposals": 0}, start, RuntimeError),
                                      ({"width": 0}, start, RuntimeError), ({"width": -1}, start, OverflowError),
                                      ({"proposals": 1.5}, start, TypeError), ({}, start[1:], ValueError)):
            with self.subTest(settings=settings), self.assertRaises(error):
                GoalController(self.encoder, **settings).route(code, goal, steps=2)
        # Where there is nothing to look for, nothing is tried.
        for code, steps in ((start, 0), (start, 0.5), (goal, 3)):
            self.assertEqual(GoalController(self.encoder, proposals=0).route(code, goal, steps=steps).actions, [])

    def test_a_route_may_take_as_long_as_it_needs(self) -> None:
        start, goal = self.codes([0, PLACES - 1])
        controller = GoalController(self.encoder)
        self.assertEqual(controller.route(start, goal, steps=10**9, close=0.3), controller.route(start, goal, steps=20, close=0.3))

    def test_ways_that_worked_become_habits(self) -> None:
        policy = GoalPolicy(network(8, 32, 3, seed=7), 4, actions=3, optimizer="adam")
        generator = Random(9)
        for _ in range(300):
            place, places, actions = generator.randrange(PLACES), [], []
            direction = generator.choice((0, 2))
            places.append(place)
            while 0 <= place + direction - 1 < PLACES:
                place += direction - 1
                places.append(place)
                actions.append(direction)
            if actions:
                policy.practise(self.codes(places), actions, eta=0.01)
        right = sum(policy.choose(*self.codes([start, goal])) == (0 if goal < start else 2)
                    for start in range(PLACES) for goal in range(PLACES) if goal != start)
        self.assertGreaterEqual(right, 18)

    def test_it_learned_to_ignore_the_noise(self) -> None:
        first = self.codes([2] * 8)
        away = self.codes([3])[0]
        spread = max(sum((a - b) ** 2 for a, b in zip(code, first[0])) for code in first)
        self.assertLess(spread, sum((a - b) ** 2 for a, b in zip(away, first[0])))


class VectorTests(unittest.TestCase):
    def test_pushes_of_any_size(self) -> None:
        generator = Random(4)
        encoder = PredictiveEncoder(network(1, 16, 2), inverse=network(4, 32, 6, seed=1), action_width=1, guesses=2,
                                    forward=network(3, 32, 2, seed=2), optimizer="adam", **INSTANT,
                                    objectives=Objectives(variance=VarianceFloor(1.0)))
        for _ in range(500):
            places = [[generator.uniform(-1, 1) for _ in range(BATCH)]]
            pushes = []
            for _ in range(4):
                pushes.extend(generator.uniform(-0.5, 0.5) for _ in range(BATCH))
                places.append([place + push for place, push in zip(places[-1], pushes[-BATCH:])])
            encoder.learn([[[place] for place in row] for row in places], pushes, eta=0.005)
        rates = encoder.encode([[[0.1], [0.4], [-0.2]] + [[0.0]] * (BATCH - 3)]).cast("B").cast("f")
        own, later, back = (tuple(rates[2 * row:2 * row + 2]) for row in range(3))
        for goal, push in ((later, 0.3), (back, -0.3)):
            self.assertAlmostEqual(encoder.infer(own, goal)[0][0][1][0], push, delta=0.12)
            route = GoalController(encoder).route(own, goal)
            self.assertAlmostEqual(route.actions[0][0], push, delta=0.12)


class ShapeTests(unittest.TestCase):
    def test_what_does_not_fit_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "forward needs 6 inputs"):
            PredictiveEncoder(network(3, 4), forward=network(4, 4), actions=2, **INSTANT)
        with self.assertRaisesRegex(ValueError, "actions"):
            PredictiveEncoder(network(3, 4), **INSTANT)
        encoder = PredictiveEncoder(network(3, 4, batch=1), forward=network(6, 4, batch=1), actions=2, **INSTANT)
        with self.assertRaisesRegex(ValueError, "each of 1 rows"):
            encoder.learn([[[0.0] * 3]] * 2, [0, 1], eta=0.1)
        for action in (2, -1):
            with self.assertRaisesRegex(ValueError, "outside"):
                encoder.learn([[[0.0] * 3]] * 2, [action], eta=0.1)
        with self.assertRaisesRegex(ValueError, "forward and an inverse"):
            GoalController(encoder)


if __name__ == "__main__":
    unittest.main()
