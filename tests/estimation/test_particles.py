"""Beliefs held as weighted guesses, against exact ones and Python's own random numbers."""

from __future__ import annotations

from array import array
from math import log, pi, sqrt
from random import Random
from typing import Any
import unittest

from elisa_learn.estimation import KalmanFilter, ParticleFilter, ParticleWalk


class ParticleTests(unittest.TestCase):
    def test_native_walk_matches_callbacks_across_batches(self) -> None:
        guesses = [-3.0, 0.0, 1.0, 8.0]
        walk = ParticleWalk(guesses, variance=0.5, renew=0.8)
        reference = ParticleFilter([(x,) for x in guesses],
                                   lambda guess, action, *_: (guess[0] + next(action),),
                                   lambda y, x: -0.5 * (log(pi) + (y - x[0]) ** 2 / 0.5),
                                   renew=0.8, seed=7)
        random = Random(7)
        for reading in (1.0, None, 0.25, -0.5):
            increments = array("d", [0.1, -0.2, 0.3, -0.4])
            reference.predict(iter(increments))
            expected = reference.correct(reading)
            scores = array("d", [-1.0])
            walk.filter_into(increments, array("d", [float("nan") if reading is None else reading]),
                             array("d", [1.0 if reading is None else random.random()]), scores)
            self.assertAlmostEqual(scores[0], expected)
            for (x, weight), (guess, prior) in zip(walk.guesses, reference.guesses, strict=True):
                self.assertEqual(x, guess[0])
                self.assertAlmostEqual(weight, prior)

    def test_invalid_walk_buffers_do_not_move_particles(self) -> None:
        walk = ParticleWalk([1, 2], variance=1.0)
        values = array("d", [0.5])
        before = walk.guesses
        with self.assertRaises(ValueError):
            walk.filter_into(values, values, values, values[:])
        with self.assertRaises(ValueError):
            walk.filter_into(values * 2, values, values, values)
        self.assertEqual(walk.guesses, before)

    def test_zero_weight_skips_likelihood_and_failed_update_preserves_weights(self) -> None:
        seen = []

        def likelihood(observation: int, guess: tuple[float, ...]) -> float:
            seen.append(guess)
            return 0.0 if observation == guess[0] else float("-inf")

        particles = ParticleFilter([(1,), (2,)], lambda guess, *_: guess, likelihood, renew=0.0)
        particles.correct(1)
        before = particles.guesses
        seen.clear()
        with self.assertRaisesRegex(ValueError, "no guess"):
            particles.correct(2)
        self.assertEqual(seen, [(1.0,)])
        self.assertEqual(particles.guesses, before)
        self.assertEqual(particles.correct(1), 0.0)

    def test_a_move_draws_what_pythons_generator_would(self) -> None:
        def drawn(random: Random) -> tuple[float, ...]:
            return (random.random(), random.gauss(1, 2), random.randrange(1000), random.getrandbits(77) % 1024, random.uniform(-1, 1),
                    random.choice((3, 4, 5)), random.normalvariate(0, 1), random.expovariate(2.0), random.getrandbits(0))

        for seed in (0, 7, -7, 2**63 + 5):
            particles, own = ParticleFilter([[0.0] * 9] * 3, lambda guess, action, dt, random: drawn(random), lambda *_: 0.0, seed=seed), Random(seed)
            for _ in range(2):
                particles.predict()
                self.assertEqual([guess for guess, _ in particles.guesses], [drawn(own) for _ in range(3)])
        with self.assertRaisesRegex(ValueError, "64 bits"):
            ParticleFilter([[0.0]], drawn, drawn, seed=2**64)

    def test_the_random_numbers_are_the_filters(self) -> None:
        taken: list[Random] = []

        def move(guess: tuple[float, ...], action: object, dt: float, random: Random) -> tuple[float, ...]:
            taken.append(random)
            for refused in (random.getstate, random.seed, lambda: random.setstate(())):
                with self.assertRaisesRegex(TypeError, "seed when you make it"):
                    refused()
            return guess

        ParticleFilter([[1.0]], move, lambda *_: 0.0).predict()
        with self.assertRaisesRegex(RuntimeError, r"only move\(\)"):
            taken[0].random()

    def test_what_a_function_raises_leaves_the_guesses(self) -> None:
        asked = []

        def fails(*values: object) -> Any:  # noqa: ANN401 - a guess or a number
            asked.append(values)
            if len(asked) == 2:
                raise KeyError("enough")
            return (9.0,) if len(values) == 4 else -1.0

        particles = ParticleFilter([[1.0], [2.0], [3.0]], fails, fails)
        before = particles.guesses
        for call in (particles.predict, lambda: particles.correct(0)):
            asked.clear()
            with self.assertRaisesRegex(KeyError, "enough"):
                call()
            self.assertEqual((len(asked), particles.guesses), (2, before))

    def test_a_move_keeps_to_numbers_as_many_as_a_guess_has(self) -> None:
        for after, reason in (((1.0,), "2 numbers of a guess, not 1"), ((1.0, float("inf")), "finite")):
            particles = ParticleFilter([[1.0, 2.0]], lambda *_, after=after: after, lambda *_: 0.0)
            with self.assertRaisesRegex(ValueError, reason):
                particles.predict()
            self.assertEqual(particles.guesses, (((1.0, 2.0), 1.0),))
        with self.assertRaisesRegex(ValueError, "as many numbers"):
            ParticleFilter([[1.0], [1.0, 2.0]], lambda guess, *_: guess, lambda *_: 0.0)

    def test_a_filter_at_work_can_be_read_but_not_changed(self) -> None:
        def move(guess: tuple[float, ...], *_: object) -> tuple[float, ...]:
            self.assertEqual(particles.belief().mean, (1.5,))
            particles.predict()
            return guess

        particles = ParticleFilter([[1.0], [2.0]], move, lambda *_: 0.0)
        with self.assertRaisesRegex(RuntimeError, "still running"):
            particles.predict()

    def test_guesses_agree_with_the_exact_filter(self) -> None:
        generator = Random(4)
        exact = KalmanFilter([[1.0]], [[1.0]], mean=[0.0], covariance=[1.0], noise=[0.1], observation_noise=[0.5])
        guesses = ParticleFilter([(generator.gauss(0, 1),) for _ in range(4000)],
                                 lambda guess, action, dt, random: (guess[0] + random.gauss(0, sqrt(0.1 * dt)),),
                                 lambda seen, guess: -0.5 * ((seen - guess[0]) ** 2 / 0.5 + log(2 * pi * 0.5)), seed=2)
        for seen in (0.4, None, 1.2, 0.9):
            exact.predict()
            guesses.predict()
            own = exact.correct(None if seen is None else [seen])
            self.assertAlmostEqual(guesses.correct(seen), own, delta=0.1)
        self.assertAlmostEqual(guesses.belief().mean[0], exact.belief().mean[0], delta=0.06)
        self.assertAlmostEqual(guesses.belief().variance[0], exact.belief().variance[0], delta=0.04)

    def test_it_keeps_two_possibilities_apart(self) -> None:
        """Seeing only the square of a place leaves its sign open."""
        spread = ParticleFilter([(value / 50.0,) for value in range(-100, 101)], lambda guess, *_: guess,
                                lambda seen, guess: -0.5 * (seen - guess[0] ** 2) ** 2 / 0.01, seed=1)
        spread.correct(1.0)
        signs = {guess[0] > 0 for guess, weight in spread.guesses if weight > 1e-6}
        self.assertEqual(signs, {True, False})


if __name__ == "__main__":
    unittest.main()
