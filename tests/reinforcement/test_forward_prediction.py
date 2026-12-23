"""Forward sensitivities retain delayed credit without a reverse tape."""

from __future__ import annotations

from array import array
from random import Random
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import SuccessorPredictor

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics

TIMING: Dynamics = {"dt": 0.125, "tau_m": 0.75, "tau_r": 0.375}


class ForwardPrediction(unittest.TestCase):
    def test_matches_reverse_with_masks_composition_and_continuation(self) -> None:
        generator = Random(108)
        frames = [[tuple(generator.uniform(-1, 1) for _ in range(2)) for _ in range(3)] for _ in range(29)]
        actions = [tuple(generator.choice((None, 0, 1, 2)) for _ in range(3)) if step % 4 == 2 else (None,) * 3
                   for step in range(29)]
        targets = [[tuple(generator.uniform(-1, 1) for _ in range(2)) for _ in range(3)] for _ in range(29)]
        for catalog in (None, ((-0.75, 1.0), (0.0, 0.0), (0.5, -1.5))):
            for optimizer in ("sgd", "adam"):
                with self.subTest(catalog=catalog, optimizer=optimizer):
                    reverse = SuccessorPredictor(3, 2, (5,), 3, 2, seed=87, action_descriptors=catalog, **TIMING)
                    forward = reverse.with_batch(3)
                    for run in range(3):
                        settings: dict[str, Any] = dict(block=13, eta=0.03, optimizer=optimizer, start=run == 0)
                        goal = reverse.train_blocks(frames, iter(actions), targets, **settings)
                        actual = forward.train_blocks(frames, iter(actions), targets, temporal_credit="forward", **settings)
                        self.assertAlmostEqual(actual, goal, places=6)
                        reference, recorded = reverse.network.state_dict(), forward.network.state_dict()
                        self.assertEqual(recorded["steps"], reference["steps"])
                        self.assertEqual(recorded.get("adam_steps"), reference.get("adam_steps"))
                        for left, right in zip(reference["layers"], recorded["layers"]):
                            for field in ("weights", "bias", "soma", "rates", "error_state", "errors",
                                          "velocity", "second_moment"):
                                for value, expected in zip(right.get(field, ()), left.get(field, ())):
                                    self.assertAlmostEqual(value, expected, places=6, msg=field)

    def test_late_label_matches_finite_difference_for_weight_used_only_at_start(self) -> None:
        frames = [(1.0,)] + [(0.0,)] * 23
        actions = [(None,)] * 23 + [(1,)]
        targets = [(float("nan"),)] * 23 + [(1.0,)]

        def trial(change: float) -> SuccessorPredictor:
            candidate = SuccessorPredictor(1, 1, (1,), 2, 1, dt=0.125, tau_m=2.0, tau_r=0.5)
            hidden, output = candidate.network.layers
            hidden.weights[0], hidden.bias[0] = 0.4 + change, 0.0
            output.weights[1], output.bias[1] = 1.0, 0.0
            return candidate

        def loss(change: float) -> float:
            return trial(change).train_blocks(frames, actions, targets, block=24, eta=0.0, optimizer="sgd")

        epsilon, rate = 0.005, 0.2
        expected = -0.5 * (loss(epsilon) - loss(-epsilon)) / (2 * epsilon)
        candidate = trial(0.0)
        hidden, head = candidate.network.layers
        before = hidden.weights[0]
        unused = (head.weights[0], head.bias[0])
        candidate.train_blocks(frames, actions, targets, block=24, eta=rate, optimizer="sgd", temporal_credit="forward")
        actual = (hidden.weights[0] - before) / rate
        self.assertEqual((head.weights[0], head.bias[0]), unused)
        self.assertGreater(actual, 0.01)
        self.assertAlmostEqual(actual, expected, places=5)

    def test_invalid_timing_fails_before_mutating_live_state(self) -> None:
        model = SuccessorPredictor(1, 1, (2,), 2, 1, **TIMING)
        model.observe([(0.7,)])
        model.network.layers[0].tau_m = array("f", (1.0, 2.0))
        before = model.network.state_dict()
        with self.assertRaisesRegex(ValueError, "shared hidden timing"):
            model.train_blocks([(0.0,)], [(1,)], [(0.0,)], block=1, eta=0.1, start=True,
                               temporal_credit="forward")
        self.assertEqual(model.network.state_dict(), before)


if __name__ == "__main__":
    unittest.main()
