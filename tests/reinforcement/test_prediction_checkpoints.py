"""Checkpointing changes the tape size while preserving temporal gradients and state."""

from __future__ import annotations

from array import array
from random import Random
from typing import TYPE_CHECKING, Any
import unittest
from unittest.mock import patch

from elisa_learn import SuccessorPredictor, _cpu

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics

TIMING: Dynamics = {"dt": 0.125, "tau_m": 0.625, "tau_r": 0.375}


class PredictionCheckpoints(unittest.TestCase):
    def test_encoded_actions_match_lists_and_reject_invalid_codes_before_updates(self) -> None:
        observations = [[(0.1,), (0.2,)]] * 3
        targets = [[(0.7,), (0.3,)]] * 3
        actions = [(None, 1), (0, None), (1, 0)]
        codes = memoryview(array("I", [0, 2, 1, 0, 2, 1])).cast("B").cast("I", (3, 2))
        for descriptors in (None, ((0.0,), (1.0,))):
            plain = SuccessorPredictor(2, 1, (3,), 2, 1, action_descriptors=descriptors, **TIMING)
            encoded = plain.with_batch(2)
            options: dict[str, Any] = dict(block=2, eta=0.01, checkpoint_steps=1, passes=2, start=True)
            expected = plain.train_blocks(observations, actions, targets, **options)
            actual = encoded.train_blocks(observations, codes, targets, encoded_actions=True, **options)
            self.assertEqual(expected, actual)
            self.assertEqual(plain.network.state_dict(), encoded.network.state_dict())
            codes[2, 1] = 3
            with self.assertRaisesRegex(ValueError, "outside the predictor"):
                encoded.train_blocks(observations, codes, targets, encoded_actions=True, **options)
            self.assertEqual(plain.network.state_dict(), encoded.network.state_dict())
            codes[2, 1] = 1

    def test_native_plan_rejects_inconsistent_dimensions_before_reset(self) -> None:
        predictor = SuccessorPredictor(2, 1, (3,), 2, 1, **TIMING)
        frames = [[(0.1,), (0.2,)]] * 3
        actions = [(0, 1)] * 3
        options: dict[str, Any] = dict(block=2, eta=0.01, checkpoint_steps=1, start=True)
        predictor.train_blocks(frames, actions, frames, **options)
        before = predictor.network.state_dict()
        train = _cpu.train_indexed_prediction

        # Change only the native plan, after the public API has validated the inputs.
        for field, value in (("batch", 0), ("block", 0), ("features", 0), ("actions", 0),
                             ("features", 3), ("actions", 3), ("passes", 0)):
            def invalid(layers: list[dict[str, Any]], models: list[dict[str, Any]], inputs: array[float],
                        targets: dict[str, Any], plan: dict[str, bool | int], *rest: Any) -> float:
                return train(layers, models, inputs, targets, {**plan, field: value}, *rest)

            with self.subTest(field=field, value=value):
                with patch.object(_cpu, "train_indexed_prediction", invalid):
                    with self.assertRaisesRegex(ValueError, "predictor dimensions"):
                        predictor.train_blocks(frames, actions, frames, **options)
                self.assertEqual(predictor.network.state_dict(), before)

    def test_losses_weights_moments_and_live_state_match_across_updates(self) -> None:
        generator = Random(97)
        observations = [[tuple(generator.uniform(-1.0, 1.0) for _ in range(3)) for _ in range(2)]
                        for _ in range(19)]
        actions = [(None, frame % 3) if frame % 3 else (2, None) for frame in range(19)]
        targets = [[tuple(generator.uniform(-1.0, 1.0) for _ in range(2)) for _ in range(2)]
                   for _ in range(19)]
        catalogs = (None, ((-1.0,), (0.0,), (1.0,)))
        for catalog in catalogs:
            for optimizer in ("sgd", "adam"):
                for checkpoint_steps in (1, 4, 11):
                    with self.subTest(catalog=catalog, optimizer=optimizer, checkpoint_steps=checkpoint_steps):
                        full = SuccessorPredictor(2, 3, (4, 7), 3, 2, action_descriptors=catalog, **TIMING)
                        checkpointed = full.with_batch(2)
                        for batch in range(3):
                            options: dict[str, Any] = dict(block=9, eta=0.017, optimizer=optimizer, start=batch == 0)
                            loss = full.train_blocks(observations, actions, targets, **options)
                            replay_loss = checkpointed.train_blocks(
                                observations, actions, targets, checkpoint_steps=checkpoint_steps, **options)
                            self.assertEqual(loss, replay_loss)
                            self.assertEqual(full.network.state_dict(), checkpointed.network.state_dict())

    def test_target_in_last_piece_changes_weight_activated_only_in_first_piece(self) -> None:
        model = SuccessorPredictor(1, 1, (1,), 1, 1, **TIMING)
        hidden, head = model.network.layers
        hidden.weights[0], hidden.bias[0] = 0.4, 0.0
        head.weights[0], head.bias[0] = 1.0, 0.0
        detached = model.with_batch(1)
        frames = [[(1.0,)]] + [[(0.0,)]] * 12
        actions = [(None,)] * 12 + [(0,)]
        targets = [[(1.0,)]] * 13
        before = hidden.weights[0]
        model.train_blocks(frames, actions, targets, block=13, checkpoint_steps=4, eta=0.2, optimizer="sgd")
        self.assertGreater(hidden.weights[0], before)

        detached.observe(frames[:9])
        detached.train_blocks(frames[9:], actions[9:], targets[9:], block=4, eta=0.2, optimizer="sgd")
        self.assertEqual(detached.network.layers[0].weights[0], before)

    def test_nonpositive_checkpoint_is_rejected_before_advancing(self) -> None:
        model = SuccessorPredictor(1, 1, (1,), 1, 1, **TIMING)
        before = model.network.state_dict()
        for checkpoint_steps in (-1, 0):
            with self.assertRaisesRegex(ValueError, "checkpoint_steps"):
                model.train_blocks([[(1.0,)]], [(0,)], [[(0.0,)]], block=1, eta=0.2,
                                   checkpoint_steps=checkpoint_steps)
            self.assertEqual(model.network.state_dict(), before)


if __name__ == "__main__":
    unittest.main()
