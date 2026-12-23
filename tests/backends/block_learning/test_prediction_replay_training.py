"""Learning on a GPU from kept histories is what learning from fresh batches of them is."""

from __future__ import annotations

from array import array
from gc import collect
import unittest
from unittest.mock import patch
from weakref import ref

from backends.block_device import BLOCKS_BUILT, NOT_BUILT
from reinforcement.test_prediction_replay import ACTIONS, BATCHES, EXAMPLES, FEATURES, WIDTH, data, predictor, sampled

from elisa_learn import SuccessorReplay
from elisa_learn._gpu_training import _prediction_replay


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class PredictiveReplay(unittest.TestCase):
    def test_upload_reuses_only_host_storage(self) -> None:
        model, reference = predictor(), predictor()
        frames, actions, targets = data(5)
        codes = array("I", (0 if a is None else a + 1 for row in actions for a in row))
        view = memoryview(codes).cast("B").cast("I", (EXAMPLES, 5))
        first = model.keep_replay(frames, view, targets, encoded_actions=True)
        scratch = model._replay_staging
        shorter = model.keep_replay(*data(3))
        self.assertIs(model._replay_staging, scratch)
        self.assertEqual(shorter.device_bytes, reference.keep_replay(*data(3)).device_bytes)
        other = reference.keep_replay(frames, actions, targets)
        codes[:] = array("I", (code % ACTIONS + 1 if code else 0 for code in codes))
        second = model.keep_replay(frames, view, targets, encoded_actions=True)
        self.assertIs(model._replay_staging, scratch)
        self.assertIsNot(first._observed, second._observed)
        self.assertEqual(first._observed, other._observed)
        self.assertEqual(model.train_replay(first, BATCHES, eta=0.02),
                         reference.train_replay(other, BATCHES, eta=0.02))

    def test_replay_matches_fresh_batches_and_reuses_kept_storage(self) -> None:
        for steps in (5, 65):
            for optimizer in ("sgd", "adam"):
                with self.subTest(steps=steps, optimizer=optimizer):
                    direct, kept = predictor(), predictor()
                    frames, actions, targets = data(steps)
                    # The kept examples can outlive their original trainer and use another batch size.
                    replay = predictor(1).keep_replay(frames, actions, targets)
                    self.assertIsInstance(replay, SuccessorReplay)
                    self.assertEqual(replay.shape, (EXAMPLES, steps, WIDTH, FEATURES))
                    self.assertEqual(replay.device_bytes, 4 * (1 + EXAMPLES * steps * (WIDTH + FEATURES + 1)))
                    self.assertLess(replay.device_bytes, EXAMPLES * steps * 4 * (WIDTH + ACTIONS * FEATURES))
                    for _ in range(2):
                        expected = [direct.train_blocks(*(sampled(values, numbers, steps)
                                                          for values in (frames, actions, targets)),
                                                        block=steps, eta=0.02, optimizer=optimizer, start=True)
                                    for numbers in BATCHES]
                        with patch.object(_prediction_replay, "_device_call", wraps=_prediction_replay._device_call) as run:
                            actual = kept.train_replay(replay, BATCHES, eta=0.02, optimizer=optimizer, max_batches=2)
                        self.assertEqual(run.call_count, 3)
                        for call in run.call_args_list:
                            source = call.args[1][0]
                            self.assertEqual(source.given()[0], (None, None))
                            self.assertIs(source.examples._kept, replay._kept)
                        self.assertEqual(len(actual), len(expected))
                        for found, wanted in zip(actual, expected):
                            self.assertAlmostEqual(found, wanted, places=6)
                        obtained, wanted = kept.network.state_dict(), direct.network.state_dict()
                        self.assertEqual(obtained["steps"], wanted["steps"])
                        self.assertEqual(obtained.get("adam_steps"), wanted.get("adam_steps"))
                        for current, reference in zip(obtained["layers"], wanted["layers"]):
                            for field in ("weights", "bias", "soma", "rates", "error_state", "errors",
                                          "velocity", "second_moment"):
                                for value, expected_value in zip(current.get(field, ()), reference.get(field, ())):
                                    self.assertAlmostEqual(value, expected_value, places=6, msg=field)

    def test_a_repeated_schedule_is_checked_once_and_holds_nothing_alive(self) -> None:
        model = predictor()
        replay = model.keep_replay(*data(5))
        checked = model.replay_batches(replay, BATCHES)
        self.assertIs(model.replay_batches(replay, [list(row) for row in BATCHES]), checked)
        self.assertIsNot(model.replay_batches(replay, BATCHES[:2]), checked)
        model.train_replay(replay, checked, eta=0.02)
        model.train_replay(replay, BATCHES[:2], eta=0.02)
        history, network = ref(replay), ref(model.network)
        del replay, model
        self.assertIsNone(history())
        collect()  # the network and its block learner name each other
        self.assertIsNone(network())
        self.assertEqual(len(checked), len(BATCHES))

    def test_empty_batch_rejected_before_any_gpu_update(self) -> None:
        model = predictor()
        frames, actions, targets = data(3)
        actions[-1] = [None] * 3
        replay = model.keep_replay(frames, actions, targets)
        before = model.network.state_dict()
        with self.assertRaisesRegex(ValueError, "each replay batch"):
            model.train_replay(replay, ((0, 1, 2), (6, 6, 6)), eta=0.01)
        self.assertEqual(model.network.state_dict(), before)
        with self.assertRaisesRegex(ValueError, "one executed action"):
            model.keep_replay(frames, [*actions, ()], targets)
        with self.assertRaisesRegex(ValueError, "finite"):
            actions[-1][0] = 0
            targets[-1][0][0] = float("nan")
            model.keep_replay(frames, actions, targets)


if __name__ == "__main__":
    unittest.main()
