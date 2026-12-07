"""GPU replay keeps compact targets while preserving masked predictive updates."""

from gc import collect
from math import sin
import unittest
from unittest.mock import patch
from weakref import ref

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT
from elisa_latent_equilibrium import SuccessorReplay, SuccessorPredictor
from elisa_latent_equilibrium._gpu_training import _prediction_replay

TIMING = dict(dt=0.125, tau_m=0.625, tau_r=0.375)
BATCH, EXAMPLES, WIDTH, ACTIONS, FEATURES = 3, 7, 4, 5, 3
BATCHES = ((0, 1, 1), (3, 2, 5), (6, 4, 2), (0, 4, 2), (3, 3, 5))


def data(steps):
    frames = [[[sin(example + time / 4 + feature) for feature in range(WIDTH)] for time in range(steps)]
              for example in range(EXAMPLES)]
    actions = [[(example + time) % ACTIONS if time == steps - 1 or (time + example) % 7 == 0 else None
                for time in range(steps)] for example in range(EXAMPLES)]
    outcomes = [[[sin(time + feature + example / 2) if actions[example][time] is not None else float("nan")
                  for feature in range(FEATURES)] for time in range(steps)] for example in range(EXAMPLES)]
    return frames, actions, outcomes


def sampled(values, numbers, steps):
    return [[values[example][time] for example in numbers] for time in range(steps)]


def predictor(batch=BATCH):
    return SuccessorPredictor(batch, WIDTH, (8, 5), ACTIONS, FEATURES, seed=29, device=BLOCK_DEVICE, **TIMING)


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class PredictiveReplay(unittest.TestCase):
    def test_replay_matches_fresh_batches_and_reuses_kept_storage(self):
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

    def test_a_repeated_schedule_is_checked_once_and_holds_nothing_alive(self):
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

    def test_empty_batch_rejected_before_any_gpu_update(self):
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
