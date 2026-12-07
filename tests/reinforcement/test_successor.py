"""Action selection masks and exact credit for successor prediction."""
import unittest
from unittest.mock import patch

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT
from elisa_latent_equilibrium import ActorCritic, SuccessorPredictor
from elisa_latent_equilibrium._gpu_training import _blocks

TIMING = dict(dt=0.125, tau_m=0.5, tau_r=0.125)


def model(device):
    return SuccessorPredictor(1, 1, (2,), 2, 1, device=device, seed=12, **TIMING)


class SuccessorInference(unittest.TestCase):
    def test_actor_and_prediction_share_one_forward(self):
        predictor = model("cpu")
        learner = ActorCritic(predictor.network, 2, **TIMING, actor_learning_rate=0.1, critic_learning_rate=0.1)
        with patch.object(predictor.network, "run", wraps=predictor.network.run) as forward:
            learner.select_action([(1.0,)])
            features = learner.decision_features()
            scores = predictor.predict(features)
            self.assertNotEqual(scores[0], scores[1])
            self.assertEqual(predictor.predict(features, actions=(1, 0)), scores[::-1])
            self.assertEqual(forward.call_count, 1)
            learner.report_reward(0.0, [(0.0,)])
            learner.select_action()
            self.assertEqual(forward.call_count, 2)
        copy = predictor.with_batch(2)
        self.assertEqual(copy.predict(features), scores)
        self.assertEqual(copy.encode([[(1.0,), (0.0,)]]).shape, (1, 2, 2))


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class SuccessorTraining(unittest.TestCase):
    def test_missing_actions_leave_no_direct_gradient_on_every_block_path(self):
        for passes, steps in ((_blocks._LAYER_PASSES, 3), (_blocks._WAVEFRONT_PASSES, 3),
                              (_blocks._SPAN_PASSES, 64)):
            with self.subTest(passes=passes):
                predictor = model(BLOCK_DEVICE)
                before = predictor.network.state_dict()["layers"]
                observed = [(0.0,)] * (steps - 3) + [(1.0,), (0.0,), (0.0,)]
                actions = [(None,)] * (steps - 1) + [(1,)]
                features = [(0.0,)] * (steps - 1) + [(2.0,)]
                with patch.object(_blocks, "_PASSES", passes):
                    loss = predictor.train_blocks(observed, actions, features, block=steps, eta=0.05,
                                                  optimizer="sgd", start=True)
                after = predictor.network.state_dict()["layers"]
                self.assertGreater(loss, 1.0)
                self.assertLess(loss, 10.0)
                self.assertNotEqual(after[0]["weights"], before[0]["weights"])
                self.assertEqual(after[-1]["weights"][:2], before[-1]["weights"][:2])
                self.assertEqual(after[-1]["bias"][0], before[-1]["bias"][0])
                self.assertNotEqual(after[-1]["bias"][1], before[-1]["bias"][1])

    def test_fit_learns_opposing_successors_from_the_same_input(self):
        predictor = model(BLOCK_DEVICE)
        prefix = [(1.0,), (0.0,), (0.0,)]
        for _ in range(25):
            for action, target in ((0, -1.0), (1, 1.0)):
                predictor.train_blocks(prefix, [(None,), (None,), (action,)], [(0.0,), (0.0,), (target,)],
                                       block=3, eta=0.05, start=True)
        predictor.reset_state()
        hidden = predictor.encode(prefix)
        predictions = predictor.predict(tuple(hidden[-1, 0, unit] for unit in range(2)))
        self.assertLess(predictions[0][0], -0.8)
        self.assertGreater(predictions[1][0], 0.8)

    def test_selected_nonfinite_targets_are_rejected(self):
        predictor = model(BLOCK_DEVICE)
        with self.assertRaisesRegex(ValueError, "finite"):
            predictor.train_blocks([(0.0,)], [(0,)], [(float("nan"),)], block=1, eta=0.1, start=True)


class CPUSuccessorTraining(unittest.TestCase):
    def test_masked_reverse_matches_finite_difference_across_frames(self):
        frames = [(0.9,), (0.1,), (-0.2,), (0.0,)]
        actions = [(None,), (None,), (None,), (1,)]
        targets = [(0.0,), (0.0,), (0.0,), (0.8,)]

        def loss_after_perturbation(change):
            trial = model("cpu")
            trial.network.layers[0].weights[0] += change
            return trial.train_blocks(frames, actions, targets, block=4, eta=0.0, optimizer="sgd", start=True)

        epsilon, eta = 0.002, 0.1
        gradient = (loss_after_perturbation(epsilon) - loss_after_perturbation(-epsilon)) / (2 * epsilon)
        predictor = model("cpu")
        before = predictor.network.layers[0].weights[0]
        unused_bias = predictor.network.layers[-1].bias[0]
        predictor.train_blocks(frames, actions, targets, block=4, eta=eta, optimizer="sgd", start=True)
        self.assertGreater(abs(gradient), 0.0001)
        self.assertAlmostEqual(predictor.network.layers[0].weights[0] - before, -eta * gradient / 2, places=5)
        self.assertEqual(predictor.network.layers[-1].bias[0], unused_bias)

    @unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
    def test_adam_matches_gpu_across_batches_and_blocks(self):
        cpu = SuccessorPredictor(2, 2, (3, 2), 2, 2, device="cpu", seed=14, **TIMING)
        gpu = cpu.with_batch(2, device=BLOCK_DEVICE)
        frames = [[(step * 0.125, 0.5), (-0.4, step * -0.05)] for step in range(5)]
        actions = [(None, 1), (0, None), (1, 1), (None, 0), (1, 0)]
        targets = [[(0.3, step * -0.12), (step * 0.06, 0.7)] for step in range(5)]
        for fresh in (True, False, True):
            losses = [candidate.train_blocks(frames, actions, targets, block=2, eta=0.03, start=fresh)
                      for candidate in (cpu, gpu)]
            self.assertAlmostEqual(*losses, places=5)
            cpu_state, gpu_state = (candidate.network.state_dict() for candidate in (cpu, gpu))
            self.assertEqual(cpu_state["adam_steps"], gpu_state["adam_steps"])
            for local, remote in zip(cpu_state["layers"], gpu_state["layers"]):
                for field in ("weights", "bias", "soma", "rates", "velocity", "second_moment"):
                    for actual, expected in zip(local[field], remote[field]):
                        self.assertAlmostEqual(actual, expected, places=5, msg=field)
