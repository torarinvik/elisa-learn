"""Stepping many environments in one call matches stepping them one at a time."""
from array import array
from random import Random
import unittest

from elisa_latent_equilibrium import ActorCritic, BatchActorCritic, MultilayerGLE, _cpu_backend

ROWS, ACTIONS, WIDTH, SEED = 5, 3, 2, 11
OPTIONS = dict(dt=0.125, tau_m=0.25, tau_r=0.125, gamma=0.9, actor_learning_rate=0.3,
               critic_learning_rate=0.2, lambda_actor=0.7, lambda_critic=0.5)


class _BatchDraws:
    """Replays the batch's draws to a sequential agent, which selects in row order once per step."""

    def __init__(self):
        self.taken = 0

    def random(self):
        step, row = divmod(self.taken, ROWS)
        self.taken += 1
        return _cpu_backend().actor_draw(SEED, step, row)


def packed(frames):
    values = array("f", (value for frame in frames for row in frame for value in row))
    return memoryview(values).cast("B").cast("f", (len(frames), ROWS, WIDTH))


class BatchActorCriticChecks(unittest.TestCase):
    def setUp(self):
        self.model = MultilayerGLE.from_widths(1, (WIDTH, 4, 3, 1), seed=3)
        self.batch = BatchActorCritic(self.model, ACTIONS, ROWS, seed=SEED, **OPTIONS)

    def test_step_borrows_contiguous_frames_and_releases_feedback(self):
        raw = array("f", [0.5, -0.5] * ROWS)
        rewards = array("d", [0.25] * ROWS)
        ended = array("I", [0] * ROWS)
        elapsed = array("d", [0.125] * ROWS)
        native = self.batch._step

        def observe(frames, *args):
            self.assertIs(frames.obj, raw)
            self.assertEqual(frames[0], raw[0])
            return native(frames, *args)

        self.batch._step = observe
        with memoryview(raw).cast("B").cast("f", (1, ROWS, WIDTH)) as frames:
            self.batch.start(frames)
            raw[0] = 0.75
            self.batch.step(memoryview(rewards), frames.toreadonly(), memoryview(ended), elapsed=memoryview(elapsed))
            with self.assertRaises(ValueError):
                self.batch.step(memoryview(rewards), frames, [True], elapsed=memoryview(elapsed))
        for values in (raw, rewards, ended, elapsed):
            values.append(0)

    def test_rejects_observations_overlapping_live_probabilities(self):
        frames = packed([[(0.5, -0.5)] * ROWS])
        self.batch.start(frames)
        before = self.batch.actor_weights
        overlap = self.batch.probabilities.cast("B")[:4 * ROWS * WIDTH].cast("f", (1, ROWS, WIDTH))
        with self.assertRaises(ValueError):
            self.batch.step([1.0] * ROWS, overlap)
        self.assertEqual(self.batch.actor_weights, before)
        self.batch.step([1.0] * ROWS, frames)

    def test_matches_sequential_environments_through_episode_ends(self):
        single = ActorCritic(self.model, ACTIONS, environments=ROWS, **OPTIONS)
        single._random = _BatchDraws()
        source = Random(5)

        def frames(steps):
            return [[tuple(source.uniform(-1, 1) for _ in range(WIDTH)) for _ in range(ROWS)] for _ in range(steps)]

        first = frames(2)
        chosen = list(self.batch.start(packed(first)))
        self.assertEqual(chosen, [single.select_action([[step[row]] for step in first], environment=row).action
                                  for row in range(ROWS)])
        for turn in range(12):
            rewards = array("d", (source.uniform(-1, 1) for _ in range(ROWS)))
            ended = [source.random() < 0.3 for _ in range(ROWS)]
            following = frames(1 + turn % 2)
            errors = list(self.batch.step(rewards, packed(following), ended if turn % 3 else array("I", ended)))
            own = [[[step[row]] for step in following] for row in range(ROWS)]
            expected = [single.report_reward(rewards[row], None if ended[row] else own[row],
                                             terminated=ended[row], environment=row) for row in range(ROWS)]
            decisions = [single.select_action(own[row] if ended[row] else None, environment=row)
                         for row in range(ROWS)]
            self.assertEqual(errors, expected)
            self.assertEqual(list(self.batch.actions), [decision.action for decision in decisions])
            self.assertEqual(self.batch.probabilities.tolist(),
                             [list(decision.probabilities) for decision in decisions])
        self.assertEqual(self.batch.actor_weights, single.actor_weights)
        self.assertEqual(self.batch.critic_weights, single.critic_weights)

    def test_rejects_misuse_without_changing_weights(self):
        observation = packed([[(0.5, -0.5)] * ROWS])
        with self.assertRaisesRegex(RuntimeError, "start"):
            self.batch.step([0.0] * ROWS, observation)
        self.batch.start(observation)
        for rewards, frames, ended in (([0.0] * (ROWS - 1), observation, None),
                                       ([float("inf")] + [0.0] * (ROWS - 1), observation, None),
                                       ([0.0] * ROWS, observation, [True]),
                                       ([0.0] * ROWS, [[(0.0,)] * ROWS], None)):
            with self.assertRaises(ValueError):
                self.batch.step(rewards, frames, ended)
        self.assertEqual(self.batch.critic_weights, (0.0,) * 4)
        with self.assertRaisesRegex(ValueError, "CPU MultilayerGLE"):
            BatchActorCritic(object(), ACTIONS, ROWS, **OPTIONS)


if __name__ == "__main__":
    unittest.main()
