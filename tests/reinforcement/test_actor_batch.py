"""Stepping many environments in one call matches stepping them one at a time."""

from __future__ import annotations

import pickle
import tempfile
import unittest
from array import array
from copy import deepcopy
from ctypes import addressof
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING, Any
from unittest import mock

from elisa_learn import (
    ActorCritic,
    BatchActorCritic,
    Critic,
    MultilayerGLE,
    _cpu_backend,
)
from reinforcement.reference_actor import draw_next

if TYPE_CHECKING:
    from collections.abc import Callable

    from elisa_learn import ActionDecision

ROWS, ACTIONS, WIDTH, SEED = 5, 3, 2, 11
OPTIONS: dict[str, Any] = dict(dt=0.125, tau_m=0.25, tau_r=0.125, gamma=0.9, actor_learning_rate=0.3,
               critic_learning_rate=0.2, lambda_actor=0.7, lambda_critic=0.5)


def chosen_alone(single: ActorCritic, turn: int, row: int,
                 inputs: list[list[tuple[float, ...]]] | None = None) -> ActionDecision:
    """What the sequential agent chooses in one environment with the number that the batch drew for that row."""
    draw_next(single, _cpu_backend().actor_draw(SEED, turn, row))
    return single.select_action(inputs, environment=row)


def packed(frames: list[list[tuple[float, ...]]]) -> memoryview[float]:
    values = array("f", (value for frame in frames for row in frame for value in row))
    return memoryview(values).cast("B").cast("f", (len(frames), ROWS, WIDTH))


class BatchActorCriticChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.model = MultilayerGLE.from_widths(1, (WIDTH, 4, 3, 1), seed=3)
        self.batch = BatchActorCritic(self.model, ACTIONS, ROWS, seed=SEED, **OPTIONS)

    def test_step_borrows_contiguous_frames_and_releases_feedback(self) -> None:
        raw = array("f", [0.5, -0.5] * ROWS)
        rewards = array("d", [0.25] * ROWS)
        ended = array("I", [0] * ROWS)
        elapsed = array("d", [0.125] * ROWS)
        native = self.batch._steps
        seen = []

        def observing(name: str) -> Callable[..., Any]:
            def observe(*arguments: Any) -> int:
                # The library reads the caller's own frames, which follow what came of the agent's actions.
                frames = arguments[0 if name == "act" else 6]
                self.assertEqual(addressof(frames._obj), raw.buffer_info()[0])
                seen.append(name)
                return native[name](*arguments)
            return observe

        watched = {name: observing(name) for name in ("act", "learn")}
        with (memoryview(raw).cast("B").cast("f", (1, ROWS, WIDTH)) as frames,
              mock.patch.object(self.batch, "_steps", watched)):
            self.batch.start(frames)
            raw[0] = 0.75
            self.batch.step(memoryview(rewards), frames, memoryview(ended), elapsed=memoryview(elapsed))
            with self.assertRaises(ValueError):
                self.batch.step(memoryview(rewards), frames, [True], elapsed=memoryview(elapsed))
        self.assertEqual(seen, ["act", "learn", "learn"])
        for values in (raw, rewards, ended, elapsed):
            values.append(0)

    def test_rejects_observations_overlapping_live_probabilities(self) -> None:
        frames = packed([[(0.5, -0.5)] * ROWS])
        self.batch.start(frames)
        before = self.batch.actor_weights
        overlap = self.batch.probabilities.cast("B")[:4 * ROWS * WIDTH].cast("f", (1, ROWS, WIDTH))
        with self.assertRaises(ValueError):
            self.batch.step([1.0] * ROWS, overlap)
        self.assertEqual(self.batch.actor_weights, before)
        self.batch.step([1.0] * ROWS, frames)

    def test_matches_sequential_environments_through_episode_ends(self) -> None:
        single = ActorCritic(self.model, ACTIONS, environments=ROWS, **OPTIONS)
        source = Random(5)

        def frames(steps: int) -> list[list[tuple[float, ...]]]:
            return [[tuple(source.uniform(-1, 1) for _ in range(WIDTH)) for _ in range(ROWS)] for _ in range(steps)]

        first = frames(2)
        chosen = list(self.batch.start(packed(first)))
        self.assertEqual(chosen, [chosen_alone(single, 0, row, [[step[row]] for step in first]).action
                                  for row in range(ROWS)])
        for turn in range(12):
            rewards = array("d", (source.uniform(-1, 1) for _ in range(ROWS)))
            ended = [source.random() < 0.3 for _ in range(ROWS)]
            following = frames(1 + turn % 2)
            errors = list(self.batch.step(rewards, packed(following), ended if turn % 3 else array("I", ended)))
            own = [[[step[row]] for step in following] for row in range(ROWS)]
            expected = [single.report_reward(rewards[row], None if ended[row] else own[row],
                                             terminated=ended[row], environment=row) for row in range(ROWS)]
            decisions = [chosen_alone(single, turn + 1, row, own[row] if ended[row] else None) for row in range(ROWS)]
            self.assertEqual(errors, expected)
            self.assertEqual(list(self.batch.actions), [decision.action for decision in decisions])
            self.assertEqual(self.batch.probabilities.tolist(),
                             [list(decision.probabilities) for decision in decisions])
        self.assertEqual(self.batch.actor_weights, single.actor_weights)
        self.assertEqual(self.batch.critic_weights, single.critic_weights)

    def test_copied_weights_of_its_network_stay_while_it_learns(self) -> None:
        agent = BatchActorCritic(self.model, ACTIONS, ROWS, seed=SEED, **dict(OPTIONS, hidden_learning_rate=0.1))
        frames = packed([[(0.5, -0.5)] * ROWS])
        agent.start(frames)
        weights = agent.network.layers[0].weights
        before, copied, numbers = weights[:], deepcopy(weights), list(weights)
        # The heads start at zero, so the first reward moves nothing below them.
        for _ in range(4):
            agent.step([1.0] * ROWS, frames, [False] * ROWS)
        self.assertNotEqual(list(weights), numbers)
        self.assertEqual((before.tolist(), copied.tolist()), (numbers, numbers))

    def test_copies_and_checkpoints_carry_on_between_an_action_and_its_reward(self) -> None:
        options: dict[str, Any] = dict(
            OPTIONS, hidden_learning_rate=0.1, lambda_hidden=0.8, critics={"far": Critic(0.99, 0.5)}
        )
        agent = BatchActorCritic(self.model, ACTIONS, ROWS, seed=SEED, **options)
        source = Random(6)

        def turn(agents: list[BatchActorCritic]) -> None:
            seen = array("f", (source.uniform(-1, 1) for _ in range(ROWS * WIDTH))).tobytes()
            frames = memoryview(seen).cast("f", (1, ROWS, WIDTH))
            rewards = [source.random() for _ in range(ROWS)]
            ended = [source.random() < 0.3 for _ in range(ROWS)]
            outcomes = [(one.step(rewards, frames, ended).tolist(), one.actions.tolist(), one.probabilities.tolist(),
                         one.actor_weights, one.critic_weights, one.network.state_dict()) for one in agents]
            for outcome in outcomes[1:]:
                self.assertEqual(outcome, outcomes[0])

        agent.start(packed([[(0.5, -0.5)] * ROWS]))
        for _ in range(3):
            turn([agent])
        resumed = BatchActorCritic(self.model, ACTIONS, ROWS, **options)
        with tempfile.TemporaryDirectory() as folder:
            agent.save(Path(folder) / "agent")
            resumed.load(Path(folder) / "agent")
            with self.assertRaisesRegex(ValueError, "shape"):
                self.batch.load(Path(folder) / "agent")
            with self.assertRaises(OSError):
                resumed.load(Path(folder) / "missing")
            (Path(folder) / "agent").write_bytes(b"nothing")
            with self.assertRaisesRegex(ValueError, "damaged"):
                resumed.load(Path(folder) / "agent")
        copies = [agent, resumed, deepcopy(agent), pickle.loads(pickle.dumps(agent))]
        for _ in range(4):
            turn(copies)

    def test_the_network_can_be_copied_away_from_the_agent(self) -> None:
        network = self.batch.network
        for copied in (deepcopy(network), pickle.loads(pickle.dumps(network))):
            self.assertEqual(copied.state_dict(), network.state_dict())
            copied.layers[0].weights[0] += 1.0
            self.assertNotEqual(copied.layers[0].weights[0], network.layers[0].weights[0])

    def test_rejects_misuse_without_changing_weights(self) -> None:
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
