"""Many turns in one native call end where the same turns do that are taken one by one."""

from __future__ import annotations

import ctypes
import unittest
from array import array
from random import Random
from signal import SIGINT, raise_signal
from threading import Timer
from typing import TYPE_CHECKING, Any

from elisa_learn import (
    ActorCritic,
    BatchActorCritic,
    Critic,
    EnvironmentTurn,
    MultilayerGLE,
    NativeEnvironment,
    PolicyTrainer,
    PythonEnvironment,
    RecordedEnvironment,
)
from elisa_learn.networks import DenseNetwork, RolloutLearner

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT
from tests.interruptions import interrupt_in, needs_signals

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics

ROWS, INPUTS, ACTIONS, TURNS = 3, 2, 3, 40
TIMING: Dynamics = {"dt": 0.125, "tau_m": 0.25, "tau_r": 0.125}
RATES: dict[str, Any] = {"actor_learning_rate": 0.3, "critic_learning_rate": 0.2, "gamma": 0.9, "lambda_actor": 0.7,
         "lambda_critic": 0.5}


class World:
    """Numbers that move with the actions, spans of time that differ, and now and then an end."""

    def __init__(self, critics: int = 1, stops: int | None = None) -> None:
        self.random, self.critics, self.left = Random(5), critics, stops
        self.shown = array("f", (self.random.gauss(0, 1) for _ in range(ROWS * INPUTS)))

    def turn(self, actions: list[int]) -> tuple[list[float], list[float], list[int]]:
        """Every environment's rewards, how long its action took, and whether its episode ended."""
        if self.left is not None:
            self.left -= 1
            if self.left < 0:
                raise EOFError("the world is over")
        for place in range(len(self.shown)):
            self.shown[place] = 0.8 * self.shown[place] + 0.1 * actions[place // INPUTS] + self.random.gauss(0, 0.5)
        return ([action - 1 + self.random.gauss(0, 1) for action in actions for _ in range(self.critics)],
                [self.random.choice((1.0, 2.5, 0.5)) for _ in actions], [int(self.random.random() < 0.2) for _ in actions])

    def answer(self, turn: EnvironmentTurn) -> None:
        if turn.number:
            rewards, elapsed, ended = self.turn(turn.actions[:ROWS])
            for place, reward in enumerate(rewards):
                turn.rewards[place] = reward
            for row in range(ROWS):
                turn.elapsed[row], turn.ended[row] = elapsed[row], ended[row]
        for place, value in enumerate(self.shown):
            turn.observations[place] = value

    def frame(self, row: int) -> memoryview[float]:
        return memoryview(self.shown[row * INPUTS:(row + 1) * INPUTS]).cast("B").cast("f", (1, 1, INPUTS))

    def frames(self) -> memoryview[float]:
        return memoryview(self.shown[:]).cast("B").cast("f", (1, ROWS, INPUTS))


def batch(critics: dict[str, Critic] | None = None, **options: Any) -> BatchActorCritic:
    network = MultilayerGLE.from_widths(1, (INPUTS, 6, 4), seed=1)
    return BatchActorCritic(network, ACTIONS, ROWS, seed=3, critics=critics, **TIMING, **RATES, **options)


def held(agent: BatchActorCritic | ActorCritic) -> list[bytes]:
    parts = agent._actor if isinstance(agent, ActorCritic) else (agent._counts, agent._cells, agent._values)
    return [bytes(memoryview(part).cast("B")) for part in parts]


class PractiseTest(unittest.TestCase):
    def test_a_batch_of_environments(self) -> None:
        options: dict[str, Any]
        for options in ({}, {"hidden_learning_rate": 0.05, "lambda_hidden": 0.5},
                        {"critics": {"far": Critic(0.99, 0.5, "found")}}):
            with self.subTest(**options):
                critics = 2 if "critics" in options else 1
                many, single, world, by_hand = batch(**options), batch(**options), World(critics), World(critics)
                gained = many.practise(PythonEnvironment(world.answer), TURNS)
                single.start(by_hand.frames())
                for turn in range(TURNS):
                    rewards, elapsed, ended = by_hand.turn(list(single.actions))
                    single.step(rewards[::critics], by_hand.frames(), ended, elapsed=elapsed,
                                streams={"found": rewards[1::2]} if critics == 2 else None)
                    self.assertEqual(gained.tolist()[turn], rewards[::critics])
                self.assertEqual(held(many), held(single))
                self.assertEqual(many.network._steps, single.network._steps)
                self.assertEqual(list(many.actions), list(single.actions))

    def test_one_environment_after_another(self) -> None:
        options: dict[str, Any]
        for options in ({}, {"hidden_learning_rate": 0.05, "hidden_update_limit": 0.01}, {"action_features": 0}):
            with self.subTest(**options):
                many, single = (ActorCritic(MultilayerGLE.from_widths(1, (INPUTS, 6, 4), seed=1), ACTIONS, environments=ROWS,
                                            seed=3, **TIMING, **RATES, **options) for _ in range(2))
                world, by_hand, idle = World(), World(), [True] * ROWS
                gained = many.practise(PythonEnvironment(world.answer), TURNS)
                self.assertEqual(gained.shape, (TURNS, ROWS))
                for _ in range(TURNS):
                    actions = [single.select_action(by_hand.frame(row) if idle[row] else None, environment=row).action
                               for row in range(ROWS)]
                    rewards, elapsed, ended = by_hand.turn(actions)
                    for row in range(ROWS):
                        idle[row] = bool(ended[row])
                        single.report_reward(rewards[row], None if idle[row] else by_hand.frame(row), terminated=idle[row],
                                             elapsed=elapsed[row], environment=row)
                self.assertEqual(held(many), held(single))
                self.assertEqual([model.state_dict() for model in many._models], [model.state_dict() for model in single._models])
                # Either way of going on is open afterwards.
                self.assertEqual(many.select_action(world.frame(0) if idle[0] else None).action,
                                 single.select_action(by_hand.frame(0) if idle[0] else None).action)

    def test_whole_rollouts(self) -> None:
        options: dict[str, Any]
        for options in ({"optimizer": "adam"}, {"credit": "traces", "continuing": True}):
            with self.subTest(**options):
                many, single = (PolicyTrainer(MultilayerGLE.from_widths(ROWS, (INPUTS, 6, ACTIONS + 1), seed=1), seed=3, clip=0.2,
                                              **TIMING, **options) for _ in range(2))
                world, by_hand = World(), World()
                reports = many.practise(PythonEnvironment(world.answer), 5, steps=7, eta=0.05, passes=2)
                self.assertEqual(reports, tuple(self.rollout(single, by_hand) for _ in range(5)))
                self.assertEqual(many.network.state_dict(), single.network.state_dict())

    @unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
    def test_whole_rollouts_on_a_gpu(self) -> None:
        options: dict[str, Any]
        for options in ({"optimizer": "adam", "weight_decay": 0.01}, {"momentum": 0.5, "continuing": True}):
            with self.subTest(**options):
                many, single = (PolicyTrainer(
                    MultilayerGLE.from_widths(ROWS, (INPUTS, 6, ACTIONS + 1), seed=1, device=BLOCK_DEVICE), seed=3, clip=0.2,
                    **TIMING, **options) for _ in range(2))
                world, by_hand = World(), World()
                reports = many.practise(PythonEnvironment(world.answer), 5, steps=7, eta=0.05, passes=2)
                self.assertEqual(reports, tuple(self.rollout(single, by_hand) for _ in range(5)))
                self.assertEqual(many.network.state_dict(), single.network.state_dict())
                world.left = 3
                with self.assertRaisesRegex(EOFError, "the world is over"):
                    many.practise(PythonEnvironment(world.answer), 5, steps=7, eta=0.05)
                self.assertEqual(many.steps, 3)

    @staticmethod
    def rollout(trainer: PolicyTrainer, world: World) -> object:
        actions = trainer.start(world.shown[:])
        for _ in range(7):
            rewards, elapsed, ended = world.turn(list(actions))
            actions = trainer.step(rewards, world.shown[:], ended, elapsed=elapsed)
        return trainer.learn(0.05, passes=2)

    def test_the_librarys_own_network(self) -> None:
        network = DenseNetwork(ROWS, (INPUTS, 6, ACTIONS + 1), ("tanh", "linear"), seed=1, optimizer="adam")
        learner = RolloutLearner(network, seed=3, **TIMING)
        model = MultilayerGLE.from_widths(ROWS, (INPUTS, 6, ACTIONS + 1), seed=1)
        trainer = PolicyTrainer(model, seed=3, optimizer="adam", **TIMING)
        reports, others = (each.practise(PythonEnvironment(World().answer), 4, steps=7, eta=0.05) for each in (learner, trainer))
        self.assertEqual([tuple(report) for report in reports], [tuple(report) for report in others])
        self.assertEqual(list(network.part(0, "weights")), list(model.state_dict()["layers"][0]["weights"]))

    def test_an_environment_that_ends_the_call_is_heard(self) -> None:
        agent, world = batch(), World(stops=25)
        with self.assertRaisesRegex(EOFError, "the world is over"):
            agent.practise(PythonEnvironment(world.answer), TURNS)
        world.left = None
        single, by_hand = batch(), World()
        single.practise(PythonEnvironment(by_hand.answer), 25)
        self.assertEqual(held(agent), held(single))
        # A native environment has only its answer to end a call with.
        kind = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(EnvironmentTurn))
        self.assertEqual(len(agent.practise(NativeEnvironment(kind(lambda _context, _turn: 1)), TURNS)), 0)
        self.assertEqual(held(agent), held(single))

    @needs_signals
    def test_ctrl_c_right_before_a_turn_ends_the_call(self) -> None:
        agent, environment = batch(), PythonEnvironment(World().answer)
        inner = environment._heard.environment
        answer = inner.answer
        interrupt_in(inner, "answer")
        with self.assertRaises(KeyboardInterrupt):
            agent.practise(environment, TURNS)
        inner.context, inner.answer = None, answer
        self.assertEqual(len(agent.practise(environment, 5)), 5)

    def test_ctrl_c_ends_long_practice_in_a_recording(self) -> None:
        turns, agent = 5_000_000, batch()
        recording = RecordedEnvironment(array("f", bytes(4 * ROWS * INPUTS)), [0.0] * ROWS * ACTIONS, turns=1, environments=ROWS)
        pressed = Timer(0.2, raise_signal, (SIGINT,))
        pressed.start()
        try:
            with self.assertRaises(KeyboardInterrupt):
                agent.practise(recording, turns)
        finally:
            pressed.join()
        self.assertLess(agent.network._steps, turns)
        self.assertEqual(len(agent.practise(recording, 5)), 5)

    def test_a_recording_teaches_what_would_have_paid(self) -> None:
        # Environment and turn say which of two lights is on, and its action pays.
        lights = [[(turn + row) % 2 for row in range(ROWS)] for turn in range(6)]
        shown = array("f", (float(light == side) for row in lights for light in row for side in range(INPUTS)))
        payoffs = [float(light == action) for row in lights for light in row for action in range(ACTIONS)]
        recording = RecordedEnvironment(shown, payoffs, [True] * len(lights) * ROWS, turns=len(lights), environments=ROWS)
        agent = batch()
        gained = agent.practise(recording, 1000).tolist()
        self.assertEqual(recording.position, 1000 % 6)
        self.assertLess(sum(map(sum, gained[:20])), 0.7 * 20 * ROWS)
        self.assertGreater(sum(map(sum, gained[-100:])), 0.95 * 100 * ROWS)

    def test_what_does_not_fit_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "a row for each environment"):
            RecordedEnvironment(array("f", [0.0] * 5), [0.0] * 6, turns=1, environments=ROWS)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            RecordedEnvironment(array("f", [0.0]), [0.0], turns=0)
        agent = batch()
        with self.assertRaisesRegex(ValueError, "turns must be positive"):
            agent.practise(PythonEnvironment(World().answer), 0)

        def endless(turn: EnvironmentTurn) -> None:
            turn.rewards[0] = float("inf")

        with self.assertRaisesRegex(ValueError, "finite"):
            agent.practise(PythonEnvironment(endless), TURNS)
        trainer = PolicyTrainer(MultilayerGLE.from_widths(ROWS, (INPUTS, ACTIONS + 1), seed=1), **TIMING)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            trainer.practise(PythonEnvironment(World().answer), 1, steps=0, eta=0.1)
        alone = ActorCritic(MultilayerGLE.from_widths(1, (INPUTS, 6, 4), seed=1), ACTIONS, action_feature_width=1,
                            action_features=lambda _seen, actions: [[float(action)] for action in actions], **TIMING, **RATES)
        with self.assertRaisesRegex(ValueError, "the library can run"):
            alone.practise(PythonEnvironment(World().answer), 1)


if __name__ == "__main__":
    unittest.main()
