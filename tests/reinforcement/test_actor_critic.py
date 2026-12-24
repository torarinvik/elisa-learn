"""Delayed credit, episode boundaries, and frozen forward activity."""

from __future__ import annotations

from array import array
from copy import deepcopy
from math import exp
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
import unittest
from unittest.mock import patch

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT
from elisa_learn import ActorCritic, Critic, DenseGLE, MultilayerGLE, PythonEnvironment, _cpu_backend
from reinforcement.reference_actor import POLICY, ReferenceActor

if TYPE_CHECKING:
    from collections.abc import Iterator

    from elisa_learn import EnvironmentTurn
    from elisa_learn._types import Device, Dynamics

TIMING: Dynamics = {"dt": 0.125, "tau_m": 0.125, "tau_r": 0.125}
CHOICE = [(0.0,), (0.0,), (1.0,)]
WAIT = [(0.0,), (0.0,), (0.0,)]


class ActorCriticChecks(unittest.TestCase if TYPE_CHECKING else object):
    device: Device
    block: int | None

    def learner(self, **options: Any) -> tuple[MultilayerGLE, ActorCritic]:
        model = MultilayerGLE([DenseGLE(1, 1, 1, [1.0]), DenseGLE(1, 1, 1, [2.0])], device=self.device)
        agent = ActorCritic(model, 2, **TIMING, gamma=0.8, actor_learning_rate=0.5,
                            critic_learning_rate=0.25, block=self.block, **options)
        return model, agent

    def test_delayed_reward_credits_the_earlier_choice_only_with_its_trace(self) -> None:
        for lambda_actor, lambda_critic in ((0.0, 0.0), (0.75, 0.0), (0.0, 0.5), (0.75, 0.5)):
            with self.subTest(lambda_actor=lambda_actor, lambda_critic=lambda_critic):
                model, agent = self.learner(lambda_actor=lambda_actor, lambda_critic=lambda_critic)
                initial_layers = model.state_dict()["layers"]
                forward = "run" if self.block is None else "run_blocks"
                with patch.object(model, forward, wraps=getattr(model, forward)) as advance:
                    decision = agent.select_action(CHOICE)
                    for _ in range(3):
                        self.assertEqual(agent.report_reward(0.0, WAIT), 0.0)
                        self.assertEqual(agent.select_action(available_actions=(0,)).probabilities, (1.0, 0.0))
                    self.assertEqual(agent.actor_weights, ((0.0, 0.0), (0.0, 0.0)))
                    self.assertEqual(agent.critic_weights, (0.0, 0.0))
                    self.assertEqual(agent.report_reward(1.0, terminated=True), 1.0)
                    self.assertEqual(advance.call_count, 4)
                self.assertEqual(decision.probabilities, (0.5, 0.5))
                expected_actor = 0.5 * (0.8 * lambda_actor) ** 3 * 0.5
                self.assertAlmostEqual(agent.actor_weights[decision.action][0], expected_actor)
                self.assertAlmostEqual(agent.actor_weights[1 - decision.action][0], -expected_actor)
                self.assertAlmostEqual(agent.critic_weights[0], 0.25 * (0.8 * lambda_critic) ** 3)
                self.assertEqual(model.state_dict()["layers"], initial_layers)

    def test_terminal_and_truncated_episodes_clear_both_traces(self) -> None:
        for terminated in (True, False):
            with self.subTest(terminated=terminated):
                model, agent = self.learner(lambda_actor=1.0, lambda_critic=1.0)
                agent.select_action(CHOICE)
                agent.report_reward(0.0, CHOICE, terminated=terminated, truncated=not terminated)
                self.assertEqual(tuple(model.layers[0].rates), (0.0,))
                agent.select_action(WAIT, available_actions=(0,))
                self.assertEqual(agent.report_reward(1.0, terminated=True), 1.0)
                self.assertEqual(agent.actor_weights, ((0.0, 0.0), (0.0, 0.0)))
                self.assertEqual(agent.critic_weights, (0.0, 0.25))

    def test_truncation_bootstraps_from_final_activity(self) -> None:
        for terminated, truncated, expected in ((True, False, -0.25), (True, True, -0.25), (False, True, 0.15)):
            with self.subTest(terminated=terminated, truncated=truncated):
                model, agent = self.learner()
                agent.select_action(CHOICE, available_actions=(0,))
                agent.report_reward(1.0, terminated=True)
                self.assertEqual(agent.critic_weights, (0.25, 0.25))
                agent.select_action(WAIT, available_actions=(0,))
                delta = agent.report_reward(0.0, CHOICE, terminated=terminated, truncated=truncated)
                self.assertAlmostEqual(delta, expected)
                self.assertAlmostEqual(agent.critic_weights[1], 0.25 + 0.25 * expected)
                self.assertEqual(tuple(model.layers[0].rates), (0.0,))

    def test_environments_keep_separate_traces_and_use_the_policy_at_selection(self) -> None:
        _, agent = self.learner(environments=2, lambda_actor=1.0, lambda_critic=1.0)
        earlier = agent.select_action(CHOICE, environment=0)
        agent.report_reward(0.0, WAIT, environment=0)
        agent.select_action(WAIT, available_actions=(0,), environment=1)
        agent.report_reward(1.0, terminated=True, environment=1)
        self.assertEqual(agent.actor_weights, ((0.0, 0.0), (0.0, 0.0)))
        self.assertEqual(agent.critic_weights, (0.0, 0.25))

        pending = agent.select_action(environment=0)
        agent.select_action(CHOICE, environment=1)
        agent.report_reward(2.0, terminated=True, environment=1)
        prior = agent.actor_weights
        delta = agent.report_reward(1.0, terminated=True, environment=0)
        self.assertNotEqual(delta, 0.0)
        for action, (before, after) in enumerate(zip(prior, agent.actor_weights)):
            earlier_score = (action == earlier.action) - earlier.probabilities[action]
            pending_score = (action == pending.action) - pending.probabilities[action]
            self.assertAlmostEqual(after[0] - before[0], 0.5 * delta * 0.8 * earlier_score)
            self.assertAlmostEqual(after[1] - before[1], 0.5 * delta * (0.8 * earlier_score + pending_score))

    def test_next_action_reuses_activity_and_rejects_a_duplicate_observation(self) -> None:
        _, agent = self.learner()
        agent.select_action(WAIT, available_actions=(0,))
        agent.report_reward(0.0, CHOICE)
        with self.assertRaisesRegex(ValueError, "already advanced"):
            agent.select_action(CHOICE)
        decision = agent.select_action()
        agent.report_reward(1.0, terminated=True)
        self.assertEqual(agent.actor_weights[decision.action], (0.25, 0.25))


class TestActorCriticCPU(ActorCriticChecks, unittest.TestCase):
    device = "cpu"
    block = None

    def test_fused_native_transitions_match_the_python_reference(self) -> None:
        native, reference = (kind(MultilayerGLE.from_widths(1, (1, 4, 2), seed=47), 3, dt=0.125, tau_m=0.625,
                                  tau_r=0.25, gamma=0.9, actor_learning_rate=0.07, critic_learning_rate=0.03,
                                  lambda_actor=0.7, lambda_critic=0.8, environments=2, seed=95)
                             for kind in (ActorCritic, ReferenceActor))
        for _ in range(4):
            for environment in (0, 1, 0, 1):
                first = [agent.select_action(CHOICE, available_actions=(2, 0), environment=environment)
                         for agent in (native, reference)]
                self.assertEqual(first[0].action, first[1][0])
                for given, expected in zip(first[0].probabilities, first[1][1]):
                    self.assertAlmostEqual(given, expected, places=13)
                for agent in (native, reference):
                    agent.report_reward(0.2, WAIT, environment=environment)
                    agent.select_action(available_actions=(1,), environment=environment)
                errors = [agent.report_reward(-0.4, CHOICE, truncated=True, environment=environment)
                          for agent in (native, reference)]
                self.assertAlmostEqual(*errors, places=13)
        for actual, expected in zip(native.critic_weights, reference.critic):
            self.assertAlmostEqual(actual, expected, places=13)
        for actual_row, expected_row in zip(native.actor_weights, reference.actor):
            for actual, expected in zip(actual_row, expected_row):
                self.assertAlmostEqual(actual, expected, places=13)

    def test_copies_and_pickles_carry_on_between_an_action_and_its_reward(self) -> None:
        model = MultilayerGLE.from_widths(1, (1, 4, 2), seed=47)
        agent = ActorCritic(model, 3, **TIMING, actor_learning_rate=0.3, critic_learning_rate=0.2, lambda_actor=0.6,
                            hidden_learning_rate=0.1, lambda_hidden=0.6, environments=2, seed=4)
        agent.select_action(CHOICE)
        agent.report_reward(0.5, WAIT)
        agent.select_action(CHOICE, environment=1)
        agents = [agent, deepcopy(agent), pickle.loads(pickle.dumps(agent))]

        def turn(one: ActorCritic) -> tuple[Any, ...]:
            decisions = [one.select_action(available_actions=(2, 1)), one.report_reward(1.0, terminated=True),
                         one.report_reward(-1.0, CHOICE, environment=1), one.select_action(environment=1),
                         one.report_reward(0.5, terminated=True, environment=1), one.select_action(CHOICE),
                         one.report_reward(0.25, WAIT), one.select_action(CHOICE, environment=1)]
            return decisions, one.actor_weights, one.critic_errors, one._models[1].state_dict()["layers"]

        for _ in range(3):
            first, *others = map(turn, agents)
            self.assertEqual(others, [first] * 2)
        self.assertIs(agents[2]._models[0].layers[0].weights, agents[2]._models[1].layers[0].weights)

    def test_an_actor_from_a_file_carries_on_between_an_action_and_its_reward(self) -> None:
        def begun(model: MultilayerGLE, actions: int = 3, seed: int = 4) -> ActorCritic:
            return ActorCritic(model, actions, **TIMING, actor_learning_rate=0.3,
                               critic_learning_rate=0.2, lambda_actor=0.6, hidden_learning_rate=0.1, lambda_hidden=0.6,
                               environments=2, seed=seed, critics={"near": Critic(0.5, 0.25, learning_rate=0.1)})

        def turns(agent: ActorCritic) -> list[Any]:
            made: list[Any] = [agent.report_reward(1.0, WAIT), agent.select_action(), agent.report_reward(0.5, terminated=True)]
            for environment, reward in ((1, 0.5), (0, -1.0), (1, 0.0), (0, 1.0)):
                made += [agent.select_action(CHOICE, environment=environment),
                         agent.report_reward(reward, terminated=True, environment=environment)]
            return [made, agent.actor_weights, agent.critic_weights, agent.critic_errors, agent._models[0].state_dict()]

        with TemporaryDirectory() as folder:
            path = Path(folder) / "actor"
            agent = begun(MultilayerGLE.from_widths(1, (1, 4, 2), seed=47))
            for place in range(6):
                agent.select_action(CHOICE, environment=place % 2)
                agent.report_reward(1.0 - place % 3, terminated=True, environment=place % 2)
            agent.select_action(CHOICE)
            agent.save(path)
            again = begun(MultilayerGLE.from_state_dict(agent._models[0].state_dict()), seed=5)
            expected = turns(agent)
            again.load(path)
            self.assertEqual(turns(again), expected)
            self.assertEqual(again.fading, agent.fading)

            other = begun(MultilayerGLE.from_widths(1, (1, 4, 2), seed=47), actions=2)
            weights = other.actor_weights
            with self.assertRaisesRegex(ValueError, "another shape"):
                other.load(path)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                other.load(path)
            with self.assertRaises(OSError):
                other.load(Path(folder) / "missing")
            self.assertEqual(other.actor_weights, weights)
            other.select_action(CHOICE)

    def test_what_an_actor_lends_the_library(self) -> None:
        model = MultilayerGLE.from_widths(1, (1, 4, 2), seed=47)
        options: dict[str, Any] = {**TIMING, "actor_learning_rate": 0.3, "critic_learning_rate": 0.2, "environments": 2}
        agent = ActorCritic(model, 3, hidden_learning_rate=0.1, **options)
        (actor, first, own), (same, shared, second) = agent._lent(0) or (0, 0, 1), agent._lent(1) or (0, 0, 0)
        self.assertEqual((actor, first), (same, shared))
        self.assertEqual(first, own)
        self.assertEqual(len({actor, first, second, 0}), 4)
        # Rewards teach the second network's layers where the first one has them.
        self.assertIs(agent._models[1].layers[0].weights, model.layers[0].weights)
        self.assertEqual(agent._lent(1), (same, shared, second))
        self.assertIsNone(ActorCritic(model, 3, action_features=lambda _, menu: [[0.0]] * len(menu), action_feature_width=1,
                                      **options)._lent(0))
        views = agent._part(POLICY)
        kept = list(views)
        del agent
        self.assertEqual(list(views), kept)

    def test_the_network_of_a_second_environment_follows_what_the_first_learns(self) -> None:
        def begun() -> ActorCritic:
            return ActorCritic(MultilayerGLE.from_widths(1, (1, 4, 2), seed=47), 3, **TIMING, actor_learning_rate=0.3,
                               critic_learning_rate=0.2, hidden_learning_rate=0.5, lambda_hidden=0.6, environments=2, seed=4)

        def moved(agent: ActorCritic) -> None:
            # The memory of the first network moves with its first moments.
            agent._models[0]._start_moments(("velocity",))

        for name, change in (("made", lambda agent: agent), ("copied", deepcopy),
                             ("pickled", lambda agent: pickle.loads(pickle.dumps(agent))),
                             ("moved", lambda agent: moved(agent) or agent)):
            with self.subTest(name):
                agent = change(begun())
                first, second = (model.layers[0] for model in agent._models)
                start = list(first.weights)
                for _ in range(5):
                    agent.select_action(CHOICE)
                    agent.report_reward(1.0, terminated=True)
                self.assertNotEqual(list(first.weights), start)
                agent.select_action(CHOICE, environment=1)
                self.assertEqual(list(second.weights), list(first.weights))
                expected = agent._models[0].with_batch(1)
                expected.reset_state()
                shown = expected.run(CHOICE, [[0.0, 0.0]] * len(CHOICE), eta=0.0, record_layer=0, **TIMING)
                for seen, rate in zip(agent.decision_features(environment=1), shown.cast("B").cast("f")[-4:]):
                    self.assertAlmostEqual(seen, rate, places=6)

    def test_a_scale_set_on_the_network_holds_in_every_environment(self) -> None:
        """The layers that rewards teach have one set of weights, and so one scale of learning."""
        for scale in (0.0, 1.0):
            model = MultilayerGLE.from_widths(1, (2, 4, 1), seed=2, activation="tanh")
            agent = ActorCritic(model, 2, **TIMING, actor_learning_rate=0.5, critic_learning_rate=0.1,
                                hidden_learning_rate=0.1, environments=2)
            model.layers[0].eta_scale = scale
            before = list(model.layers[0].weights)
            for _ in range(4):
                agent.select_action([[1.0, -0.5]], environment=1)
                agent.report_reward(1.0, terminated=True, environment=1)
            self.assertEqual(list(model.layers[0].weights) == before, not scale)

    def test_plain_layers_practise_too(self) -> None:
        """Every turn is the one that select_action() and report_reward() would take."""
        def answer(turn: EnvironmentTurn) -> None:
            turn.observations[0], turn.observations[1] = 1.0, 0.5 * turn.number
            if turn.number:
                turn.rewards[0], turn.ended[0] = 1.0, False
        agents = [ActorCritic(MultilayerGLE.from_widths(1, (2, 3, 1), seed=2, activation="linear"), 2, **TIMING,
                              actor_learning_rate=0.5, critic_learning_rate=0.1, seed=4) for _ in range(2)]
        agents[0].practise(PythonEnvironment(answer), 3)
        for turn in range(3):
            agents[1].select_action([[1.0, 0.5 * turn]] if not turn else None)
            agents[1].report_reward(1.0, [[1.0, 0.5 * (turn + 1)]])
        self.assertEqual(agents[0].actor_weights, agents[1].actor_weights)
        self.assertEqual(agents[0].critic_weights, agents[1].critic_weights)

    def test_an_environment_cannot_change_who_practises_in_it(self) -> None:
        """It is refused, by the name of the call, and the practice goes on as if it had not asked."""
        def begun() -> ActorCritic:
            return ActorCritic(MultilayerGLE.from_widths(1, (2, 3, 1), seed=2, activation="tanh"), 2, **TIMING,
                               actor_learning_rate=0.5, critic_learning_rate=0.1, hidden_learning_rate=0.1, seed=4)

        def quiet(turn: EnvironmentTurn) -> None:
            turn.observations[0], turn.observations[1] = 1.0, 0.5 * turn.number
            if turn.number:
                turn.rewards[0], turn.ended[0] = 1.0, False

        agents, seen, refused = [begun(), begun()], [[1.0, 0.5]], []

        def meddling(turn: EnvironmentTurn) -> None:
            agent, network = agents[0], agents[0]._models[0]
            for change in (lambda: agent.select_action(seen), lambda: agent.report_reward(1.0, seen),
                           lambda: network.run(seen, [[0.0]], eta=0.0, **TIMING),
                           lambda: network.train(seen, [[0.0]], eta=0.1, optimizer="adam", **TIMING)):
                with self.assertRaisesRegex(RuntimeError, "agent_practise is still running|has not come back"):
                    change()
                refused.append(change)
            quiet(turn)

        gained = [list(agent.practise(PythonEnvironment(answer), 3).cast("B").cast("d"))
                  for agent, answer in zip(agents, (meddling, quiet))]
        self.assertEqual((len(refused), gained[0]), (16, gained[1]))
        self.assertEqual(agents[0].actor_weights, agents[1].actor_weights)
        self.assertEqual(agents[0]._models[0].state_dict(), agents[1]._models[0].state_dict())
        agents[0]._models[0].train(seen, [[0.0]], eta=0.1, optimizer="adam", **TIMING)

    def test_fused_actor_observes_replaced_weights_and_validates_edited_timings(self) -> None:
        hidden = DenseGLE(1, 1, 1, [1.0], tau_m=(0.125,))
        model = MultilayerGLE([hidden, DenseGLE(1, 1, 1, [1.0])])
        agent = ActorCritic(model, 2, **TIMING, actor_learning_rate=0.1, critic_learning_rate=0.1)
        agent.select_action(CHOICE)
        self.assertEqual(agent.decision_features(), (1.0,))
        agent.report_reward(1.0, terminated=True)
        hidden.weights = array("f", [2.0])
        agent.select_action(CHOICE)
        self.assertEqual(agent.decision_features(), (2.0,))
        state = model.state_dict()
        hidden.tau_m[0] = 0.0625
        with self.assertRaisesRegex(ValueError, "tau_m must be at least dt"):
            agent.report_reward(1.0, CHOICE)
        self.assertEqual(model.state_dict()["steps"], state["steps"])
        hidden.tau_m[0] = 0.125
        agent.report_reward(1.0, terminated=True)


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class TestActorCriticBlocks(ActorCriticChecks, unittest.TestCase):
    device = BLOCK_DEVICE
    block = 2


class SharedActionEffectPolicy(unittest.TestCase):
    def test_sparse_menu_uses_action_weights_and_slot_effects(self) -> None:
        policy = _cpu_backend().actor_policy
        menu = array("I", [3, 0])
        empty = array("d")
        features = array("d", [1.0])
        scores = array("d", [7.0]) * 4
        gradient = array("d", [7.0])
        local = array("d", [0.0, 90.0, -90.0, 1.0])
        shared = array("d", [1.0])
        effects = array("d", [1.0, 0.0])
        first = 1.0 / (1.0 + exp(-1.0))
        for draw, chosen in ((0.5, 3), (0.9, 0)):
            self.assertEqual(policy(local, features, empty, menu, scores, empty, draw), chosen)
            self.assertEqual(list(scores[1:3]), [0.0, 0.0])
            self.assertAlmostEqual(scores[3], first)
            self.assertAlmostEqual(scores[0], 1.0 - first)
            expected = scores[:]
            self.assertEqual(policy(shared, features, effects, menu, scores, gradient, draw), chosen)
            self.assertEqual(scores, expected)
            self.assertAlmostEqual(gradient[0], float(chosen == 3) - first)

    def test_shared_gradient_accumulates_each_menu_row_once(self) -> None:
        weights = array("d", [2.0, 1.0])
        effects = array("d", [1.0, -1.0, 2.0, 1.0, -1.0, 2.0])
        menu = array("I", [4, 0, 2])
        scores = array("d", [0.0]) * 5
        gradient = array("d", [9.0, 9.0])
        for draw, slot in ((0.5, 1), (0.999, 2)):
            action = _cpu_backend().actor_policy(weights, array("d"), effects, menu, scores, gradient, draw)
            self.assertEqual(action, menu[slot])
            for feature in range(2):
                mean = 0.0
                for i, choice in enumerate(menu):
                    mean += scores[choice] * effects[2 * i + feature]
                self.assertEqual(gradient[feature], effects[2 * slot + feature] - mean)

    def test_shared_gradient_rounds_products_before_adding(self) -> None:
        effects = array("d", [0.2, -0.3])
        scores = array("d", [0.0, 0.0])
        gradient = array("d", [0.0])
        chosen = _cpu_backend().actor_policy(array("d", [1.0]), array("d"), effects,
                                             array("I", [1, 0]), scores, gradient, 0.0)
        self.assertEqual(chosen, 1)
        mean = scores[1] * effects[0] + scores[0] * effects[1]
        self.assertEqual(gradient[0], effects[0] - mean)

    def test_invalid_policy_buffers_and_forced_choice(self) -> None:
        policy = _cpu_backend().actor_policy
        menu = array("I", [2, 0])
        empty = array("d")
        scores = array("d", [1.0, 1.0, 1.0])
        gradient = array("d", [1.0, 1.0])
        features = array("d", [1.0])
        weights = array("d", [0.0, 1.0])
        self.assertEqual(policy(weights, features, empty, menu, scores, empty, 0.0), -1)
        self.assertEqual(policy(weights, features, features, menu, scores, gradient, 0.0), -1)
        self.assertEqual(policy(features, features, weights, menu, scores, gradient, 0.0), -1)
        self.assertEqual(policy(empty, empty, empty, menu[:1], scores, gradient, 0.0), 2)
        self.assertEqual(list(scores), [0.0, 0.0, 1.0])
        self.assertEqual(list(gradient), [0.0, 0.0])

    def test_reward_uses_the_effects_recorded_before_the_forced_action(self) -> None:
        effects = [-1.0, 1.0]

        def read_effects(hidden: tuple[float, ...], actions: tuple[int, ...]) -> Iterator[Any]:
            return ((effects[action],) for action in actions)

        model = MultilayerGLE([DenseGLE(1, 1, 1, [1.0]), DenseGLE(1, 1, 1, [1.0])])
        actor = ActorCritic(model, 2, **TIMING, actor_learning_rate=0.25, critic_learning_rate=0.0,
                            gamma=1.0, lambda_actor=0.8, action_features=read_effects, action_feature_width=1)
        choice = actor.select_action(CHOICE)
        self.assertEqual(choice.probabilities, (0.5, 0.5))
        actor.report_reward(0.0, WAIT)
        effects[:] = [100.0, -100.0]
        actor.select_action(available_actions=(1,))
        actor.report_reward(1.0, terminated=True)
        selected_effect = 1.0 if choice.action else -1.0
        self.assertAlmostEqual(actor.actor_weights[0][0], 0.25 * 0.8 * selected_effect)

    def test_cpu_layer_uses_effects_from_the_same_forward_as_the_critic(self) -> None:
        hidden = DenseGLE(1, 1, 1, [1.0])
        head = DenseGLE(1, 1, 2, [-1.0, 1.0])
        model = MultilayerGLE([hidden, head])
        actor = ActorCritic(model, 2, **TIMING, actor_learning_rate=1.0, critic_learning_rate=0.0,
                            action_features=-1)
        with patch.object(model, "run", wraps=model.run) as forward:
            chosen = actor.select_action(CHOICE)
            actor.report_reward(1.0 if chosen.action == 1 else -1.0, terminated=True)
            decision = actor.select_action(CHOICE)
            self.assertEqual(forward.call_count, 2)
            scores = actor.policy_probabilities((1.0,), effects=((-1.0,), (1.0,)))
            self.assertEqual(decision.probabilities, scores)
            self.assertGreater(scores[1], scores[0])
