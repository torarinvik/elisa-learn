"""Delayed credit, episode boundaries, and frozen forward activity."""
from array import array
import unittest
from unittest.mock import patch

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT
from elisa_latent_equilibrium import ActorCritic, DenseGLE, MultilayerGLE
from elisa_latent_equilibrium._reward._native_actor import NativeActor

TIMING = dict(dt=0.125, tau_m=0.125, tau_r=0.125)
CHOICE = [(0.0,), (0.0,), (1.0,)]
WAIT = [(0.0,), (0.0,), (0.0,)]


class ActorCriticChecks:
    def learner(self, **options):
        model = MultilayerGLE([DenseGLE(1, 1, 1, [1.0]), DenseGLE(1, 1, 1, [2.0])], device=self.device)
        agent = ActorCritic(model, 2, **TIMING, gamma=0.8, actor_learning_rate=0.5,
                            critic_learning_rate=0.25, block=self.block, **options)
        return model, agent

    def test_delayed_reward_credits_the_earlier_choice_only_with_its_trace(self):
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

    def test_terminal_and_truncated_episodes_clear_both_traces(self):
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

    def test_truncation_bootstraps_from_final_activity(self):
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

    def test_environments_keep_separate_traces_and_use_the_policy_at_selection(self):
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

    def test_next_action_reuses_activity_and_rejects_a_duplicate_observation(self):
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

    def test_fused_native_transitions_match_the_python_reference(self):
        def make():
            return ActorCritic(MultilayerGLE.from_widths(1, (1, 4, 2), seed=47), 3, dt=0.125,
                               tau_m=0.625, tau_r=0.25, gamma=0.9, actor_learning_rate=0.07,
                               critic_learning_rate=0.03, lambda_actor=0.7, lambda_critic=0.8,
                               environments=2, seed=95)

        native = make()
        self.assertIsNotNone(native._native)
        with patch.object(NativeActor, "built", return_value=None):
            reference = make()
        for _ in range(4):
            for environment in (0, 1, 0, 1):
                first = [agent.select_action(CHOICE, available_actions=(2, 0), environment=environment)
                         for agent in (native, reference)]
                self.assertEqual(first[0].action, first[1].action)
                for given, expected in zip(first[0].probabilities, first[1].probabilities):
                    self.assertAlmostEqual(given, expected, places=13)
                for agent in (native, reference):
                    agent.report_reward(0.2, WAIT, environment=environment)
                    agent.select_action(available_actions=(1,), environment=environment)
                errors = [agent.report_reward(-0.4, CHOICE, truncated=True, environment=environment)
                          for agent in (native, reference)]
                self.assertAlmostEqual(*errors, places=13)
        for actual, expected in zip(native.critic_weights, reference.critic_weights):
            self.assertAlmostEqual(actual, expected, places=13)
        for actual_row, expected_row in zip(native.actor_weights, reference.actor_weights):
            for actual, expected in zip(actual_row, expected_row):
                self.assertAlmostEqual(actual, expected, places=13)

    def test_fused_actor_observes_replaced_weights_and_validates_edited_timings(self):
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
        with self.assertRaisesRegex(ValueError, "state and observation"):
            agent.report_reward(1.0, CHOICE)
        self.assertEqual(model.state_dict()["steps"], state["steps"])
        hidden.tau_m[0] = 0.125
        agent.report_reward(1.0, terminated=True)


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class TestActorCriticBlocks(ActorCriticChecks, unittest.TestCase):
    device = BLOCK_DEVICE
    block = 2


class SharedActionEffectPolicy(unittest.TestCase):
    def test_reward_uses_the_effects_recorded_before_the_forced_action(self):
        effects = [-1.0, 1.0]

        def read_effects(hidden, actions):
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

    def test_cpu_layer_uses_effects_from_the_same_forward_as_the_critic(self):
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
