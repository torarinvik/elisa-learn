"""Rewards that train the hidden layer an actor reads."""

from __future__ import annotations

from array import array
from math import exp, log, tanh
from random import Random
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import ActorCritic, DenseGLE, MultilayerGLE, _cpu_backend
from reinforcement.reference_actor import eligibility, policy

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics

TIMING: Dynamics = {"dt": 0.125, "tau_m": 0.75, "tau_r": 0.375}
IMMEDIATE = dict(dt=0.125, tau_m=0.125, tau_r=0.125)
CHOICE = [(1.0, 0.5)]
WAIT = [(0.0, 0.0)]


def learner(*, timing: dict[str, Any] = IMMEDIATE, heads: tuple[float, float, float, float] | None = None,
            hidden: DenseGLE | None = None, **options: object) -> tuple[DenseGLE, ActorCritic]:
    """A learner whose heads stay where `heads` puts them unless `options` give them learning rates."""
    layers = [hidden or DenseGLE(1, 2, 1, [0.5, -0.25], activation="tanh"), DenseGLE(1, 1, 1, [1.0])]
    model = MultilayerGLE(layers)
    settings = dict(gamma=1.0, actor_learning_rate=0.0, critic_learning_rate=0.0, hidden_learning_rate=0.01,
                    lambda_hidden=0.8)
    agent = ActorCritic(model, 2, **timing, **{**settings, **options})
    if heads is not None:
        policy(agent)[:] = array("d", heads)
    return model.layers[0], agent


class HiddenSensitivity(unittest.TestCase):
    INPUTS, NEURONS, ACTIONS = 2, 3, 3

    def log_probabilities(self, parameters: list[float], heads: list[float],
                          observations: list[list[tuple[float, ...]]],
                          choices: list[tuple[tuple[int, ...], int]]) -> list[float]:
        """Each chosen action's log probability, following the GLE equations in double precision."""
        inputs, neurons = self.INPUTS, self.NEURONS
        weights, bias = parameters[:inputs * neurons], parameters[inputs * neurons:]
        soma, found = [0.0] * neurons, []
        for observation, (available, action) in zip(observations, choices):
            rates = [0.0] * neurons
            for frame in observation:
                for neuron in range(neurons):
                    drive = bias[neuron] + sum(weights[neuron * inputs + position] * value
                                               for position, value in enumerate(frame))
                    slope = (drive - soma[neuron]) / TIMING["tau_m"]
                    rates[neuron] = tanh(soma[neuron] + TIMING["tau_r"] * slope)
                    soma[neuron] += TIMING["dt"] * slope
            scores = {option: sum(heads[option * (neurons + 1) + feature] * value
                                  for feature, value in enumerate((*rates, 1.0))) for option in available}
            found.append(scores[action] - log(sum(map(exp, scores.values()))))
        return found

    def test_eligibility_is_the_slope_of_the_chosen_actions_log_probability(self) -> None:
        generator = Random(31)
        weights = [generator.uniform(-1, 1) for _ in range(self.INPUTS * self.NEURONS)]
        bias = [generator.uniform(-1, 1) for _ in range(self.NEURONS)]
        heads = [generator.uniform(-2, 2) for _ in range(self.ACTIONS * (self.NEURONS + 1))]
        observations = [[tuple(generator.uniform(-1, 1) for _ in range(self.INPUTS)) for _ in range(steps)]
                        for steps in (4, 1, 3)]
        menus = ((0, 1, 2), (2, 0), (1,))
        hidden = DenseGLE(1, self.INPUTS, self.NEURONS, weights, bias=bias, activation="tanh")
        model = MultilayerGLE([hidden, DenseGLE(1, self.NEURONS, 1, [1.0] * self.NEURONS)])
        agent = ActorCritic(model, self.ACTIONS, **TIMING, gamma=0.8, actor_learning_rate=0.0,
                            critic_learning_rate=0.0, hidden_learning_rate=0.1, lambda_hidden=0.5, seed=5)
        policy(agent)[:] = array("d", heads)
        choices = []
        for position, menu in enumerate(menus):
            first = observations[0] if position == 0 else None
            choices.append((menu, agent.select_action(first, available_actions=menu).action))
            if position + 1 < len(menus):
                self.assertEqual(agent.report_reward(0.0, observations[position + 1]), 0.0)

        parameters, nudge = [*weights, *bias], 1e-5
        for position, recorded in enumerate(eligibility(agent)):
            ends = []
            for sign in (1, -1):
                nudged = list(parameters)
                nudged[position] += sign * nudge
                ends.append(self.log_probabilities(nudged, heads, observations, choices))
            slopes = [(up - down) / (2 * nudge) for up, down in zip(*ends)]
            self.assertEqual(slopes[2], 0.0)
            self.assertAlmostEqual(recorded, 0.4 * (0.4 * slopes[0] + slopes[1]) + slopes[2], places=5)
        self.assertGreater(max(map(abs, eligibility(agent))), 0.01)


# What the CPU's kernels read of a layer.
PARTS = ("weights", "bias", "soma", "error_state", "rates", "errors", "feedback", "velocity", "second_moment", "plasticity")


class HiddenReward(unittest.TestCase):
    def test_native_credit_rejects_ragged_weights_before_decay_or_update(self) -> None:
        model = MultilayerGLE.from_widths(1, (2, 2, 1), seed=3)
        layers = [{name: getattr(layer, name) for name in (*PARTS, "eta_scale")} for layer in model.layers]
        # Seven traces match the parameter count but five weights cannot
        # form two complete neuron rows.
        weights = array("f", [1.0] * 5)
        traces = array("f", [1.0] * 7)
        ragged = [dict(layers[0], weights=weights), *layers[1:]]
        potentials = [array("f", bytes(4 * 3)) for _ in range(2)]
        hidden = {"membrane": potentials[0], "prospective": potentials[1], "eligibility": traces, "top": 0, "rate": 0.1,
                  "limit": 0.0, "gamma": 0.99, "trace_decay": 0.0}
        before = (weights[:], traces[:], list(layers[0]["bias"]))
        self.assertFalse(_cpu_backend().learn_hidden_from_error(ragged, [], hidden, 1.0, 1.0, False))
        self.assertEqual((weights, traces, list(layers[0]["bias"])), before)

    def test_a_late_reward_reaches_the_earlier_choice_through_forced_waits(self) -> None:
        for reward, change in ((2.0, 0.0064), (-2.0, -0.0064)):
            with self.subTest(reward=reward):
                hidden, agent = learner()
                agent.select_action(CHOICE)
                eligibility(agent)[0] = 0.5
                for _ in range(2):
                    self.assertEqual(agent.report_reward(0.0, WAIT), 0.0)
                    agent.select_action(available_actions=(0,))
                self.assertAlmostEqual(eligibility(agent)[0], 0.32)
                agent.report_reward(reward, terminated=True)
                self.assertAlmostEqual(hidden.weights[0], 0.5 + change, places=6)
                self.assertEqual(hidden.weights[1], -0.25)

    def test_without_it_the_learner_and_its_hidden_layer_stay_as_they_were(self) -> None:
        def play(**options: Any) -> tuple[Any, ...]:
            model = MultilayerGLE.from_widths(1, (2, 4, 2), seed=3)
            agent = ActorCritic(model, 2, **TIMING, actor_learning_rate=0.2, critic_learning_rate=0.1,
                                lambda_actor=0.9, lambda_critic=0.9, seed=8, **options)
            before = model.state_dict()["layers"]
            for episode in range(5):
                action = agent.select_action(CHOICE).action
                agent.report_reward(0.0, WAIT)
                agent.select_action()
                agent.report_reward(1.0 if action else -1.0, terminated=True)
            return agent.actor_weights, agent.critic_weights, before, model.state_dict()["layers"]

        usual = play()
        self.assertEqual(play(hidden_learning_rate=0.0, lambda_hidden=0.9), usual)
        self.assertEqual(usual[2], usual[3])
        learned = play(hidden_learning_rate=0.1, lambda_hidden=0.9)
        self.assertNotEqual(learned[2][0]["weights"], learned[3][0]["weights"])
        self.assertEqual(learned[2][1], learned[3][1])

    def test_an_episode_ends_with_its_update_and_leaves_no_credit_behind(self) -> None:
        for ending in ("terminated", "truncated"):
            with self.subTest(ending=ending):
                hidden, agent = learner(heads=(1.0, 0.0, -1.0, 0.0), lambda_hidden=1.0)
                agent.select_action(CHOICE)
                before = tuple(hidden.weights)
                agent.report_reward(1.0, CHOICE, **{ending: True})
                changed = tuple(hidden.weights)
                self.assertNotEqual(changed, before)
                self.assertEqual(set(eligibility(agent)), {0.0})
                agent.select_action(WAIT, available_actions=(0,))
                agent.report_reward(1.0, terminated=True)
                self.assertEqual(tuple(hidden.weights), changed)

    def test_the_first_reward_moves_only_the_heads(self) -> None:
        hidden, agent = learner(actor_learning_rate=0.5)
        before = tuple(hidden.weights)
        agent.select_action(CHOICE)
        agent.report_reward(1.0, terminated=True)
        self.assertEqual(tuple(hidden.weights), before)
        agent.select_action(CHOICE)
        agent.report_reward(1.0, terminated=True)
        self.assertNotEqual(tuple(hidden.weights), before)

    def test_environments_share_the_hidden_weights_and_keep_their_own_credit(self) -> None:
        hidden, agent = learner(heads=(1.0, 0.0, -1.0, 0.0), environments=2)
        agent.select_action(CHOICE, environment=0)
        kept = tuple(eligibility(agent))
        self.assertEqual(set(eligibility(agent, 1)), {0.0})
        agent.select_action(WAIT, environment=1)
        agent.report_reward(1.0, terminated=True, environment=1)
        self.assertEqual(tuple(eligibility(agent)), kept)
        agent.report_reward(1.0, terminated=True, environment=0)
        other = agent._models[1].layers[0]
        self.assertEqual(other.weights, hidden.weights)
        self.assertEqual(other.bias, hidden.bias)

    def test_a_frozen_layer_stays_frozen(self) -> None:
        layer = DenseGLE(1, 2, 1, [0.5, -0.25], activation="tanh", eta_scale=0.0)
        hidden, agent = learner(heads=(1.0, 0.0, -1.0, 0.0), hidden=layer)
        before = tuple(hidden.weights), tuple(hidden.bias)
        agent.select_action(CHOICE)
        agent.report_reward(1.0, terminated=True)
        self.assertEqual((tuple(hidden.weights), tuple(hidden.bias)), before)

    def test_networks_it_cannot_credit_are_refused(self) -> None:
        own_times = DenseGLE(1, 2, 1, [0.5, -0.25], tau_m=(0.5,))
        with self.assertRaisesRegex(ValueError, "hidden_learning_rate"):
            learner(hidden=own_times)
        with self.assertRaisesRegex(ValueError, "hidden_learning_rate"):
            learner(action_features=lambda hidden, available: [(1.0,)] * len(available), action_feature_width=1)
        with self.assertRaisesRegex(ValueError, "hidden_update_limit"):
            learner(hidden_update_limit=-1.0)
        with self.assertRaisesRegex(ValueError, "hidden_learning_rate"):
            learner(hidden_learning_rate=-0.1)
        with self.assertRaisesRegex(ValueError, "lambda_hidden"):
            learner(lambda_hidden=1.5)


if __name__ == "__main__":
    unittest.main()
