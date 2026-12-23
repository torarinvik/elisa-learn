"""Several critics on one set of features, and transitions that take different amounts of time."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import ActorCritic, BatchActorCritic, Critic, DenseGLE, MultilayerGLE
from reinforcement.reference_actor import critic, critic_traces

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics

STEP: Dynamics = {"dt": 0.125, "tau_m": 0.125, "tau_r": 0.125}
HORIZONS = {"near": Critic(0.5), "far": Critic(0.99), "curious": Critic(0.9, 0.5, "surprise")}


def model(rows: int = 1) -> MultilayerGLE:
    return MultilayerGLE([DenseGLE(rows, 1, 1, [1.0]), DenseGLE(rows, 1, 1, [1.0])])


def learner(**options: dict[str, Critic] | float) -> ActorCritic:
    settings = dict(actor_learning_rate=0.1, critic_learning_rate=0.2, gamma=0.8, seed=1)
    return ActorCritic(model(), 2, **STEP, **{**settings, **options})


class SeveralCritics(unittest.TestCase):
    def test_critics_that_only_watch_change_nothing(self) -> None:
        def play(**options: Any) -> tuple[tuple[tuple[float, ...], ...], tuple[float, ...]]:
            agent = learner(lambda_critic=0.5, **options)
            for _ in range(4):
                agent.select_action([(1.0,)])
                agent.report_reward(0.5, [(0.5,)])
                agent.select_action()
                agent.report_reward(1.0, terminated=True)
            return agent.actor_weights, agent.critic_weights

        self.assertEqual(play(critics={"near": Critic(0.5), "far": Critic(0.99)}), play())

    def test_each_critic_learns_its_own_rewards_as_far_ahead_as_its_discount(self) -> None:
        agent = learner(critics=HORIZONS, actor_learning_rate=0.0)
        for _ in range(400):
            agent.select_action([(1.0,)])
            agent.report_reward(0.0, [(-1.0,)], streams={"surprise": 2.0})
            agent.select_action()
            agent.report_reward(1.0, terminated=True)
        agent.select_action([(1.0,)])
        values = agent.critic_values()
        for name, expected in {"reward": 0.8, "near": 0.5, "far": 0.99, "curious": 2.0}.items():
            self.assertAlmostEqual(values[name], expected, places=2)

    def test_the_policy_learns_from_the_weighted_errors(self) -> None:
        agent = learner(critics=HORIZONS)
        agent.select_action([(1.0,)])
        delta = agent.report_reward(1.0, terminated=True, streams={"surprise": 4.0})
        self.assertEqual(agent.critic_errors, {"reward": 1.0, "near": 1.0, "far": 1.0, "curious": 4.0})
        self.assertEqual(delta, 1.0 + 0.5 * 4.0)
        agent.set_critic_mix({"reward": 0.0, "near": 1.0, "curious": 0.0})
        self.assertEqual(agent.critic_mix, {"reward": 0.0, "near": 1.0, "far": 0.0, "curious": 0.0})
        agent.select_action([(0.0,)])
        delta = agent.report_reward(3.0, terminated=True)
        self.assertEqual(delta, agent.critic_errors["near"])

    def test_time_discounts_the_future_and_fades_the_traces(self) -> None:
        agent = learner(gamma=0.25, lambda_critic=1.0, actor_learning_rate=0.0, critic_learning_rate=0.0)
        critic(agent)[:] = array("d", [0.0, 8.0])
        agent.select_action([(1.0,)])
        self.assertEqual(agent.report_reward(1.0, [(1.0,)], elapsed=0.5), 1.0 + 0.5 * 8.0 - 8.0)
        self.assertEqual(list(critic_traces(agent)), [1.0, 1.0])
        agent.select_action()
        agent.report_reward(1.0, [(1.0,)], elapsed=0.5)
        self.assertEqual(list(critic_traces(agent)), [1.5, 1.5])

    def test_a_batch_keeps_the_same_critics(self) -> None:
        batch = BatchActorCritic(model(), 2, 2, **STEP, actor_learning_rate=0.1, critic_learning_rate=0.2,
                                 gamma=0.8, critics=HORIZONS)
        batch.start([[1.0, 1.0]])
        errors = batch.step([1.0, 0.0], [[1.0, 1.0]], [True, True], streams={"surprise": [0.0, 4.0]},
                            elapsed=[1.0, 2.0])
        self.assertEqual(errors.tolist()[0], 1.0)
        self.assertEqual(batch.critic_errors.tolist()[0], [1.0, 1.0, 1.0, 0.0])
        self.assertEqual(batch.critic_errors.tolist()[1][3], 4.0 - 0.0)
        batch.set_critic_mix({"curious": 0.0})
        self.assertEqual(batch.critic_mix["curious"], 0.0)

    def test_mistaken_critics_are_refused(self) -> None:
        options: dict[str, Any]
        for options, message in ((dict(critics={"reward": Critic(0.5)}), "own critic"),
                                 (dict(critics={"near": Critic(1.5)}), "gamma"),
                                 (dict(critics={"near": Critic(0.5, float("nan"))}), "weight")):
            with self.assertRaisesRegex(ValueError, message):
                learner(**options)
        agent = learner(critics=HORIZONS)
        with self.assertRaisesRegex(ValueError, "unknown critic"):
            agent.set_critic_mix({"middle": 1.0})
        agent.select_action([(1.0,)])
        for options, message in ((dict(streams={"novelty": 1.0}), "streams"), (dict(elapsed=-1.0), "elapsed"),
                                 (dict(streams={"surprise": float("inf")}), "finite")):
            with self.assertRaisesRegex(ValueError, message):
                agent.report_reward(1.0, terminated=True, **options)


if __name__ == "__main__":
    unittest.main()
