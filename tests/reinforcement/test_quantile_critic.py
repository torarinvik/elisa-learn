"""Learning how reward may turn out, and choosing by the outcomes that count."""

from __future__ import annotations

from array import array
import pickle
from random import Random
from typing import Any
import unittest

from elisa_learn import MultilayerGLE, QuantileCritic


def network(*widths: int, batch: int = 16, seed: int = 1, **options: Any) -> MultilayerGLE:
    return MultilayerGLE.from_widths(batch, widths, seed=seed, **options)


class Gamble:
    """One action pays one for certain; the other pays three, or with one chance in five loses four."""

    @staticmethod
    def pay(action: int, generator: Random) -> float:
        return 1.0 if action == 0 else (3.0 if generator.random() < 0.8 else -4.0)

    def learn(self, **options: Any) -> tuple[QuantileCritic, float]:
        generator = Random(1)
        critic = QuantileCritic(network(1, 20), actions=2, optimizer="adam", slow_rate=0.1, knee=0.1, **options)
        ones = array("f", [1.0]) * 16
        for _ in range(1500):
            taken = array("I", (generator.randrange(2) for _ in range(16)))
            rewards = array("f", (self.pay(action, generator) for action in taken))
            loss = critic.learn(0.01, ones, taken, rewards, ones, ended=[True] * 16)
        return critic, loss


class OutcomeTests(unittest.TestCase):
    def test_how_careful_decides_what_to_do(self) -> None:
        critic, loss = Gamble().learn()
        safe, risky = critic.quantiles([1.0]).tolist()[0]
        self.assertAlmostEqual(sum(safe) / 10, 1.0, delta=0.1)
        self.assertLess(max(safe) - min(safe), 0.3)
        for place, value in enumerate(risky):
            if place not in (1, 2):
                self.assertAlmostEqual(value, -4.0 if place < 2 else 3.0, delta=0.6)
        self.assertAlmostEqual(critic.values([1.0])[0, 1], 1.6, delta=0.4)
        self.assertEqual(list(critic.choose([1.0])), [1])
        critic.outcomes = 0.0, 0.1
        self.assertEqual(list(critic.choose([1.0])), [0])
        self.assertAlmostEqual(critic.values([1.0])[0, 1], -4.0, delta=0.5)
        critic.outcomes = 0.5, 1.0
        self.assertEqual(list(critic.choose([1.0, 1.0])), [1, 1])
        self.assertGreater(loss, 0.0)

    def test_exploring_tries_everything(self) -> None:
        critic = QuantileCritic(network(1, 6), actions=3)
        self.assertEqual(set(critic.choose([1.0] * 200, explore=1.0)), {0, 1, 2})
        self.assertEqual(len(set(critic.choose([1.0] * 200))), 1)

    def test_batches_learn_what_calls_one_after_another_do(self) -> None:
        generator = Random(3)
        rows, inputs = 48, 2
        before, after = (array("f", (generator.gauss(0, 1) for _ in range(rows * inputs))) for _ in range(2))
        taken = array("I", (generator.randrange(3) for _ in range(rows)))
        rewards = array("f", (generator.gauss(0, 1) for _ in range(rows)))
        ended, elapsed = array("I", (generator.random() < 0.3 for _ in range(rows))), array("f", [1.0, 2.0]) * (rows // 2)
        options: dict[str, Any]
        for options in ({}, {"optimizer": "adam", "weight_decay": 0.01}):
            together, apart = (QuantileCritic(network(inputs, 5, 12), actions=3, slow_rate=0.2, **options) for _ in range(2))
            mean = together.learn(0.05, before, taken, rewards, after, ended=ended, elapsed=elapsed, batches=3)
            losses = [apart.learn(0.05, before[inputs * at:inputs * (at + 16)], taken[at:at + 16], rewards[at:at + 16],
                                  after[inputs * at:inputs * (at + 16)], ended=ended[at:at + 16], elapsed=elapsed[at:at + 16])
                      for at in range(0, rows, 16)]
            self.assertAlmostEqual(mean, sum(losses) / 3, places=12)
            self.assertEqual(together.trainer.network.state_dict(), apart.trainer.network.state_dict())
            self.assertEqual(together.quantiles(before).tolist(), apart.quantiles(before).tolist())
        with self.assertRaises(ValueError):
            together.learn(0.05, before, taken, rewards, after, batches=5)

    def test_a_critic_pickled_before_goes_on(self) -> None:
        """Its aims had names then, and the weights of its outcomes, which now follow from the range."""
        observations, further = array("f", [0.5, -1.0, 2.0]), dict(taken=[0, 1, 1], rewards=[1.0, 0.0, -2.0])
        critic = QuantileCritic(network(1, 6), actions=2, gamma=0.5, outcomes=(0.25, 0.75), slow_rate=0.25, knee=0.5,
                                optimizer="adam")
        critic.learn(0.05, observations, following=observations, **further)
        before = QuantileCritic.__new__(QuantileCritic)
        before.__setstate__({**pickle.loads(pickle.dumps(critic.__dict__)), "_outcomes": (0.25, 0.75), "_aims": {
            "actions": 2, "discount": 0.5, "knee": 0.5, "pace": 0.25, "weights": array("f", [0.0, 1.0, 0.0]), "threads": 1}})
        self.assertEqual(before.outcomes, (0.25, 0.75))
        for _ in range(2):
            self.assertEqual(*(each.learn(0.05, observations, following=observations, **further) for each in (before, critic)))
            self.assertEqual(*(each.choose(observations, explore=0.5) for each in (before, critic)))
        self.assertEqual(before.values(observations).tolist(), pickle.loads(pickle.dumps(before)).values(observations).tolist())

    def test_bad_arguments_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "quantiles"):
            QuantileCritic(network(1, 5), actions=2)
        with self.assertRaisesRegex(ValueError, "range"):
            QuantileCritic(network(1, 4), outcomes=(0.5, 0.5))
        for knee in (0.0, -1.0):
            with self.assertRaisesRegex(ValueError, "knee"):
                QuantileCritic(network(1, 4), actions=2, knee=knee)
        critic = QuantileCritic(network(1, 4), actions=2)
        for explore in (-0.1, 1.5, float("nan")):
            with self.assertRaisesRegex(ValueError, "explore"):
                critic.choose([1.0], explore=explore)
        with self.assertRaisesRegex(ValueError, "every row"):
            critic.learn(0.1, [1.0], [0], [1.0, 2.0], [1.0])
        with self.assertRaisesRegex(ValueError, "every row"):
            critic.learn(0.1, [1.0], [2], [1.0], [1.0])


class ChainTests(unittest.TestCase):
    """Three places in a row; the last step pays three or nothing, and gamma and time make it worth less before."""

    def transitions(self, generator: Random,
                    count: int = 48) -> tuple[array[float], array[int], array[float], array[float], dict[str, Any]]:
        observations, rewards, following, ended, elapsed = array("f"), array("f"), array("f"), [], []
        for _ in range(count):
            place = generator.randrange(3)
            observations.extend(float(place == other) for other in range(3))
            following.extend(float(min(2, place + 1) == other) for other in range(3))
            rewards.append(generator.choice((0.0, 3.0)) if place == 2 else 0.0)
            ended.append(place == 2)
            elapsed.append(2.0 if place == 0 else 1.0)
        return observations, array("I", [0] * count), rewards, following, dict(ended=ended, elapsed=elapsed)

    def test_what_may_come_later_spreads_back_to_now(self) -> None:
        generator = Random(2)
        critic = QuantileCritic(network(3, 8, batch=48), gamma=0.5, optimizer="adam", slow_rate=0.05, knee=0.1)
        for _ in range(3000):
            options: dict[str, Any]
            *transition, options = self.transitions(generator)
            critic.learn(0.01, *transition, **options)
        for place, most in enumerate((0.375, 1.5, 3.0)):
            low, *_, high = critic.quantiles([float(place == other) for other in range(3)]).tolist()[0][0]
            self.assertAlmostEqual(low, 0.0, delta=0.15 * most + 0.02)
            self.assertAlmostEqual(high, most, delta=0.15 * most + 0.02)

    def test_the_next_action_may_be_given(self) -> None:
        """What follows is judged by the action that was taken there, not by the best."""
        ones, found = array("f", [1.0]) * 16, []
        for then in (None, [0] * 16):
            critic = QuantileCritic(network(1, 8), actions=2, gamma=0.5, optimizer="adam", slow_rate=0.5, knee=0.1)
            generator = Random(3)
            for _ in range(1500):
                taken = array("I", (generator.randrange(2) for _ in range(16)))
                critic.learn(0.01, ones, taken, array("f", taken), ones, then=then)
            found.append(critic.values([1.0])[0, 1])
        # Taking the second action for ever is worth two, and taking it once, then the first for ever, one.
        self.assertAlmostEqual(found[0], 2.0, delta=0.1)
        self.assertAlmostEqual(found[1], 1.0, delta=0.1)


if __name__ == "__main__":
    unittest.main()
