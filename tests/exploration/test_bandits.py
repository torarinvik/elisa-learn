"""Choosing among options by how they turn out."""

from __future__ import annotations

import sys
import unittest
from array import array
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
from pickle import dumps, loads
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from threading import Barrier
from typing import TYPE_CHECKING, Any

from elisa_learn import ActorCritic, Critic, MultilayerGLE
from elisa_learn.exploration import (
    UCB,
    Bandit,
    HorizonChooser,
    LinearBandit,
    ThompsonSampling,
    Tuner,
)

from .reference_bandits import Reference

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


def picking(draw: float) -> Callable[[list[int]], int]:
    """A choice among options by a number from 0 to 1."""
    def pick(options: list[int]) -> int:
        return options[int(draw * len(options))]

    return pick


def play(bandit: ThompsonSampling | UCB, means: Callable[[int], Sequence[float]] | Sequence[float], rounds: int,
         seed: int = 1, noise: float = 0.3) -> list[int]:
    generator, chosen = Random(seed), []
    for step in range(rounds):
        arm = bandit.choose()
        chosen.append(arm)
        now = means(step) if callable(means) else means
        bandit.learn(arm, now[arm] + generator.gauss(0, noise))
    return chosen


@unittest.skipIf(sys.version_info < (3, 12), "older versions of sum() round differently")
class ReferenceTests(unittest.TestCase):
    """Interactive bandits make the choices the rules in Python make, bit for bit."""

    def test_choices_and_averages_are_those_of_the_rules(self) -> None:
        for seed in range(60):
            rng = Random(seed)
            arms, features = rng.choice((1, 2, 5, 17)), rng.randint(1, 4)
            kind = ("ucb", "thompson", "linear")[seed % 3]
            settings: dict[str, Any] = {"discount": rng.choice((1.0, 0.9)), "cost_limit": rng.choice((None, 0.4, -0.1)),
                        "seed": rng.choice((seed, 2**64 - 1, 2**80))}
            if kind == "thompson":
                policy = ThompsonSampling(arms, **settings)
            else:
                settings["confidence"] = rng.random()
                policy = UCB(arms, **settings) if kind == "ucb" else LinearBandit(
                    arms, features, noise=0.3, prior=2.0, drift=0.01, **settings)
                if kind == "linear":
                    settings.update(features=features, noise=0.3, prior=2.0, drift=0.01)
            reference = Reference(kind, arms, **settings)
            for _ in range(80):
                context = [rng.uniform(-1, 1) for _ in range(features)] if kind == "linear" else []
                allowed = rng.sample(range(arms), rng.randint(1, arms)) if rng.random() < 0.3 else None
                arm = policy.choose(context, available=allowed)
                self.assertEqual(arm, reference.choose(context, allowed), (seed, kind))
                reward, cost = rng.gauss(arm, 1), rng.random()
                policy.learn(arm, reward, cost=cost, context=context)
                reference.learn(arm, reward, cost=cost, context=context)
            self.assertEqual(policy.counts, reference.counts)
            self.assertEqual(policy._part(1).tolist(), reference.sums)
            self.assertEqual(policy._part(2).tolist(), reference.squares)
            self.assertEqual(policy._part(3).tolist(), reference.costs)


class BanditTests(unittest.TestCase):
    KINDS = UCB, ThompsonSampling

    def test_batches_match_interactive_policies(self) -> None:
        arms, steps = 5, 120
        rng = Random(71)
        rewards = array("d", (rng.random() for _ in range(arms * steps)))
        costs = array("d", (rng.random() for _ in rewards))
        draws = array("d", (rng.random() for _ in range(steps)))
        samples = array("d", (rng.gauss(0, 1) for _ in rewards))
        available = bytes(index % 3 != 0 for index in range(len(rewards)))
        for kind in self.KINDS:
            for limit in (None, 0.4, -0.1):
                with self.subTest(kind=kind, limit=limit):
                    policy = kind(arms, discount=0.98, cost_limit=limit)
                    reference = Reference("ucb" if kind is UCB else "thompson", arms, discount=0.98, cost_limit=limit)
                    expected = []
                    for step, draw in enumerate(draws):
                        start = step * arms
                        allowed = [arm for arm in range(arms) if available[start + arm]]
                        reference.normal = iter([samples[start + arm] for arm in reference.affordable(allowed)]).__next__
                        reference.pick = picking(draw)
                        arm = reference.choose(allowed=allowed)
                        expected.append(arm)
                        reference.learn(arm, rewards[start + arm], cost=costs[start + arm])
                    actual = array("I", [0]) * steps
                    for first, stop in ((0, 43), (43, steps)):
                        rows = slice(first * arms, stop * arms)
                        extra = dict(samples=samples[rows]) if kind is ThompsonSampling else {}
                        policy.run_into(rewards[rows], draws[first:stop], memoryview(actual)[first:stop],
                                        costs=costs[rows], available=available[rows], **extra)
                    self.assertEqual(list(actual), expected)
                    known = reference.counts, reference.sums, reference.squares, reference.costs
                    for part, expected in enumerate(known):
                        for left, right in zip(policy._part(part), expected, strict=True):
                            self.assertAlmostEqual(left, right, places=12)

    def test_batch_tracks_contextual_means_covariances_and_drift(self) -> None:
        arms, width, steps = 4, 3, 128
        rng = Random(48)
        rows = array("d", (rng.uniform(-1, 1) for _ in range(steps * width)))
        rewards = array("d", (rng.random() for _ in range(arms * steps)))
        costs = array("d", (rng.random() for _ in rewards))
        mask = bytes(index % 5 != 0 for index in range(len(rewards)))
        draws = array("d", (rng.random() for _ in range(steps)))
        for drift, limit in ((0.0, None), (0.03, 0.35), (0.05, -0.1)):
            with self.subTest(drift=drift, limit=limit):
                settings: dict[str, Any] = dict(noise=0.3, confidence=1.2, discount=0.97, cost_limit=limit, drift=drift)
                native = LinearBandit(arms, width, **settings)
                reference = Reference("linear", arms, features=width, **settings)
                expected = []
                for step, draw in enumerate(draws):
                    row = rows[step * width:(step + 1) * width]
                    reference.pick = picking(draw)
                    allowed = [arm for arm in range(arms) if mask[step * arms + arm]]
                    arm = reference.choose(row, allowed)
                    expected.append(arm)
                    index = step * arms + arm
                    reference.learn(arm, rewards[index], cost=costs[index], context=row)
                actual = array("I", [0]) * steps
                for start, end in ((0, 50), (50, steps)):
                    batch = slice(start * arms, end * arms)
                    native.run_into(rewards[batch], draws[start:end], memoryview(actual)[start:end],
                                    contexts=rows[start * width:end * width], costs=costs[batch],
                                    available=mask[batch])
                self.assertEqual(list(actual), expected)
                self.assertEqual(native.counts, reference.counts)
                for arm, right in enumerate(reference.lines):
                    for left, key in zip(native._line(arm), ("mean", "covariance"), strict=True):
                        for value, target in zip(left, right[key], strict=True):
                            self.assertAlmostEqual(value, target, places=12)

    def test_prepared_contextual_batches_share_interactive_beliefs(self) -> None:
        policy = LinearBandit(2, 1)
        choices = array("I", [9])
        contexts = array("d", [1.0])
        rewards = array("d", [2.0, 4.0])
        play_batch = policy.prepare_batch(rewards, array("d", [0.0]), choices, contexts=contexts)
        with self.assertRaises(BufferError):
            contexts.append(0.0)
        play_batch()
        self.assertEqual(choices[0], 0)
        self.assertAlmostEqual(policy._line(0)[0][0], 1.0)
        contexts[0] = -1.0
        play_batch()
        self.assertEqual(choices[0], 1)
        self.assertAlmostEqual(policy._line(1)[0][0], -2.0)
        self.assertEqual(policy.choose([1.0]), 0)
        policy.learn(1, 10.0, context=[1.0])
        contexts[0] = 1.0
        play_batch()
        self.assertEqual(choices[0], 1)
        self.assertEqual(policy.counts, [1, 3])
        del play_batch
        contexts.append(2.0)

    def test_batch_rejects_bad_context_before_updates(self) -> None:
        policy = LinearBandit(2, 2)
        for rows in ([1.0], [1.0, float("nan")]):
            with self.assertRaises(ValueError):
                policy.run_into([1.0, 2.0], [0.0], array("I", [0]), contexts=rows)
            self.assertEqual(policy.counts, [0, 0])

    def test_prepared_invalid_final_context_preserves_feedback_and_choices(self) -> None:
        policy = LinearBandit(2, 1, drift=.1, discount=.9)
        policy.learn(0, 3., cost=2., context=[1.])
        rows = array("d", [1., -1.])
        choices = array("I", [9, 9])
        run = policy.prepare_batch(array("d", [1., 2., 3., 4.]), array("d", [.2, .4]),
                                   choices, contexts=rows)

        def state() -> tuple[list[float], array[float]]:
            return policy.counts, policy._cells

        original = deepcopy(state())
        rows[1] = float("nan")
        with self.assertRaises(ValueError):
            run()
        self.assertEqual(state(), original)
        self.assertEqual(list(choices), [9, 9])
        rows[1] = -1.
        run()
        self.assertTrue(all(arm < 2 for arm in choices))
        self.assertAlmostEqual(sum(policy.counts), .9 ** 2 + .9 + 1.)

    def test_prepared_buffers_replay_and_release(self) -> None:
        for kind in self.KINDS:
            with self.subTest(kind=kind):
                policy = kind(2)
                rewards = array("d", [1, 2])
                draws = array("d", [0.75])
                samples = array("d", [0, 0])
                choices = array("I", [9])
                available = bytearray([1, 1])
                costs = array("d", [1, 3])
                extra = dict(samples=samples) if kind is ThompsonSampling else {}
                play_batch = policy.prepare_batch(rewards, draws, choices, costs=costs,
                                                  available=available, **extra)
                for buffer in (rewards, draws, available, costs, choices, *extra.values()):
                    with self.assertRaises(BufferError):
                        buffer.append(0)
                play_batch()
                self.assertEqual(choices[0], 1)
                counts = policy.counts
                self.assertIsInstance(counts, list)
                self.assertEqual(counts, [0, 1])
                counts[1] = 2
                rewards[0] = 4
                available[1] = 0
                play_batch()
                self.assertIs(policy.counts, counts)
                self.assertEqual(counts, [1, 2])
                self.assertEqual(policy.mean(0), 4.0)
                self.assertEqual(choices[0], 0)
                draws[0] = 1.0
                with self.assertRaises(ValueError):
                    play_batch()
                self.assertEqual(counts, [1, 2])
                del play_batch
                for buffer in (rewards, draws, available, costs, choices, *extra.values()):
                    buffer.append(0)

    def test_prepared_alias_and_output_validation(self) -> None:
        policy = UCB(2)
        rewards = array("d", [1, 2])
        draws = array("d", [0.0])
        with self.assertRaises(ValueError):
            policy.prepare_batch(rewards, draws, memoryview(bytes(4)).cast("I"))
        alias = memoryview(rewards).cast("B").cast("I")[:1]
        with self.assertRaisesRegex(ValueError, "shares memory"):
            policy.prepare_batch(rewards, draws, alias)()
        self.assertEqual(policy.counts, [0, 0])

    def test_batch_validates_before_learning(self) -> None:
        policy = UCB(2)
        choices = array("I", [9, 9])
        for draws, mask in (([0.0, 1.0], b""), ([0.0, 0.0], bytes([1, 1, 0, 0]))):
            with self.assertRaises(ValueError):
                policy.run_into([1.0] * 4, draws, choices, available=mask)
            self.assertEqual(policy.counts, [0, 0])
            self.assertEqual(list(choices), [9, 9])
        policy.run_into([1.0] * 4, [0.7, 0.0], choices)
        self.assertEqual(list(choices), [1, 0])

    def test_batch_output_must_not_overlap_inputs(self) -> None:
        rewards = array("d", [1, 2, 3, 4])
        choices = memoryview(rewards).cast("B").cast("I")[:2]
        policy = UCB(2)
        with self.assertRaisesRegex(ValueError, "shares memory"):
            policy.run_into(rewards, [0.0, 0.0], choices)
        self.assertEqual(rewards.tolist(), [1, 2, 3, 4])
        self.assertEqual(policy.counts, [0, 0])

    def test_batch_continues_interactive_feedback(self) -> None:
        policy = ThompsonSampling(2)
        policy.learn(1, 2.0)
        choices = array("I", [0])
        policy.run_into([1.0, 2.0], [0.0], choices, samples=[0.0, 0.0])
        self.assertEqual(choices[0], 0)
        self.assertEqual(policy.best(), 1)
        policy.learn(0, 7.0)
        self.assertEqual(policy.mean(0), 4.0)
        self.assertEqual(policy.best(), 0)

    def test_the_best_option_wins(self) -> None:
        for kind in self.KINDS:
            with self.subTest(kind=kind.__name__):
                for scale in (1.0, 100.0):
                    bandit = kind(4)
                    chosen = play(bandit, [0.1 * scale, 0.5 * scale, 0.2 * scale, 0.3 * scale], 600,
                                  noise=0.2 * scale)
                    self.assertGreater(chosen[300:].count(1), 220)
                    self.assertEqual(bandit.best(), 1)

    def test_forgetting_follows_options_that_change(self) -> None:
        for kind in self.KINDS:
            with self.subTest(kind=kind.__name__):
                def means(step: int) -> list[float]:
                    return [1.0, 0.0] if step < 300 else [0.0, 1.0]

                found = {discount: sum(play(kind(2, discount=discount, seed=seed), means, 340, seed)[300:].count(1)
                                       for seed in range(20)) for discount in (1.0, 0.95)}
                self.assertGreater(found[0.95], 500)
                self.assertGreater(found[0.95], found[1.0])

    def test_costs_stay_within_their_limit(self) -> None:
        generator, bandit = Random(2), UCB(3, cost_limit=1.0)
        spent = []
        for _ in range(500):
            arm = bandit.choose()
            spent.append([0.2, 0.8, 3.0][arm] + generator.gauss(0, 0.1))
            bandit.learn(arm, [0.1, 0.5, 2.0][arm] + generator.gauss(0, 0.1), cost=spent[-1])
        self.assertLess(sum(spent[100:]) / 400, 1.0)
        self.assertGreater(bandit.counts[1], 350)
        broke = UCB(2, cost_limit=0.1)
        for arm, cost in ((0, 5.0), (1, 3.0)) * 20:
            broke.learn(arm, 1.0, cost=cost)
        self.assertEqual(broke.choose(), 1)

    def test_only_available_options_are_chosen(self) -> None:
        bandit = UCB(3)
        play(bandit, [0.0, 1.0, 0.0], 50)
        self.assertEqual(bandit.choose(available=[2]), 2)
        with self.assertRaises(ValueError):
            bandit.choose(available=[])
        with self.assertRaises(ValueError):
            UCB(0)


class LinearTests(unittest.TestCase):
    def test_bad_context_preserves_statistics_before_discount(self) -> None:
        policy = LinearBandit(2, 2, discount=0.5, drift=0.25)
        policy.learn(0, 5, context=[1, 0])
        with self.assertRaisesRegex(ValueError, "features"):
            policy.learn(1, 2, context=[1])
        self.assertEqual(policy.counts, [1, 0])
        self.assertEqual(policy.mean(0), 5)
        with self.assertRaisesRegex(ValueError, "features"):
            policy.choose([1])

    def test_the_context_decides(self) -> None:
        generator, bandit = Random(3), LinearBandit(2, 2, noise=0.1)
        right = 0
        for step in range(300):
            context = [1.0, generator.choice((-1.0, 1.0))]
            arm = bandit.choose(context)
            reward = context[1] if arm else -context[1]
            right += step >= 100 and reward > 0
            bandit.learn(arm, reward + generator.gauss(0, 0.3), context=context)
        self.assertGreater(right, 190)
        with self.assertRaisesRegex(ValueError, "features"):
            bandit.learn(0, 1.0, context=[1.0])

    def test_doubt_grows_where_things_drift(self) -> None:
        generator, late = Random(4), []
        for drift in (0.0, 0.01):
            bandit, right = LinearBandit(2, 1, noise=0.1, drift=drift), 0
            for step in range(600):
                arm = bandit.choose([1.0])
                good = int(step >= 400)
                right += step >= 500 and arm == good
                bandit.learn(arm, float(arm == good) + generator.gauss(0, 0.2), context=[1.0])
            late.append(right)
        self.assertGreater(late[1], 90)


class TunerTests(unittest.TestCase):
    def test_feedback_follows_original_policy_out_of_order(self) -> None:
        first, second = UCB(2), ThompsonSampling(2)
        tuner = Tuner({"left": 0, "right": 1}, first)
        old = tuner.decide()
        tuner.bandit = second
        new = tuner.decide()
        new.report(4)
        old.report(9, cost=3)
        self.assertEqual(first.mean(old.settings), 9)
        self.assertEqual(second.mean(new.settings), 4)
        with self.assertRaisesRegex(RuntimeError, "already"):
            old.report(2)
        self.assertEqual(sum(first.counts), 1)

    def test_copies_share_one_feedback_opportunity(self) -> None:
        policy = UCB(1)
        decision = Tuner({"only": 1}, policy).decide()
        other = copy(decision)
        other.report(6)
        with self.assertRaisesRegex(RuntimeError, "already"):
            decision.report(9)
        self.assertEqual(policy.counts, [1])
        self.assertEqual(policy.mean(0), 6)

    def test_failed_learning_cannot_repeat_a_partial_update(self) -> None:
        class FailingPolicy(UCB):
            def learn(self, *args: Any, **kwargs: Any) -> None:
                super().learn(*args, **kwargs)
                raise ValueError("after update")

        policy = FailingPolicy(1)
        decision = Tuner({"only": 1}, policy).decide()
        with self.assertRaisesRegex(ValueError, "after update"):
            decision.report(6)
        with self.assertRaisesRegex(RuntimeError, "already"):
            decision.report(9)
        self.assertEqual(policy.counts, [1])

    def test_restored_choice_credits_only_the_restored_policy(self) -> None:
        tuner = Tuner({"only": 1}, UCB(1))
        tuner.choose()
        for restored in (deepcopy(tuner), loads(dumps(tuner))):
            restored.report(3)
            self.assertEqual(restored.bandit.counts, [1])
            self.assertEqual(tuner.bandit.counts, [0])
        tuner.report(7)
        self.assertEqual(tuner.bandit.mean(0), 7)

    def test_concurrent_reports_credit_one_reward(self) -> None:
        policy = UCB(1)
        decision = Tuner({"only": 1}, policy).decide()
        start = Barrier(2, timeout=5)

        def report(score: int) -> int:
            start.wait()
            try:
                decision.report(score)
            except RuntimeError as error:
                self.assertIn("already", str(error))
                return 0
            return score

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(report, (3, 7)))
        self.assertEqual(results.count(0), 1)
        self.assertEqual(policy.counts, [1])
        self.assertEqual(policy.mean(0), sum(results))

    def test_latest_choice_keeps_numeric_context_and_policy(self) -> None:
        original = LinearBandit(1, 2)
        tuner = Tuner({"only": 1}, original)
        context = [1, 0]
        tuner.choose(context)
        context[:] = [0, 1]
        tuner.bandit = UCB(1)
        tuner.report(6)
        self.assertEqual(original.mean(0), 6)
        self.assertAlmostEqual(original._line(0)[0][0], 3)
        self.assertEqual(original._line(0)[0][1], 0)
        self.assertEqual(tuner.bandit.counts, [0])
        with self.assertRaisesRegex(RuntimeError, "choose"):
            tuner.report(6)

    def test_it_settles_on_what_works(self) -> None:
        tuner, generator = Tuner({"slow": dict(eta=0.01), "fast": dict(eta=0.1)}, UCB(2)), Random(5)
        for _ in range(100):
            name, settings = tuner.choose()
            tuner.report(settings["eta"] * 10 + generator.gauss(0, 0.2))
        self.assertEqual((tuner.best, name), ("fast", "fast"))
        with self.assertRaisesRegex(RuntimeError, "choose"):
            Tuner({"a": 1}).report(1.0)
        with self.assertRaisesRegex(ValueError, "arm"):
            Tuner({"a": 1}, UCB(2))


class HorizonTests(unittest.TestCase):
    def learner(self) -> ActorCritic:
        return ActorCritic(MultilayerGLE.from_widths(1, [2, 4, 1]), 2, dt=0.1, tau_m=0.1, tau_r=0.1,
                           actor_learning_rate=0.1, critic_learning_rate=0.1, gamma=0.5,
                           critics={"far": Critic(0.99)})

    def test_a_bandit_is_copied(self) -> None:
        policy = UCB(2)
        policy.learn(1, 3.0)
        chooser = HorizonChooser(self.learner(), bandit=policy)
        self.assertEqual(chooser.begin(), chooser.names[0])
        with self.assertRaisesRegex(RuntimeError, "end"):
            chooser.begin()
        chooser.reward(7)
        self.assertEqual(chooser.end(), 7)
        self.assertEqual((chooser.returns, chooser.episodes), ({"reward": 7, "far": 3}, {"reward": 1, "far": 1}))
        self.assertEqual(policy.counts, [0, 1])

    def test_a_saved_chooser_goes_on_within_its_episode(self) -> None:
        chooser = HorizonChooser(self.learner(), gamma=0.5, seed=3)
        for _ in range(9):
            chooser.begin()
            chooser.reward(1.0)
            chooser.end()
        chooser.begin()
        chooser.reward(2.0)
        with TemporaryDirectory() as folder:
            path = Path(folder, "chooser")
            chooser.save(path)
            again = HorizonChooser.load(path, self.learner())
            with self.assertRaisesRegex(ValueError, "critics"):
                HorizonChooser.load(path, self.learner(), ["far"])
            path.write_bytes(path.read_bytes()[:-8])
            with self.assertRaisesRegex(ValueError, "damaged"):
                HorizonChooser.load(path, self.learner())
        for turn in range(40):
            for one in (chooser, again):
                one.reward(float(turn))
            self.assertEqual(chooser.end(), again.end())
            self.assertEqual(chooser.begin(), again.begin())
        self.assertEqual(chooser.returns, again.returns)

    def test_it_refuses_what_it_cannot_score(self) -> None:
        for settings in ({"gamma": 1.1}, {"gamma": float("nan")}, {"bandit": UCB(3)}, {"bandit": LinearBandit(2, 1)},
                         {"bandit": Bandit(2)}):
            with self.subTest(settings), self.assertRaises(ValueError):
                HorizonChooser(self.learner(), **settings)
        chooser = HorizonChooser(self.learner())
        with self.assertRaisesRegex(RuntimeError, "begin"):
            chooser.reward(1.0)
        chooser.begin()
        for reward, elapsed in ((float("inf"), 1.0), (1.0, -1.0)):
            with self.assertRaises(ValueError):
                chooser.reward(reward, elapsed=elapsed)
        self.assertEqual(chooser.end(), 0.0)

    def test_every_horizon_is_scored_by_the_same_return(self) -> None:
        chooser = HorizonChooser(self.learner(), gamma=0.9, bandit=UCB(2))
        counts = {"reward": 0, "far": 0}
        for _ in range(60):
            name = chooser.begin()
            counts[name] += 1
            self.assertEqual(chooser._learner.critic_mix[name], 1.0)
            self.assertEqual(sum(chooser._learner.critic_mix.values()), 1.0)
            chooser.reward(0.0)
            chooser.reward(1.0 if name == "far" else 0.2, elapsed=2.0)
            self.assertAlmostEqual(chooser.end(), 0.9 if name == "far" else 0.18)
        self.assertEqual(chooser.best, "far")
        self.assertGreater(counts["far"], counts["reward"])
        with self.assertRaisesRegex(RuntimeError, "begin"):
            chooser.end()
        with self.assertRaisesRegex(ValueError, "critics"):
            HorizonChooser(self.learner(), ["near"])


if __name__ == "__main__":
    unittest.main()
