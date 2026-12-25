"""Learning how to act from whole rollouts."""

from __future__ import annotations

from array import array
from math import exp, log
import pickle
from random import Random
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import DenseGLE, MultilayerGLE, PolicyTrainer, PythonEnvironment
from elisa_learn._layers import _cpu_backend
from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT

if TYPE_CHECKING:
    from collections.abc import Callable

    from elisa_learn import EnvironmentTurn, PolicyReport
    from elisa_learn._types import Device, Dynamics

# Where a record counts whether only the trainer has run the network since the rollout began, as `rollout_layout.elisa` says.
ALONE = 8
INSTANT: Dynamics = {"dt": 0.1, "tau_m": 0.1, "tau_r": 0.1}
AIMS = dict(gamma=0.9, reach=0.8, entropy=0.1, guess=0.5, limit=0.0, even=False, continuing=False)


def network(environments: int, inputs: int, actions: int, hidden: int = 16, device: Device | None = None,
            seed: int = 1) -> MultilayerGLE:
    model = MultilayerGLE([DenseGLE.initialized(environments, inputs, hidden, activation="tanh", seed=seed),
                           DenseGLE.initialized(environments, hidden, actions + 1, seed=seed + 1)])
    return model if device is None else MultilayerGLE.from_state_dict(model.state_dict(), device=device)


class KernelTests(unittest.TestCase):
    def rollout(self, steps: int = 4, batch: int = 2, seed: int = 3, **changes: Any) -> dict[str, Any]:
        generator = Random(seed)
        size = steps * batch
        return dict(dict(rates=array("f", (generator.gauss(0, 1) for _ in range((size + batch) * 4))),
                         actions=array("I", (generator.randrange(3) for _ in range(size))),
                         rewards=array("f", (generator.gauss(0, 1) for _ in range(size))),
                         ended=array("I", [0] * size), elapsed=array("f"), batch=batch), **changes)

    def judge(self, rollout: dict[str, Any], **aims: Any) -> tuple[int, list[array[float]]]:
        size = len(rollout["rewards"])
        judged = [array("f", bytes(4 * size)) for _ in range(3)]
        return _cpu_backend().judge_rollout(rollout, dict(AIMS, **aims), *judged), judged

    def test_advantages_look_past_the_next_guess(self) -> None:
        rollout = self.rollout(steps=3, batch=1)
        guesses, rewards = rollout["rates"][3::4], rollout["rewards"]
        count, (advantages, returns, _) = self.judge(rollout)
        self.assertEqual(count, 3)
        later = 0.0
        for step in (2, 1, 0):
            later = rewards[step] + 0.9 * guesses[step + 1] - guesses[step] + 0.9 * 0.8 * later
            self.assertAlmostEqual(advantages[step], later, places=5)
            self.assertAlmostEqual(returns[step], later + guesses[step], places=5)

    def test_an_end_stops_credit_and_then_the_row_stops_counting(self) -> None:
        rollout = self.rollout(steps=3, batch=1, ended=array("I", [0, 1, 0]))
        guesses, rewards = rollout["rates"][3::4], rollout["rewards"]
        count, (advantages, _, counts) = self.judge(rollout)
        self.assertEqual((count, counts.tolist()), (2, [1.0, 1.0, 0.0]))
        self.assertAlmostEqual(advantages[1], rewards[1] - guesses[1], places=6)
        self.assertEqual(advantages[2], 0.0)
        count, (_, _, counts) = self.judge(rollout, continuing=True)
        self.assertEqual((count, counts.tolist()), (3, [1.0] * 3))

    def test_longer_steps_discount_more(self) -> None:
        rollout = self.rollout(steps=1, batch=1, elapsed=array("f", [3.0]))
        _, (advantages, _, _) = self.judge(rollout)
        guesses = rollout["rates"][3::4]
        self.assertAlmostEqual(advantages[0], rollout["rewards"][0] + 0.9 ** 3 * guesses[1] - guesses[0], places=6)

    def test_signals_are_the_slopes_of_the_policys_aims(self) -> None:
        for limit in (0.0, 0.3):
            rollout = self.rollout(ended=array("I", [0, 0, 0, 1, 0, 0, 0, 0]))
            aims: dict[str, Any] = dict(AIMS, limit=limit)
            _, judged = self.judge(rollout)
            chances = array("f", [-1.1] * 8)

            def value() -> float:
                total = 0.0
                for row in range(8):
                    *scores, guess = rollout["rates"][4 * row:4 * row + 4]
                    whole = sum(map(exp, scores))
                    likely = [exp(score) / whole for score in scores]
                    chance, advantage = likely[rollout["actions"][row]], judged[0][row]
                    if limit:
                        change = chance / exp(chances[row])
                        gain = min(change * advantage, min(max(change, 1 - limit), 1 + limit) * advantage)
                    else:
                        gain = advantage * log(chance)
                    entropy = -sum(share * log(share) for share in likely)
                    total += judged[2][row] * (gain + 0.1 * entropy - 0.25 * (judged[1][row] - guess) ** 2)
                return total * 2 / sum(judged[2])

            signals = array("f", bytes(4 * len(rollout["rates"])))
            self.assertTrue(_cpu_backend().teach_rollout(rollout, aims, *judged, chances, array("d", bytes(32)),
                                                         signals))
            for position, signal in enumerate(signals):
                before = rollout["rates"][position]
                rollout["rates"][position] = before + 1e-3
                up = value()
                rollout["rates"][position] = before - 1e-3
                down = value()
                rollout["rates"][position] = before
                self.assertAlmostEqual(signal, (up - down) / 2e-3, places=2)

    def test_advantages_share_one_scale(self) -> None:
        count, (advantages, _, counts) = self.judge(self.rollout(steps=20, ended=array("I", [0] * 20 + [1] + [0] * 19)),
                                                    even=True)
        kept = [value for value, counted in zip(advantages, counts) if counted]
        self.assertEqual(len(kept), count)
        self.assertAlmostEqual(sum(kept) / count, 0.0, places=5)
        self.assertAlmostEqual(sum(value * value for value in kept) / count, 1.0, places=3)

    def test_choices_follow_the_scores(self) -> None:
        rates = array("f", [0.0, log(3.0), 9.0] * 4000)
        actions, chances = array("I", [0] * 4000), array("f", bytes(16000))
        _cpu_backend().choose_actions(rates, 4000, 7, 1, actions, chances)
        self.assertAlmostEqual(sum(actions) / 4000, 0.75, delta=0.03)
        self.assertAlmostEqual(chances[actions.index(1)], log(0.75), places=5)

    def test_choice_rows_require_a_score_and_ignore_the_final_guess(self) -> None:
        actions = array("I", [9, 9])
        chances = array("f", [7, 7])
        for rates in ([1, 2], [1, 2, 3]):
            self.assertFalse(_cpu_backend().choose_actions(array("f", rates), 2, 7, 1, actions, chances))
            self.assertEqual(list(actions), [9, 9])
            self.assertEqual(list(chances), [7, 7])

        rates = array("f", [0, 100, 0, -100])
        self.assertTrue(_cpu_backend().choose_actions(rates, 2, 7, 1, actions, chances))
        self.assertEqual(list(actions), [0, 0])
        self.assertEqual(list(chances), [0, 0])

    def test_shapes_that_do_not_fit_are_refused(self) -> None:
        changes: dict[str, Any]
        for changes in (dict(actions=array("I", [3] * 8)), dict(ended=array("I", [0] * 7)), dict(batch=3)):
            count, _ = self.judge(dict(self.rollout(), **changes))
            self.assertEqual(count, 0)


class PolicyTests(unittest.TestCase):
    def play(self, device: Device | None = None, rounds: int = 40, **options: Any) -> tuple[float, PolicyReport]:
        """Choose the action whose input is lit; the reward comes only after an unlit wait."""
        environments, generator = 16, Random(2)
        model = network(environments, 3, 2, device=device)
        trainer = PolicyTrainer(model, **INSTANT, gamma=0.9, optimizer="adam", **options)
        scores = []
        for _ in range(rounds):
            lit = [generator.randrange(2) for _ in range(environments)]
            first = trainer.start([[float(k == 0), float(k == 1), 1.0] for k in lit])
            good = [float(action == k) for action, k in zip(first, lit)]
            trainer.step([0.0] * environments, [[0.0, 0.0, 0.0]] * environments)
            trainer.step(good, [[0.0] * 3] * environments, [True] * environments)
            scores.append(sum(good) / environments)
            self.assertEqual(trainer.steps, 2)
            report = trainer.learn(0.02, passes=3 if options.get("clip") else 1)
        self.assertLessEqual(report.entropy, log(2) + 1e-6)
        return sum(scores[-5:]) / 5, report

    def test_it_learns_what_pays_later(self) -> None:
        self.assertGreater(self.play()[0], 0.9)

    def test_a_limit_allows_several_passes(self) -> None:
        score, report = self.play(clip=0.2)
        self.assertGreater(score, 0.9)
        self.assertGreaterEqual(report.held, 0.0)

    @unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
    def test_a_gpu_learns_it_too(self) -> None:
        self.assertGreater(self.play(device=BLOCK_DEVICE)[0], 0.9)

    def test_membranes_carry_what_was_seen(self) -> None:
        """The cue shows once; only a network whose membranes linger can act on it a step later."""
        scores = []
        timings: tuple[Dynamics, ...] = (INSTANT, {"dt": 0.1, "tau_m": 0.4, "tau_r": 0.1})
        for timing in timings:
            generator, environments = Random(4), 32
            trainer = PolicyTrainer(network(environments, 2, 2), **timing, gamma=0.5, optimizer="adam")
            for _ in range(80):
                lit = [generator.randrange(2) for _ in range(environments)]
                trainer.start([[float(k == 0), float(k == 1)] for k in lit])
                action = trainer.step([0.0] * environments, [[0.0, 0.0]] * environments)
                good = [float(a == k) for a, k in zip(action, lit)]
                trainer.step(good, [[0.0, 0.0]] * environments, [True] * environments)
                trainer.learn(0.02)
            scores.append(sum(good) / environments)
        self.assertLess(scores[0], 0.8)
        self.assertGreater(scores[1], 0.9)

    def taught(self, timing: Dynamics, lengths: tuple[int, int, int, int] = (3, 20, 5, 5),
               between: Callable[..., Any] = lambda trainer: None, remembers: bool | None = None,
               **options: Any) -> list[float]:
        """The weights after rollouts of some lengths, where `between` may meddle before each learn()."""
        environments, generator = 4, Random(6)
        trainer = PolicyTrainer(network(environments, 3, 2), **timing, optimizer="adam", **options)

        def seen() -> array[float]:
            return array("f", (generator.gauss(0, 1) for _ in range(3 * environments)))

        for length in lengths:
            trainer.start(seen())
            for _ in range(length):
                trainer.step([generator.gauss(0, 1) for _ in range(environments)], seen(),
                             [generator.random() < 0.1 for _ in range(environments)])
            self.assertEqual(trainer.steps, length)
            between(trainer)
            passes, ran = 2 if options.get("clip") else 1, trainer.network._steps
            trainer.learn(0.02, passes=passes)
            if remembers is not None:
                # The network runs the rollout again for each pass that cannot go by what acting found.
                self.assertEqual(trainer.network._steps - ran, (passes - remembers) * (length + 1))
        return [value for layer in trainer.network.layers for part in (layer.weights, layer.bias) for value in part]

    def test_what_acting_found_need_not_be_found_again(self) -> None:
        def forget(trainer: PolicyTrainer) -> None:
            trainer._record[0][ALONE] = 0

        timings: tuple[Dynamics, ...] = (INSTANT, {"dt": 0.1, "tau_m": 0.4, "tau_r": 0.2})
        for timing in timings:
            options: dict[str, Any]
            for options in (dict(), dict(clip=0.2), dict(continuing=True)):
                with self.subTest(**timing, **options):
                    remembered = self.taught(timing, remembers=True, **options)
                    rerun = self.taught(timing, between=forget, remembers=False, **options)
                    for value, wanted in zip(remembered, rerun):
                        self.assertAlmostEqual(value, wanted, places=4)

    def test_what_acting_found_is_dropped_once_the_network_moves(self) -> None:
        def run(trainer: PolicyTrainer) -> None:
            trainer.network.run([[[0.0] * 3] * 4], [[[0.0] * 3] * 4], eta=0.0, **INSTANT)

        def push(trainer: PolicyTrainer) -> None:
            trainer.network.layers[0].weights[0] += 0.01

        self.taught(INSTANT, between=run, remembers=False)
        self.taught(INSTANT, between=push, remembers=False)
        self.taught(INSTANT, remembers=False, credit="traces")

    def test_a_trainer_pickled_before_goes_on(self) -> None:
        """It named its times for the module that ran it, and had no rule for the library."""
        trainer = PolicyTrainer(network(2, 1, 2), **INSTANT, optimizer="adam")
        trainer.start([[1.0], [0.0]])
        state = pickle.loads(pickle.dumps(trainer.__getstate__()))
        before = PolicyTrainer.__new__(PolicyTrainer)
        before.__setstate__({**state, "_pace": {**INSTANT, "threads": 1}})
        self.assertNotIn("_pace", vars(before))
        for _ in range(3):
            self.assertEqual(*(each.step([1.0, 0.0], [[0.5], [1.0]]) for each in (before, trainer)))
        self.assertEqual(*(each.learn(0.1) for each in (before, trainer)))
        self.assertEqual(before.network.state_dict(), trainer.network.state_dict())

    def test_a_time_constant_that_is_too_short_says_so(self) -> None:
        trainer = PolicyTrainer(network(1, 1, 2), **INSTANT)
        trainer.start([[1.0]])
        trainer.network.layers[0].tau_m = array("f", [0.05]) * 16
        with self.assertRaisesRegex(ValueError, "tau_m must be at least dt"):
            trainer.step([1.0], [[1.0]])

    def test_a_trainer_that_is_practising_is_left_alone(self) -> None:
        trainer = PolicyTrainer(network(2, 2, 2), **INSTANT)
        refused = []

        def answer(turn: EnvironmentTurn) -> None:
            for place in range(4):
                turn.observations[place] = 0.5
            for call in (lambda: trainer.start([[0.0, 0.0]] * 2), lambda: trainer.step([0.0, 0.0], [[0.0, 0.0]] * 2)):
                with self.assertRaisesRegex(RuntimeError, "practise is still running"):
                    call()
                refused.append(trainer.steps)

        self.assertEqual(len(trainer.practise(PythonEnvironment(answer), 2, steps=3, eta=0.1)), 2)
        self.assertEqual(refused, [0, 0, 0, 0, 1, 1, 2, 2] * 2)

    def test_seeds_have_64_bits(self) -> None:
        for seed in (-1, 2**64):
            with self.assertRaisesRegex(ValueError, "64-bit"):
                PolicyTrainer(network(1, 1, 2), **INSTANT, seed=seed)
        self.assertEqual(PolicyTrainer(network(1, 1, 2), **INSTANT, seed=2**40).steps, 0)

    def test_order_of_calls(self) -> None:
        trainer = PolicyTrainer(network(1, 2, 2), **INSTANT)
        with self.assertRaisesRegex(RuntimeError, "start"):
            trainer.step([0.0], [[0.0, 0.0]])
        with self.assertRaisesRegex(RuntimeError, "start"):
            trainer.learn(0.1)
        trainer.start([[0.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "each environment"):
            trainer.step([0.0, 1.0], [[0.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "gamma"):
            PolicyTrainer(network(1, 2, 2), **INSTANT, gamma=1.5)


if __name__ == "__main__":
    unittest.main()
