"""The CPU gate's digests of teams and its checks of whole epochs, sequences and replays."""

from __future__ import annotations

import unittest
from contextlib import redirect_stdout
from io import StringIO
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

from benchmarks._cpu_budget import Budget

from .test_cpu_budget import clocks

if TYPE_CHECKING:
    from array import array
    from collections.abc import Callable


class RouteBudget(unittest.TestCase):
    def test_momentum_digest_tracks_velocity_without_an_adam_clock(self) -> None:
        from benchmarks.teams import TrainingRoute, make_team, noise, sequence_digest

        team = make_team(3, "momentum")
        team.sleep(2)
        results = team.train_routes([TrainingRoute(noise(96, 1), noise(64, 5))], eta=0.001)
        expected = sequence_digest(team, results, "momentum")
        for trainer in (team.router, team.experts[0]):
            velocity = trainer.network.layers[0].velocity
            saved = velocity[:]
            velocity[0] += 1
            self.assertNotEqual(sequence_digest(team, results, "momentum"), expected)
            del velocity[:]
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                sequence_digest(team, results, "momentum")
            velocity[:] = saved
        idle = team.experts[2].network
        idle.layers[0].velocity.pop()
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            sequence_digest(team, results, "momentum")
        del idle.layers[0].velocity[:]
        self.assertEqual(sequence_digest(team, results, "momentum"), expected)
        idle._adam_steps = 1
        with self.assertRaisesRegex(RuntimeError, "Adam clock"):
            sequence_digest(team, results, "momentum")

    def test_selected_moment_replacement_changes_only_the_requested_storage(self) -> None:
        from benchmarks.teams import (
            TrainingRoute,
            make_team,
            noise,
            replace_selected_moment,
            sequence_digest,
        )

        for optimizer in ("adam", "momentum"):
            team = make_team(3, optimizer)
            results = team.train_routes([TrainingRoute(noise(96, 1), noise(64, 5))], eta=0.001)
            expected = sequence_digest(team, results, optimizer)
            selected = team.experts[team._choice["chosen"][0]].network.layers[0]
            for index in (1, 2):
                with self.subTest(optimizer=optimizer, index=index):
                    velocity, second = selected.velocity, selected.second_moment
                    replace_selected_moment(team, optimizer, index)
                    replace_second = optimizer == "adam" and index == 2
                    self.assertEqual(selected.velocity is velocity, replace_second)
                    self.assertEqual(selected.second_moment is second, not replace_second)
                    self.assertEqual(sequence_digest(team, results, optimizer), expected)


class SequenceBudget(unittest.TestCase):
    def test_epoch_gate_requires_all_crossings_in_each_sample(self) -> None:
        for calls in (5, 6, 7):
            clock = Mock()
            clock.learn_calls.side_effect = [4, 4 + calls, 4 + calls, 4 + 2 * calls]
            clock.learn_elapsed.side_effect = [0, 9600, 9600, 19200]
            clock.learn_process_elapsed.side_effect = [0, 9800, 9800, 19600]
            clock.learn_entry.return_value = b"train_sequence"
            budget = Budget(clock, 5, process_interval=True, resolution=0)
            with clocks([0, 10000, 10000, 20000]), redirect_stdout(StringIO()):
                if calls == 6:
                    budget.check("epoch", "train_sequence", lambda: None, 2, expected_calls=6)
                    self.assertTrue(budget.passed)
                else:
                    with self.assertRaisesRegex(RuntimeError, "invalid CPU sample"):
                        budget.check("epoch", "train_sequence", lambda: None, 2, expected_calls=6)

    def test_epoch_gate_detects_substitution_with_matching_total_and_last_entry(self) -> None:
        clock = Mock()
        clock.learn_calls.side_effect = [0, 6, 6, 12]
        clock.learn_elapsed.side_effect = [0, 9600, 9600, 19200]
        clock.learn_entry.return_value = b"train_sequence"
        clock.learn_calls_epoch_order_from_seed.side_effect = [0, 2, 2, 3]
        clock.learn_calls_shuffled_chunk.side_effect = [0, 2, 2, 5]
        clock.learn_calls_train_sequence.side_effect = [0, 2, 2, 4]
        budget = Budget(clock, 10, resolution=0)
        schedule = {"epoch_order_from_seed": 2, "shuffled_chunk": 2, "train_sequence": 2}
        with clocks([0, 10000, 10000, 20000]), self.assertRaisesRegex(RuntimeError, "expected crossings"):
            budget.check("epoch", "train_sequence", lambda: None, 2, expected_calls=schedule)

    def test_epoch_gate_rejects_wrong_order_and_restores_backend(self) -> None:
        from benchmarks.multilayer import _FIT_ENTRIES, measure_fit
        from elisa_learn import _cpu

        def check(label: str, entry: str, run: Callable[..., Any], repeats: int, *,
                  expected_calls: dict[str, int]) -> None:
            self.assertEqual((entry, repeats, expected_calls), ("train_sequence", 5, dict.fromkeys(_FIT_ENTRIES, 2)))
            for _ in range(repeats):
                run()

        installed = {name: getattr(_cpu, name) for name in _FIT_ENTRIES}
        extension = Mock(**installed)

        def reversed_order(seed: int, order: array[int]) -> bool:
            self.assertTrue(installed["epoch_order_from_seed"](seed, order))
            order.reverse()
            return True

        extension.epoch_order_from_seed = reversed_order
        with self.assertRaisesRegex(RuntimeError, "instrumentation changed"):
            measure_fit(2, (2, 3, 1), 8, Mock(check=check), extension)
        for name, implementation in installed.items():
            self.assertIs(getattr(_cpu, name), implementation)

    def test_sequence_gate_detects_wrong_loss_and_restores_installed_backend(self) -> None:
        from benchmarks.multilayer import measure
        from elisa_learn import _cpu

        def check(label: str, entry: str, run: Callable[..., Any], repeats: int, *,
                  form: tuple[str, str] | None = None) -> None:
            self.assertEqual(entry, "train_sequence")
            self.assertEqual(repeats, 3)
            self.assertIsNone(form)
            for _ in range(repeats):
                run()

        installed = _cpu.train_sequence
        extension = Mock()

        def wrong(*args: Any) -> float:
            return installed(*args) + 1.0

        extension.train_sequence.side_effect = wrong
        with redirect_stdout(StringIO()), self.assertRaisesRegex(RuntimeError, "instrumentation changed"):
            measure(2, (2, 3, 1), steps=4, supervised=True, budget=Mock(check=check), extension=extension)
        self.assertEqual(extension.train_sequence.call_count, 3)
        self.assertIs(_cpu.train_sequence, installed)

    def test_replay_gate_rejects_corrupt_snapshot_even_with_correct_scales(self) -> None:
        from benchmarks.multilayer import measure_replay
        from elisa_learn import _cpu

        installed = _cpu.snapshot_replay

        def corrupt(*args: Any) -> bool:
            valid = installed(*args)
            args[-2][0] ^= 1
            return valid

        def check(label: str, entry: str, run: Callable[..., Any], repeats: int, *,
                  expected_calls: dict[str, int]) -> None:
            self.assertEqual((entry, repeats, expected_calls), ("snapshot_replay", 5, {"snapshot_replay": 16}))
            for _ in range(repeats):
                run()

        extension = Mock(snapshot_replay=corrupt, replay_scales=_cpu.replay_scales)
        with self.assertRaisesRegex(RuntimeError, "index snapshot"):
            measure_replay(16, 4, False, Mock(check=check), extension)
        self.assertIs(_cpu.snapshot_replay, installed)


if __name__ == "__main__":
    unittest.main()
