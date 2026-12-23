"""GPU action compositions share one residual across their readout bases."""

from __future__ import annotations

from importlib.util import find_spec
from math import sin
from typing import TYPE_CHECKING, Any
import unittest
from unittest.mock import patch

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT
from elisa_learn import SuccessorPredictor
from elisa_learn._gpu_training import _blocks

if TYPE_CHECKING:
    from elisa_learn._types import Device, Dynamics, Matrix


TIMING: Dynamics = {"dt": 0.125, "tau_m": 0.625, "tau_r": 0.375}
DESCRIPTORS = ((0.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.5, 0.0), (-1.0, 1.5, -1.5))
BATCH, INPUTS = 2, 3
PASSES = (_blocks._LAYER_PASSES, _blocks._WAVEFRONT_PASSES, _blocks._SPAN_PASSES)


def model(features: int, device: Device = BLOCK_DEVICE, *, descriptors: Matrix = DESCRIPTORS) -> SuccessorPredictor:
    return SuccessorPredictor(BATCH, INPUTS, (6, 4), len(descriptors), features, seed=15,
                              device=device, action_descriptors=descriptors, **TIMING)


def history(steps: int, features: int) -> tuple[list[list[Any]], list[list[int | None]], list[list[Any]]]:
    frames = [[tuple(sin(step / 12 + row + feature) for feature in range(INPUTS))
               for row in range(BATCH)] for step in range(steps)]
    actions = [[(step + row) % len(DESCRIPTORS) if (step + row) % 3 == 0 and not 4 <= step < 8 else None
                for row in range(BATCH)] for step in range(steps)]
    outcomes = [[tuple(sin(step / 5 + feature + row) if action is not None else float("nan")
                       for feature in range(features)) for row, action in enumerate(at_step)]
                for step, at_step in enumerate(actions)]
    return frames, actions, outcomes


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class GPUComposition(unittest.TestCase):
    def assert_state_matches(self, first: SuccessorPredictor, second: SuccessorPredictor, tolerance: float) -> None:
        left, right = (candidate.network.state_dict() for candidate in (first, second))
        for field in ("steps", "adam_steps"):
            self.assertEqual(left.get(field), right.get(field))
        for current, expected in zip(left["layers"], right["layers"]):
            for field in ("weights", "bias", "soma", "rates", "velocity", "second_moment"):
                self.assertEqual(len(current.get(field, ())), len(expected.get(field, ())), msg=field)
                for value, reference in zip(current.get(field, ()), expected.get(field, ())):
                    self.assertAlmostEqual(value, reference, delta=tolerance, msg=field)

    @unittest.skipUnless(find_spec("elisa_learn._cpu"), "needs the CPU extension")
    def test_cpu_agrees_with_gpu_across_empty_and_partial_blocks(self) -> None:
        for features in (1, 3):
            for optimizer in ("sgd", "adam"):
                with self.subTest(features=features, optimizer=optimizer):
                    cpu, gpu = model(features, "cpu"), model(features)
                    data = history(11, features)
                    for fresh in (True, False, True):
                        with patch.object(_blocks, "_PASSES", _blocks._WAVEFRONT_PASSES):
                            losses = [item.train_blocks(*data, block=4, eta=0.02, optimizer=optimizer, start=fresh)
                                      for item in (cpu, gpu)]
                        self.assertAlmostEqual(*losses, delta=2e-5)
                        self.assert_state_matches(cpu, gpu, 2e-5)

    def test_all_gpu_passes_and_replay_agree_on_composed_losses_and_updates(self) -> None:
        features, steps = 3, 65
        data = history(steps, features)
        bank = tuple(tuple(zip(*values)) for values in data)
        batches = ((0, 1), (1, 1), (1, 0))
        for optimizer in ("sgd", "adam"):
            expected = model(features)
            with patch.object(_blocks, "_PASSES", _blocks._LAYER_PASSES):
                expected_losses = [expected.train_blocks(*self.sample(data, group), block=steps, eta=0.02,
                                                         optimizer=optimizer, start=True) for group in batches]
            for passes in PASSES:
                with self.subTest(passes=passes, optimizer=optimizer), patch.object(_blocks, "_PASSES", passes):
                    direct, resident = model(features), model(features)
                    replay = resident.keep_replay(*bank)
                    self.assertEqual(replay.device_bytes, 4 * BATCH * steps * (INPUTS + features + 4))
                    actual = [direct.train_blocks(*self.sample(data, group), block=steps, eta=0.02,
                                                  optimizer=optimizer, start=True) for group in batches]
                    kept_losses = resident.train_replay(replay, batches, eta=0.02, optimizer=optimizer, max_batches=2)
                    for reference, observed, kept in zip(expected_losses, actual, kept_losses):
                        self.assertAlmostEqual(reference, observed, delta=2e-5)
                        self.assertAlmostEqual(observed, kept, delta=1e-6)
                    self.assert_state_matches(expected, direct, 2e-5)
                    self.assert_state_matches(direct, resident, 1e-6)

    def test_kept_coefficients_cannot_be_used_by_a_different_catalogue(self) -> None:
        trainer = model(1)
        replay = trainer.keep_replay(*(tuple(zip(*values)) for values in history(6, 1)))
        changed = model(1, descriptors=(*DESCRIPTORS[:-1], (1.0, 1.5, 1.5)))
        before = changed.network.state_dict()
        with self.assertRaises(ValueError):
            changed.train_replay(replay, ((0, 1),), eta=0.02)
        self.assertEqual(changed.network.state_dict(), before)

    @staticmethod
    def sample(data: tuple[list[list[Any]], list[list[int | None]], list[list[Any]]],
               group: tuple[int, int]) -> list[Any]:
        return [[[row[index] for index in group] for row in values] for values in data]
