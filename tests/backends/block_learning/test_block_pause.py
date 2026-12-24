"""`before_step`: a block's gradient waits on the device between its sum and its step, for code of the caller's."""

from __future__ import annotations

from array import array
from copy import copy, deepcopy
from ctypes import c_float
from functools import partial
from math import sin
from typing import TYPE_CHECKING, Any
import unittest

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT
from elisa_learn import BlockPause, GLEPopulation, MultilayerGLE

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from elisa_learn._types import Checkpoint, Dynamics

BATCH, WIDTHS, STEPS, BLOCK = 3, (2, 7, 3), 12, 5
INTEGRATION: Dynamics = {"dt": .1, "tau_m": .4, "tau_r": .3}
INPUTS = [[[sin(.7 * step + sample + feature) for feature in range(WIDTHS[0])] for sample in range(BATCH)]
          for step in range(STEPS)]
TARGETS = [[[.5 * sin(.3 * step + 2 * sample + output) for output in range(WIDTHS[-1])] for sample in range(BATCH)]
           for step in range(STEPS)]


def network(**options: Any) -> MultilayerGLE:
    return MultilayerGLE.from_widths(BATCH, WIDTHS, seed=3, device=BLOCK_DEVICE, **options)


def trained(before_step: Callable[..., Any] | str | None = None, eta: float = .05,
            **settings: Any) -> tuple[float, Checkpoint]:
    """A fresh network's loss over the chunk, trained in blocks, and its checkpoint after."""
    model = network()
    loss = model.train_blocks(INPUTS, TARGETS, block=BLOCK, eta=eta, before_step=before_step, **INTEGRATION,
                              **settings)
    return loss, model.state_dict()


def weights_of(checkpoint: Checkpoint) -> list[list[float]]:
    return [list(layer[name]) for layer in checkpoint["layers"] for name in ("weights", "bias")]


class HostBufferTests(unittest.TestCase):
    def test_finished_pauses_and_copies_lose_device_access_on_every_exit(self) -> None:
        from unittest.mock import Mock
        from elisa_learn._gpu_training._pause import paused

        for kind in ("gradient", "probe", "replay"):
            for exit_path in ("return", "raise", "invalid"):
                with self.subTest(kind=kind, exit_path=exit_path):
                    gpu = Mock(networks=1, parameter_count=1, neuron_count=1)
                    saved = []

                    def keep(pause: BlockPause) -> None:
                        saved.extend((pause, copy(pause), deepcopy(pause)))
                        if exit_path == "raise":
                            raise ValueError("callback failed")
                        if exit_path == "invalid":
                            pause.losses = []

                    if exit_path == "return":
                        self.assertEqual(paused(keep, gpu, kind, 2, 5, 3, [1.0]), [1.0])
                    else:
                        with self.assertRaisesRegex(ValueError, "callback failed|losses"):
                            paused(keep, gpu, kind, 2, 5, 3, [1.0])
                    for pause in saved:
                        self.assertEqual((pause.networks, pause.kind, pause.block), (1, kind, 2))
                        for access in (pause.gradient, pause.calibration, lambda: pause.memory,
                                       lambda: pause.set_gradient([0]), lambda: pause.set_calibration([0] * 3)):
                            with self.assertRaisesRegex(RuntimeError, "before_step"):
                                access()
                    self.assertEqual(gpu.method_calls, [])

    def test_callback_return_during_conversion_prevents_the_write(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from unittest.mock import Mock
        from elisa_learn._gpu_training._pause import paused

        gpu = Mock(networks=1, parameter_count=1)
        started, finish = Event(), Event()

        def delayed() -> Iterator[float]:
            started.set()
            self.assertTrue(finish.wait(5))
            yield 1.0

        with ThreadPoolExecutor(max_workers=1) as pool:
            def submit(pause: BlockPause) -> None:
                nonlocal pending
                pending = pool.submit(pause.set_gradient, delayed())
                self.assertTrue(started.wait(5))

            pending = None
            try:
                paused(submit, gpu, "gradient", 0, 1, 1, [0])
            finally:
                finish.set()
            with self.assertRaisesRegex(RuntimeError, "before_step"):
                pending.result(timeout=5)
        gpu.set_gradient.assert_not_called()

    def test_gpu_only_validation_warns_and_still_rejects_nonfinite_values(self) -> None:
        from unittest.mock import patch
        from elisa_learn._gpu_training._pause import _finite_checker

        _finite_checker.cache_clear()
        self.addCleanup(_finite_checker.cache_clear)
        with patch.dict("sys.modules", {"elisa_learn._cpu": None}):
            with self.assertWarnsRegex(RuntimeWarning, "validating FP32 values in Python"):
                self.assertEqual(BlockPause._values([1.0], 1, "gradient"), array("f", [1.0]))
            with self.assertRaisesRegex(ValueError, "gradient must hold finite numbers"):
                BlockPause._values([float("inf")], 1, "gradient")

    def test_native_validation_preserves_the_buffer_and_rejects_nonfinite_words(self) -> None:
        from elisa_learn import _cpu
        from elisa_learn._gpu_training._pause import _finite_checker

        self.assertIs(_finite_checker(), _cpu.finite_fp32_bits)
        values = array("f", [0.0]) * 513
        words = memoryview(values).cast("B").cast("I")
        for bits in (0, 0x80000000, 1, 0x807FFFFF, 0x7F7FFFFF, 0xFF7FFFFF):
            words[512] = bits
            self.assertIs(BlockPause._values(values, 513, "gradient"), values)
            self.assertEqual(words[512], bits)
        for index in (0, 255, 512):
            for bits in (0x7F800000, 0xFF800000, 0x7FC00000, 0xFF800001):
                words[index] = bits
                with self.assertRaisesRegex(ValueError, "calibration must hold finite numbers"):
                    BlockPause._values(values, 513, "calibration")
                words[index] = 0


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class BlockPauses(unittest.TestCase):
    def test_a_pause_that_changes_nothing_trains_as_one_submission_does(self) -> None:
        settings: dict[str, Any]
        for settings in ({}, {"optimizer": "adam"}, {"boundary": "zero", "momentum": .5}, {"whiten": 1.0}):
            with self.subTest(**settings):
                alone, paused = trained(**settings), trained(lambda pause: None, **settings)
                # The parameters and state end bit for bit the same; the chunk's loss, which the paused call
                # recombines from its blocks' rounded losses, to rounding.
                self.assertEqual(paused[1], alone[1])
                self.assertAlmostEqual(paused[0], alone[0], places=6)

    def test_each_block_pauses_once_with_its_place_and_length(self) -> None:
        seen = []
        trained(lambda pause: seen.append((pause.kind, pause.block, pause.steps, pause.batch, pause.networks)))
        self.assertEqual(seen, [("gradient", 0, 5, BATCH, 1), ("gradient", 1, 5, BATCH, 1),
                                ("gradient", 2, 2, BATCH, 1)])

    def test_a_network_read_in_a_pause_is_the_latest_then_and_afterwards(self) -> None:
        model, seen = network(), []

        def read(_: BlockPause) -> None:
            seen.append(weights_of(model.state_dict()))

        loss = model.train_blocks(INPUTS, TARGETS, block=BLOCK, eta=.05, before_step=read, **INTEGRATION)
        expected, checkpoint = trained(lambda _: None)
        self.assertEqual(loss, expected)
        self.assertEqual(weights_of(model.state_dict()), weights_of(checkpoint))
        self.assertEqual(weights_of(model.copy(device="cpu").state_dict()), weights_of(checkpoint))
        self.assertEqual(seen[0], weights_of(network().state_dict()))
        for earlier, later in zip(seen, [*seen[1:], weights_of(checkpoint)]):
            self.assertNotEqual(earlier, later)

    def test_a_pause_cannot_change_the_networks_that_are_learning(self) -> None:
        model, refused = network(), []

        def meddle(_: BlockPause) -> None:
            for change in (partial(model.train_blocks, INPUTS, TARGETS, block=BLOCK, eta=.05, **INTEGRATION), model.reset_state):
                with self.assertRaisesRegex(RuntimeError, "device_network_train is still running"):
                    change()
                refused.append(change)

        loss = model.train_blocks(INPUTS, TARGETS, block=BLOCK, eta=.05, before_step=meddle, **INTEGRATION)
        expected, checkpoint = trained(lambda _: None)
        self.assertEqual((loss, weights_of(model.state_dict())), (expected, weights_of(checkpoint)))
        self.assertEqual(len(refused), 6)

    def test_networks_learn_on_after_a_pause_that_raised(self) -> None:
        model = network()

        def fail(_: BlockPause) -> None:
            raise LookupError("enough")

        with self.assertRaisesRegex(LookupError, "enough"):
            model.train_blocks(INPUTS, TARGETS, block=BLOCK, eta=.05, before_step=fail, **INTEGRATION)
        model.reset_state()
        self.assertGreater(model.train_blocks(INPUTS, TARGETS, block=BLOCK, eta=.05, **INTEGRATION), 0)

    def test_previous_pause_cannot_change_the_next_block(self) -> None:
        saved = []

        def inspect(pause: BlockPause) -> None:
            if saved:
                with self.assertRaisesRegex(RuntimeError, "before_step"):
                    saved[-1].set_gradient([0.0] * len(pause.gradient()))
            saved.append(pause)

        self.assertEqual(trained(inspect)[1], trained()[1])
        with self.assertRaisesRegex(RuntimeError, "before_step"):
            saved[-1].gradient()

    def test_the_step_follows_the_gradient_the_pause_leaves(self) -> None:
        model = network()
        start = weights_of(model.state_dict())
        sizes = []

        def silence(pause: BlockPause) -> None:
            sizes.append(len(pause.gradient()))
            pause.set_gradient([0.0] * len(pause.gradient()))

        model.train_blocks(INPUTS, TARGETS, block=BLOCK, eta=.05, boundary="zero", before_step=silence, **INTEGRATION)
        self.assertEqual(weights_of(model.state_dict()), start)
        self.assertEqual(sizes, [sum(inputs * outputs + outputs for inputs, outputs in zip(WIDTHS, WIDTHS[1:]))] * 3)

    def test_a_doubled_gradient_steps_as_a_doubled_learning_rate(self) -> None:
        def doubled(pause: BlockPause) -> None:
            pause.set_gradient([2 * value for value in pause.gradient()])

        twice = trained(doubled, boundary="zero")
        self.assertEqual(weights_of(twice[1]), weights_of(trained(eta=.1, boundary="zero")[1]))

    def test_a_layer_slowed_in_a_pause_takes_the_waiting_step_at_its_new_rate(self) -> None:
        for optimizer in ("sgd", "gauss_newton"):
            with self.subTest(optimizer=optimizer):
                model = network()
                before = weights_of(model.state_dict())
                model.train_blocks(INPUTS, TARGETS, block=BLOCK, eta=.05, optimizer=optimizer, **INTEGRATION,
                                   before_step=lambda pause: model.set_eta_scale(0, 0.0))
                after = weights_of(model.state_dict())
                self.assertEqual(after[:2], before[:2])
                self.assertNotEqual(after[2:], before[2:])

    def test_the_losses_a_pause_leaves_are_what_the_call_reports(self) -> None:
        def constant(pause: BlockPause) -> None:
            pause.losses = [0.25]

        self.assertAlmostEqual(trained(constant)[0], .25, places=7)

    def test_what_the_calibrated_boundary_keeps_can_be_read_and_replaced(self) -> None:
        neurons = sum(WIDTHS[1:])
        kept = []

        def keep(pause: BlockPause) -> None:
            calibration = pause.calibration()
            kept.append(list(calibration))
            pause.set_calibration(calibration)

        loss = trained(keep)
        self.assertEqual([len(values) for values in kept], [3 * neurons] * 3)
        self.assertNotEqual(kept[-1][2 * neurons:], [0.0] * neurons, "the gains were fitted")
        self.assertAlmostEqual(loss[0], trained()[0], places=6)

    @unittest.skipUnless(BLOCK_DEVICE == "metal", "only Metal's block buffer is memory the host can read")
    def test_the_block_buffer_holds_the_gradient_where_the_pause_says(self) -> None:
        found = []

        def read(pause: BlockPause) -> None:
            memory = pause.memory
            values = (c_float * memory.gradient_values).from_address(memory.address)
            found.append((list(values), list(pause.gradient()), memory.stream != 0, memory.values))

        trained(read)
        for there, given, ordered, values in found:
            self.assertEqual(there, given)
            self.assertTrue(ordered)
            self.assertGreaterEqual(values, len(given))

    def test_a_population_pauses_with_every_network_at_once(self) -> None:
        population = GLEPopulation.from_widths(2, BATCH, WIDTHS, seed=1, device=BLOCK_DEVICE)
        seen = []

        def look(pause: BlockPause) -> None:
            seen.append((pause.networks, pause.gradient(0) != pause.gradient(1), len(pause.losses)))

        losses = population.train_blocks([INPUTS] * 2, [TARGETS] * 2, block=BLOCK, eta=.05, before_step=look,
                                         **INTEGRATION)
        self.assertEqual(seen, [(2, True, 2)] * 3)
        self.assertEqual(len(losses), 2)
        with self.assertRaises(IndexError):
            population.train_blocks([INPUTS] * 2, [TARGETS] * 2, block=BLOCK, eta=.05,
                                    before_step=lambda pause: pause.gradient(2), **INTEGRATION)

    def test_gauss_newton_pauses_after_the_gradient_the_probe_and_the_replay(self) -> None:
        kinds = []
        trained(lambda pause: kinds.append(pause.kind), eta=1.0, optimizer="gauss_newton", probe_every=1, trust=True)
        self.assertEqual(kinds, ["gradient", "probe", "replay"] * 3)

    def test_the_empirical_fisher_pauses_after_the_gradient_and_the_replay_alone(self) -> None:
        """It draws no probe: it folds the gradient the first pause saw."""
        kinds = []
        trained(lambda pause: kinds.append(pause.kind), eta=1.0, optimizer="empirical_fisher", probe_every=1,
                trust=True)
        self.assertEqual(kinds, ["gradient", "replay"] * 3)

    def test_a_pause_is_checked(self) -> None:
        with self.assertRaises(TypeError):
            trained("not a function")
        with self.assertRaisesRegex(ValueError, "losses"):
            trained(lambda pause: setattr(pause, "losses", []))
        with self.assertRaisesRegex(ValueError, "gradient expects"):
            trained(lambda pause: pause.set_gradient([0.0]))
        self.assertIsInstance(BlockPause, type)


if __name__ == "__main__":
    unittest.main()
