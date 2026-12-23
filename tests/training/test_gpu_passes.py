"""A GPU takes a whole pass of a fit in one call, and ends as it does where `train` takes each chunk."""

from __future__ import annotations

import os
import random
import signal
import threading
import unittest
from array import array
from typing import Any
from unittest import mock

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT

from elisa_learn import GLEPopulation, MultilayerGLE
from elisa_learn._gpu_training import _passes

BATCH, WIDTHS, FRAMES = 3, (4, 6, 2), 8
TIMING = {"dt": 0.1, "tau_m": 0.4, "tau_r": 0.2}


def sequence(seed: int, width: int, frames: int = FRAMES) -> memoryview:
    draw = random.Random(seed)
    values = array("f", [draw.gauss(0.0, 1.0) for _ in range(frames * BATCH * width)])
    return memoryview(values).cast("B").cast("f", (frames, BATCH, width))


def network() -> MultilayerGLE:
    return MultilayerGLE.from_widths(BATCH, WIDTHS, seed=3, device=BLOCK_DEVICE)


def population() -> GLEPopulation:
    return GLEPopulation.from_widths(2, BATCH, WIDTHS, seed=3, device=BLOCK_DEVICE)


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class PassTests(unittest.TestCase):
    def check(self, make: Any, lessons: tuple[Any, Any], **settings: Any) -> None:
        """Fit twice, by whole passes and by single chunks, and compare the losses and all that the networks keep."""
        settings = {"epochs": 2, "eta": 0.05, "chunk_steps": 3, **TIMING, **settings}
        whole, chunked = make(), make()
        with mock.patch.object(_passes, "train_pass", wraps=_passes.train_pass) as taken:
            losses = whole.fit(*lessons, **settings)
        self.assertEqual(taken.call_count, settings["epochs"])
        with mock.patch.object(_passes, "whole_pass", return_value=None):
            self.assertEqual(chunked.fit(*lessons, **settings), losses)
        self.assertEqual((whole._steps, whole._adam_steps), (chunked._steps, chunked._adam_steps))
        self.assertEqual(whole._gpu.raw_state(), chunked._gpu.raw_state())

    def test_a_network_ends_as_it_does_chunk_by_chunk(self) -> None:
        lessons = sequence(1, WIDTHS[0]), sequence(2, WIDTHS[-1])
        for settings in ({}, {"shuffle": True, "hold": 2}, {"repeat": 3}, {"optimizer": "adam", "shuffle": True},
                         {"momentum": 0.9, "nesterov": True, "weight_decay": 0.1}, {"chunk_steps": None}):
            with self.subTest(settings=settings):
                self.check(network, lessons, **settings)

    def test_a_population_ends_as_it_does_chunk_by_chunk(self) -> None:
        lessons = [sequence(1, WIDTHS[0]), sequence(3, WIDTHS[0])], [sequence(2, WIDTHS[-1]), sequence(4, WIDTHS[-1])]
        for settings in ({}, {"shuffle": True, "hold": 2, "repeat": 2}, {"optimizer": "adam"}):
            with self.subTest(settings=settings):
                self.check(population, lessons, **settings)

    @unittest.skipUnless(hasattr(signal, "SIGINT") and os.name == "posix", "sends itself a signal")
    def test_ctrl_c_ends_a_pass_between_its_chunks(self) -> None:
        model, frames = network(), 200_000
        lessons = sequence(1, WIDTHS[0], 1), sequence(2, WIDTHS[-1], 1)
        timer = threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGINT))
        timer.start()
        with self.assertRaises(KeyboardInterrupt):
            model.fit(*lessons, epochs=1, eta=0.01, chunk_steps=1, repeat=frames, **TIMING)
        timer.join()
        self.assertGreater(model._steps, 0)
        self.assertLess(model._steps, frames)
        # The network goes on from where it stopped.
        model.fit(*lessons, epochs=1, eta=0.01, **TIMING)


if __name__ == "__main__":
    unittest.main()
