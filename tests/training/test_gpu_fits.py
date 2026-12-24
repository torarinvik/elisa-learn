"""A fit on a GPU goes to the library in one call, and ends as it does where Python takes each chunk of each pass."""

from __future__ import annotations

import os
import random
import signal
import tempfile
import threading
import unittest
from array import array
from typing import TYPE_CHECKING, Any, Union
from unittest import mock

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT

from elisa_learn import DenseGLE, GLEPopulation, HeldOutScore, MultilayerGLE
from elisa_learn._gpu_training import _fits

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from elisa_learn._types import Dynamics

    Model = Union[MultilayerGLE, GLEPopulation]

BATCH, WIDTHS, FRAMES = 3, (4, 6, 2), 8
TIMING: Dynamics = {"dt": 0.1, "tau_m": 0.4, "tau_r": 0.2}


def sequence(seed: int, width: int, frames: int = FRAMES) -> memoryview[float]:
    draw = random.Random(seed)
    values = array("f", [draw.gauss(0.0, 1.0) for _ in range(frames * BATCH * width)])
    return memoryview(values).cast("B").cast("f", (frames, BATCH, width))


def network() -> MultilayerGLE:
    return MultilayerGLE.from_widths(BATCH, WIDTHS, seed=3, device=BLOCK_DEVICE)


def population() -> GLEPopulation:
    return GLEPopulation.from_widths(2, BATCH, WIDTHS, seed=3, device=BLOCK_DEVICE)


class Watcher:
    """Everything that a fit may do between its passes, noted as it happens."""

    def __init__(self) -> None:
        self.heard: list[Any] = []

    def __call__(self, epoch: int) -> float:
        return 0.05 / (1 + epoch)

    def observe(self, loss: float) -> None:
        self.heard.append(loss)

    def scored(self, model: MultilayerGLE | GLEPopulation) -> float | list[float]:
        """How much the outputs change over a sequence, and a change to the network that the next pass has to see."""
        states = model.state_dicts() if isinstance(model, GLEPopulation) else [model.state_dict()]
        model.set_eta_scale(0, 0.5 + 0.25 * (len(self.heard) % 2))
        scores = [-abs(sum(state["layers"][-1]["weights"])) for state in states]
        return scores if isinstance(model, GLEPopulation) else scores[0]


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class DeviceFitTests(unittest.TestCase):
    def fitted(self, model: Model, lessons: Sequence[Any], settings: dict[str, Any], native: bool) -> tuple[Any, ...]:
        """All that a fit gives and leaves. Checks that the library took it, or that Python did."""
        watcher, lines = Watcher(), []
        if settings.get("schedule") == "watcher":
            settings = {**settings, "schedule": watcher, "score": watcher.scored,
                        "callback": lambda epoch, loss: lines.append((epoch, loss, model._steps))}
        with (mock.patch.object(_fits.DeviceFit, "taken", autospec=True, side_effect=_fits.DeviceFit.taken) as taken,
              mock.patch.object(_fits, "device_fit", _fits.device_fit if native else lambda *_, **__: None)):
            history = model.fit(*lessons, **settings)
        self.assertEqual(taken.call_count, native)
        return (list(history), history.validation, history.scores, history.best_epoch, watcher.heard, lines, model._steps,
                model._adam_steps, model._gpu.brought_back()[1].tobytes())

    def check(self, make: Callable[[], Model], lessons: Sequence[Any], **settings: Any) -> None:
        settings = {"epochs": 3, "eta": 0.05, "chunk_steps": 3, **TIMING, **settings}
        self.assertEqual(*(self.fitted(make(), lessons, settings, native) for native in (True, False)))

    def test_a_network_ends_as_it_does_chunk_by_chunk(self) -> None:
        lessons, held = ([sequence(seed, width) for seed, width in ((first, WIDTHS[0]), (first + 1, WIDTHS[-1]))]
                         for first in (1, 11))
        settings: dict[str, Any]
        for settings in ({}, {"shuffle": True, "hold": 2}, {"repeat": 3, "validation": held}, {"optimizer": "adam", "shuffle": True},
                         {"momentum": 0.9, "nesterov": True, "weight_decay": 0.1}, {"chunk_steps": None},
                         {"shuffle": True, "seed": -2}, {"shuffle": True, "seed": 2**64 - 2}, {"shuffle": True, "seed": -2**170},
                         {"eta": 0.0, "repeat": 40, "chunk_steps": 100}, {"vectorized": True},
                         {"validation": held, "restore_best": True, "patience": 1, "eta": 0.9},
                         {"schedule": "watcher", "validation": held, "restore_best": True, "reset_each_epoch": False}):
            with self.subTest(settings=settings):
                self.check(network, lessons, **settings)

    def test_a_timed_fit_says_how_long_its_phases_took_and_ends_as_any_other(self) -> None:
        for make, lessons in ((network, [sequence(1, WIDTHS[0]), sequence(2, WIDTHS[-1])]),
                              (population, [[sequence(1 + 2 * place + side, WIDTHS[-side]) for place in range(2)] for side in (0, 1)])):
            model, plain = make(), make()
            settings: dict[str, Any] = {"epochs": 3, "eta": 0.05, "chunk_steps": 3, "shuffle": True, **TIMING}
            with self.subTest(model=type(model).__name__):
                timed, found = self.fitted(model, lessons, {**settings, "timed": True}, True), self.fitted(plain, lessons, settings, True)
                if BLOCK_DEVICE == "metal" or isinstance(model, GLEPopulation):
                    self.assertEqual(timed, found)
                else:
                    # Phases that are taken apart there are matrix products, which add up in another order.
                    self.assertLess(max(abs(one - other) for one, other in zip(timed[0], found[0])), 1e-6)
                phases = model.device_metrics["phase_seconds"]
                if BLOCK_DEVICE == "metal" or isinstance(model, MultilayerGLE):
                    self.assertTrue(all(seconds > 0 for seconds in phases))
                else:
                    self.assertIsNone(phases)
                self.assertIsNone(plain.device_metrics["phase_seconds"])
                self.check(make, lessons, timed=True)

    def test_learned_feedback_and_time_constants_train_as_chunk_by_chunk(self) -> None:
        def make() -> MultilayerGLE:
            draw, layers = random.Random(3), []
            for inputs, outputs in zip(WIDTHS, WIDTHS[1:]):
                weights, backward = ([draw.gauss(0.0, 0.5) for _ in range(inputs * outputs)] for _ in range(2))
                tau_m, tau_r = ([draw.uniform(0.2, 0.6) for _ in range(outputs)] for _ in range(2))
                layers.append(DenseGLE(BATCH, inputs, outputs, weights, activation="tanh", backward_weights=backward, tau_m=tau_m,
                                       tau_r=tau_r, learns_time_constants=True))
            return MultilayerGLE(layers, device=BLOCK_DEVICE)

        lessons = sequence(1, WIDTHS[0]), sequence(2, WIDTHS[-1])
        settings: dict[str, Any]
        for settings in ({"eta_backward": 0.01}, {"eta_tau": 0.05},
                         {"eta_backward": 0.01, "pal_noise": 0.05, "pal_rate": 0.02, "pal_seed": 7}):
            with self.subTest(settings=settings):
                self.check(make, lessons, **settings)

    def test_a_population_ends_as_it_does_chunk_by_chunk(self) -> None:
        lessons, held = ([[sequence(first + 2 * network + side, WIDTHS[-side]) for network in range(2)] for side in (0, 1)]
                         for first in (1, 11))
        settings: dict[str, Any]
        for settings in ({}, {"shuffle": True, "hold": 2, "repeat": 2}, {"optimizer": "adam", "validation": held},
                         {"schedule": "watcher", "validation": held, "restore_best": True}):
            with self.subTest(settings=settings):
                self.check(population, lessons, **settings)

    def test_a_score_of_the_library_counts_what_the_device_answers(self) -> None:
        lessons, frames = (sequence(1, WIDTHS[0]), sequence(2, WIDTHS[-1])), sequence(5, WIDTHS[0])
        for repeat in (1, 3):
            score = HeldOutScore("accuracy", frames, [index % 2 for index in range(4 * BATCH)], hold=2)
            with self.subTest(repeat=repeat):
                self.check(network, lessons, score=score, repeat=repeat, restore_best=True)

    def test_a_callback_may_load_a_checkpoint(self) -> None:
        lessons, first = (sequence(1, WIDTHS[0]), sequence(2, WIDTHS[-1])), network().state_dict()
        for lasting in (True, False):
            # Without moments the network no longer consists of what the fit began with.
            settings: dict[str, Any] = {"epochs": 4, "eta": 0.05, **TIMING, **({} if lasting else {"momentum": 0.5})}
            found = []
            for native in (True, False):
                model = network()

                def callback(epoch: int, _: float, model: MultilayerGLE = model) -> None:
                    if epoch == 1:
                        model.load_state_dict(first)

                found.append(self.fitted(model, lessons, {**settings, "callback": callback}, native))
            with self.subTest(lasting=lasting):
                self.assertEqual(*found)

    def test_a_fit_resumes_on_a_device(self) -> None:
        lessons = sequence(1, WIDTHS[0]), sequence(2, WIDTHS[-1])
        settings: dict[str, Any] = {"eta": 0.05, "shuffle": True, "optimizer": "adam", **TIMING}
        with tempfile.TemporaryDirectory() as folder:
            whole, first, second = network(), network(), network()
            losses = whole.fit(*lessons, epochs=4, **settings)
            first.fit(*lessons, epochs=2, resume=f"{folder}/fit", checkpoint=f"{folder}/network", **settings)
            self.assertEqual(second.fit(*lessons, epochs=4, resume=f"{folder}/fit", **settings), losses)
            self.assertEqual(second._gpu.brought_back()[1].tobytes(), whole._gpu.brought_back()[1].tobytes())
            self.assertEqual(MultilayerGLE.load(f"{folder}/network").state_dict(), first.state_dict())

    def test_a_loss_that_diverges_is_reported_with_the_network_as_it_is(self) -> None:
        model, lessons = network(), (sequence(1, WIDTHS[0]), sequence(2, WIDTHS[-1]))
        with self.assertRaisesRegex(FloatingPointError, "at epoch 0; lower eta"):
            model.fit(*lessons, epochs=3, eta=1e30, **TIMING)
        self.assertEqual(model._steps, FRAMES)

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
