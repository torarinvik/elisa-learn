"""`GLEPopulation.fit` in the library against the same fit in Python, which takes what the library refuses."""

from __future__ import annotations

import unittest
from array import array
from collections.abc import Callable
from random import Random
from typing import TYPE_CHECKING, Any
from unittest import mock

from elisa_learn import DenseGLE, GLEPopulation, MultilayerGLE
from elisa_learn.networks import _native_fit
from elisa_learn.networks._native_fit import NativeFit

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics

NETWORKS, BATCH, WIDTHS, FRAMES = 5, 2, (3, 6, 2), 12
TIMING: Dynamics = {"dt": 0.1, "tau_m": 0.4, "tau_r": 0.3}


def frames(seed: int, width: int) -> memoryview[float]:
    draw = Random(seed)
    values = array("f", (draw.uniform(-1, 1) for _ in range(NETWORKS * FRAMES * BATCH * width)))
    return memoryview(values).cast("B").cast("f", (NETWORKS, FRAMES, BATCH, width))


def population(**options: Any) -> GLEPopulation:
    return GLEPopulation.from_widths(NETWORKS, BATCH, WIDTHS, seed=5, **options)


def timed() -> GLEPopulation:
    """Networks with time constants, scales and plasticity of their own."""
    networks = [MultilayerGLE([
        DenseGLE.initialized(BATCH, 3, 6, seed=2 * place, activation="tanh", tau_m=[0.3 + 0.1 * place] * 6),
        DenseGLE.initialized(BATCH, 6, 2, seed=2 * place + 1, tau_m=[0.5] * 2, plasticity=0.2 * place),
    ]) for place in range(NETWORKS)]
    for place, network in enumerate(networks):
        network.set_eta_scale(0, 0.5 * place)
    return GLEPopulation(networks)


class NativePopulationFitTest(unittest.TestCase):
    inputs, targets = frames(1, WIDTHS[0]), frames(2, WIDTHS[-1])
    held = frames(3, WIDTHS[0]), frames(4, WIDTHS[-1])

    def fits(self, model: GLEPopulation, *arguments: Any, **settings: Any) -> tuple[Any, int]:
        """The history of a fit, and how many native calls it took."""
        with mock.patch.object(NativeFit, "run", autospec=True, side_effect=NativeFit.run) as run:
            history = model.fit(*arguments, **{**TIMING, "epochs": 12, "eta": 0.05, **settings})
        return history, run.call_count

    def python_fits(self, model: GLEPopulation, *arguments: Any, **settings: Any) -> tuple[Any, int]:
        """The same with every pass taken in Python."""
        with mock.patch.object(_native_fit, "native_fit", return_value=None):
            return self.fits(model, *arguments, **settings)

    def test_both_loops_agree(self) -> None:
        adam = {"optimizer": "adam", "eta": 0.01}
        taught: dict[str, Any] = {"backward_initialization": "glorot"}
        cases: tuple[tuple[Callable[[], GLEPopulation], dict[str, Any]], ...] = (
            (population, {}), (population, {"momentum": 0.9, "nesterov": True, "chunk_steps": 5, "threads": 1}),
            (population, {**adam, "shuffle": True, "hold": 3, "seed": 8, "chunk_steps": 5}),
            (population, {"shuffle": True, "seed": -2**70}), (population, {"shuffle": True, "seed": 2**192 - 2}),
            (population, {"repeat": 3, "chunk_steps": 7, "reset_each_epoch": False, "weight_decay": 0.1}),
            (population, {**adam, "validation": self.held, "patience": 1, "restore_best": True}),
            (population, {"validation": self.held, "repeat": 2, "min_delta": 0.001, "patience": 2, "threads": 3}),
            (timed, {"validation": self.held, "restore_best": True, "momentum": 0.5}),
            (lambda: population(**taught), {"eta_backward": 0.02, "pal_noise": 0.05, "pal_rate": 0.1, "pal_seed": 3}),
        )
        for build, first in cases:
            ours, theirs = build(), build()
            settings: dict[str, Any]
            for settings in (first, {"momentum": 0.5}, {}):
                with self.subTest(first=first, settings=settings):
                    native, calls = self.fits(ours, self.inputs, self.targets, **settings)
                    python, none = self.python_fits(theirs, self.inputs, self.targets, **settings)
                    self.assertEqual((calls, none), (1, 0))
                    self.assertEqual((list(native), native.validation, native.best_epoch),
                                     (list(python), python.validation, python.best_epoch))
                    self.assertEqual(len(native.seconds), len(native))
                    self.assertEqual(ours.state_dicts(), theirs.state_dicts())
            self.assertEqual(*(model.train(self.inputs, self.targets, eta=0.01, momentum=0.5, **TIMING)
                               for model in (ours, theirs)))
            self.assertEqual(ours.state_dicts(), theirs.state_dicts())

    def test_separate_sequences_agree_with_one_buffer(self) -> None:
        size = FRAMES * BATCH
        parts = [[memoryview(array("f", values.tobytes() and values.cast("B").cast("f")[place * size * width:
                                                                                      (place + 1) * size * width]))
                  .cast("B").cast("f", (FRAMES, BATCH, width)) for place in range(NETWORKS)]
                 for values, width in ((self.inputs, WIDTHS[0]), (self.targets, WIDTHS[-1]))]
        whole, separate = population(), population()
        self.assertEqual(self.fits(whole, self.inputs, self.targets), self.fits(separate, *parts))
        self.assertEqual(whole.state_dicts(), separate.state_dicts())

    def test_python_takes_what_the_library_lacks(self) -> None:
        mixed = GLEPopulation([MultilayerGLE.from_widths(BATCH, WIDTHS, seed=place, output_activation=kind)
                               for place, kind in enumerate(("linear", "tanh", "linear", "tanh", "linear"))])
        own = population()
        own.train = own.train
        for model in (mixed, own):
            history, calls = self.fits(model, self.inputs, self.targets)
            self.assertEqual(calls, 0)
            self.assertTrue(history)
        wrong: dict[str, Any]
        for wrong, error in (({"threads": 0}, ValueError), ({"eta_tau": 0.1}, TypeError), ({"momentum": 2.0}, ValueError),
                             ({"vectorized": True}, TypeError)):
            with self.subTest(wrong), self.assertRaises(error):
                self.fits(population(), self.inputs, self.targets, **wrong)

    def test_divergence_is_reported_alike(self) -> None:
        messages = []
        for fits in (self.fits, self.python_fits):
            model = population()
            with self.assertRaises(FloatingPointError) as raised:
                fits(model, self.inputs, self.targets, epochs=400, eta=60.0)
            messages.append((str(raised.exception), model.state_dicts()[0]["steps"]))
        self.assertEqual(*messages)


if __name__ == "__main__":
    unittest.main()
