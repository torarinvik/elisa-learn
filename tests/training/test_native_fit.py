"""`MultilayerGLE.fit` in the library against the same fit in Python, which takes what the library refuses."""

from __future__ import annotations

import signal
import threading
import unittest
from array import array
from collections.abc import Callable
from random import Random
from typing import TYPE_CHECKING, Any
from unittest import mock

from elisa_learn import DenseGLE, MultilayerGLE, cosine_decay, warmup
from elisa_learn.networks import _native_fit
from elisa_learn.networks._dense_network import _functions
from elisa_learn.networks._native_fit import NativeFit

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics

BATCH, WIDTHS, FRAMES = 2, (3, 6, 2), 12
TIMING: Dynamics = {"dt": 0.1, "tau_m": 0.4, "tau_r": 0.3}


def frames(seed: int, width: int, scale: float = 1.0) -> memoryview[float]:
    draw = Random(seed)
    values = array("f", (draw.uniform(-scale, scale) for _ in range(FRAMES * BATCH * width)))
    return memoryview(values).cast("B").cast("f", (FRAMES, BATCH, width))


def network() -> MultilayerGLE:
    return MultilayerGLE.from_widths(BATCH, WIDTHS, seed=5)


class OwnLayer(DenseGLE):
    """A layer the library does not know."""


class NativeFitTest(unittest.TestCase):
    inputs, targets = frames(1, WIDTHS[0]), frames(2, WIDTHS[-1])
    held = frames(3, WIDTHS[0]), frames(4, WIDTHS[-1])

    def fits(self, model: MultilayerGLE, *arguments: Any, **settings: Any) -> tuple[Any, int]:
        """The history of a fit, and how many native calls it took."""
        with mock.patch.object(NativeFit, "run", autospec=True, side_effect=NativeFit.run) as run:
            history = model.fit(*arguments, **{**TIMING, "epochs": 12, "eta": 0.05, **settings})
        return history, run.call_count

    def python_fits(self, model: MultilayerGLE, *arguments: Any, **settings: Any) -> tuple[Any, int]:
        """The same with every pass taken in Python."""
        with mock.patch.object(_native_fit, "native_fit", return_value=None):
            return self.fits(model, *arguments, **settings)

    def test_both_loops_agree(self) -> None:
        adam = {"optimizer": "adam", "eta": 0.01}
        cases: tuple[dict[str, Any], ...] = (
            {}, {"momentum": 0.9, "nesterov": True, "chunk_steps": 5}, {**adam, "shuffle": True, "hold": 3, "seed": 8},
            {"repeat": 3, "chunk_steps": 7, "reset_each_epoch": False}, {"weight_decay": 0.1, "threads": 2},
            {"schedule": warmup(cosine_decay(0.05, 5), 2)}, {**adam, "betas": (0.8, 0.99), "epsilon": 1e-6},
            {**adam, "validation": self.held, "patience": 1, "restore_best": True},
            {"validation": self.held, "repeat": 2, "min_delta": 0.01, "patience": 2},
        )
        for first in cases:
            for second in ({}, {"momentum": 0.5}, adam):
                with self.subTest(first=first, second=second):
                    ours, theirs = network(), network()
                    settings: dict[str, Any]
                    for settings in (first, second):
                        native, calls = self.fits(ours, self.inputs, self.targets, **settings)
                        python, none = self.python_fits(theirs, self.inputs, self.targets, **settings)
                        self.assertEqual((calls, none), (1, 0))
                        self.assertEqual((list(native), native.validation, native.best_epoch),
                                         (list(python), python.validation, python.best_epoch))
                        self.assertEqual(len(native.seconds), len(native))
                        self.assertEqual(ours.state_dict(), theirs.state_dict())
                    # What a network binds to its layers follows the moments the library started.
                    self.assertEqual(*(model.train(self.inputs, self.targets, eta=0.01, momentum=0.5, **TIMING)
                                       for model in (ours, theirs)))

    def test_layers_with_extras_agree(self) -> None:
        def taught(**options: Any) -> MultilayerGLE:
            return MultilayerGLE.from_widths(BATCH, WIDTHS, seed=5, **options)

        def timed(learns: bool) -> MultilayerGLE:
            source = network()
            return MultilayerGLE([DenseGLE(BATCH, layer.inputs, layer.outputs, layer.weights, activation=layer.activation,
                                           tau_m=[0.3 + 0.1 * place for place in range(layer.outputs)],
                                           tau_r=[0.2 + 0.05 * place for place in range(layer.outputs)] if learns else None,
                                           learns_time_constants=learns) for layer in source.layers])

        def scaled() -> MultilayerGLE:
            model = network()
            model.set_eta_scale(0, 0.5)
            model.set_plasticity(1, [0.0, 0.7])
            return model

        adam = {"optimizer": "adam", "eta": 0.01}
        cases: tuple[tuple[str, Callable[[], MultilayerGLE], dict[str, Any]], ...] = (
            ("scales", scaled, {"weight_decay": 0.1}), ("scales, Adam", scaled, adam), ("own times", lambda: timed(False), {}),
            ("learned times", lambda: timed(True), {"eta_tau": 0.01, "momentum": 0.5}),
            ("learned times at rest", lambda: timed(True), {"reset_each_epoch": False}),
            ("feedback", lambda: taught(backward_initialization="glorot"), {"eta_backward": 0.02}),
            ("alignment", lambda: taught(backward_initialization="glorot"),
             {"eta_backward": 0.02, "pal_noise": 0.05, "pal_rate": 0.1, "pal_seed": 3, "chunk_steps": 5}),
        )
        for name, build, settings in cases:
            with self.subTest(name):
                ours, theirs = build(), build()
                for _ in range(2):
                    plan: dict[str, Any] = {"validation": self.held, "restore_best": True, **settings}
                    native, calls = self.fits(ours, self.inputs, self.targets, **plan)
                    python, none = self.python_fits(theirs, self.inputs, self.targets, **plan)
                    self.assertEqual((calls, none), (1, 0))
                    self.assertEqual((list(native), native.validation), (list(python), python.validation))
                    self.assertEqual(ours.state_dict(), theirs.state_dict())

    def test_python_takes_what_the_library_lacks(self) -> None:
        history, calls = self.fits(MultilayerGLE([OwnLayer.initialized(BATCH, 3, 2)]), self.inputs, self.targets)
        self.assertEqual((len(history), calls), (12, 0))

    def test_wide_rows_sum_in_any_order_as_in_python(self) -> None:
        widths, steps, learned = (150, 96, 70, 2), 10, []
        inputs, targets = (memoryview(array("f", (draw.gauss(0, 1) for _ in range(steps * 24 * width))))
                           .cast("B").cast("f", (steps, 24, width)) for draw, width in ((Random(1), 150), (Random(2), 2)))
        for settings in ({"threads": 1}, {"threads": 3}, {"threads": 3, "optimizer": "adam", "chunk_steps": 4},
                         {"shuffle": True, "seed": 2**70, "validation": (inputs, targets), "restore_best": True}):
            with self.subTest(settings=settings):
                ours, theirs, plain = (MultilayerGLE.from_widths(24, widths, seed=5) for _ in range(3))
                plan: dict[str, Any] = {"epochs": 4, "eta": 0.01, **settings}
                native, calls = self.fits(ours, inputs, targets, vectorized=True, **plan)
                python, none = self.python_fits(theirs, inputs, targets, vectorized=True, **plan)
                self.fits(plain, inputs, targets, **plan)
                self.assertEqual((calls, none), (1, 0))
                self.assertEqual((list(native), native.validation), (list(python), python.validation))
                self.assertEqual(ours.state_dict(), theirs.state_dict())
                self.assertNotEqual(ours.state_dict(), plain.state_dict())
                learned.append(ours.state_dict())
        self.assertEqual(learned[0], learned[1])

    def test_the_library_shuffles_from_any_seed(self) -> None:
        for seed in (-3, 2**64 - 2, -2**64 + 2, 2**70 + 5, 2**128 - 3, -2**128 + 4, 3**500, -(2**320)):
            with self.subTest(seed=seed):
                ours, theirs = network(), network()
                native, calls = self.fits(ours, self.inputs, self.targets, shuffle=True, seed=seed)
                python, _ = self.python_fits(theirs, self.inputs, self.targets, shuffle=True, seed=seed)
                self.assertEqual((calls, list(native)), (1, list(python)))
                self.assertEqual(ours.state_dict(), theirs.state_dict())

    def test_refusals_say_what_python_says(self) -> None:
        for settings in ({"eta": float("nan")}, {"dt": 0.0}, {"optimizer": "none"}, {"momentum": 1.0}, {"threads": 0},
                         {"weight_decay": -1.0}, {"validation": (self.held[0], self.held[1][:4])},
                         {"targets": frames(2, WIDTHS[-1], 3e38), "eta": 1.0}):
            messages = []
            for fits in (self.fits, self.python_fits):
                given: dict[str, Any] = {"targets": self.targets, **settings}
                with self.subTest(settings=settings), self.assertRaises((ValueError, ArithmeticError)) as refused:
                    fits(network(), self.inputs, **given)
                messages.append(repr(refused.exception))
            self.assertEqual(*messages)

    def test_a_signal_ends_a_fit_and_keeps_what_was_learned(self) -> None:
        def stop(number: int, frame: object) -> None:
            raise InterruptedError

        if not hasattr(signal, "setitimer"):
            self.skipTest("no timers here")
        library = _functions()["fit"]

        def interrupted(*arguments: Any) -> int:
            signal.setitimer(signal.ITIMER_REAL, 0.5)
            return library(*arguments)

        model, previous = network(), signal.signal(signal.SIGALRM, stop)
        try:
            with mock.patch.dict(_functions(), fit=interrupted), self.assertRaises(InterruptedError):
                self.fits(model, self.inputs, self.targets, epochs=5_000_000, eta=1e-6)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
        self.assertGreater(model.state_dict()["steps"], 0)
        self.assertEqual(model.state_dict()["steps"] % FRAMES, 0)

    def test_other_threads_can_fit(self) -> None:
        models, reference = [network() for _ in range(3)], network()
        threads = [threading.Thread(target=model.fit, args=(self.inputs, self.targets),
                                    kwargs={**TIMING, "epochs": 12, "eta": 0.05}) for model in models]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.python_fits(reference, self.inputs, self.targets)
        for model in models:
            self.assertEqual(model.state_dict(), reference.state_dict())


if __name__ == "__main__":
    unittest.main()
