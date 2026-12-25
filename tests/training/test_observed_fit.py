"""What a fit does between its passes, in the library and in Python: scores, files, schedules, lines and callbacks."""

from __future__ import annotations

import contextlib
import gc
import io
import os
import signal
import tempfile
import threading
import unittest
from array import array
from collections.abc import Callable
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING, Any
from unittest import mock

from elisa_learn import (
    GLEPopulation,
    HeldOutScore,
    MultilayerGLE,
    accuracy,
    final_rates,
    reduce_on_plateau,
    warmup,
)
from elisa_learn.networks import _native_fit
from elisa_learn.networks._native_fit import LibraryFit

if TYPE_CHECKING:
    from elisa_learn import FitHistory
    from elisa_learn._types import Checkpoint, Dynamics, Losses

BATCH, WIDTHS, FRAMES, NETWORKS = 2, (3, 6, 2), 12, 3
TIMING: Dynamics = {"dt": 0.1, "tau_m": 0.4, "tau_r": 0.3}
ADAM: dict[str, Any] = {"optimizer": "adam", "eta": 0.02}
Model = Any


def frames(seed: int, width: int, *leading: int) -> memoryview[float]:
    draw = Random(seed)
    count = FRAMES * BATCH * width
    for size in leading:
        count *= size
    values = array("f", (draw.uniform(-1, 1) for _ in range(count)))
    return memoryview(values).cast("B").cast("f", (*leading, FRAMES, BATCH, width))


def network() -> MultilayerGLE:
    return MultilayerGLE.from_widths(BATCH, WIDTHS, seed=5)


def population() -> GLEPopulation:
    return GLEPopulation.from_widths(NETWORKS, BATCH, WIDTHS, seed=5)


def states(model: Model) -> Checkpoint | list[Checkpoint]:
    return model.state_dicts() if isinstance(model, GLEPopulation) else model.state_dict()


def told(history: FitHistory[Any]) -> tuple[Any, ...]:
    return list(history), history.validation, history.scores, history.best_epoch


class ObservedFitTest(unittest.TestCase):
    kinds: tuple[tuple[Callable[[], Model], tuple[int, ...]], ...] = ((network, ()), (population, (NETWORKS,)))

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def lessons(self, leading: tuple[int, ...]) -> tuple[Any, Any, Any]:
        return (frames(1, WIDTHS[0], *leading), frames(2, WIDTHS[-1], *leading),
                (frames(3, WIDTHS[0], *leading), frames(4, WIDTHS[-1], *leading)))

    def fit(self, model: Model, leading: tuple[int, ...], *, native: bool = True, **settings: Any) -> FitHistory[Any]:
        """Fit in the library, or in Python, and check which of them took the passes."""
        inputs, targets, _ = self.lessons(leading)
        forced = contextlib.nullcontext() if native else mock.patch.multiple(
            _native_fit, native_fit=mock.Mock(return_value=None), population_fit=mock.Mock(return_value=None))
        with forced, mock.patch.object(LibraryFit, "run", autospec=True, side_effect=LibraryFit.run) as run:
            history = model.fit(inputs, targets, **{**TIMING, "epochs": 9, "eta": 0.05, **settings})
            self.assertEqual(run.call_count, native)
        return history

    def assert_alike(self, settings: Callable[[Model, list[Any], tuple[int, ...]], dict[str, Any]]) -> None:
        """Fit both ways with the same settings, and compare everything that a program can see."""
        for build, leading in self.kinds:
            seen = []
            for native in (True, False):
                model, heard = build(), []
                history = self.fit(model, leading, native=native, **settings(model, heard, leading))
                seen.append((told(history), states(model), heard, len(history.seconds)))
            with self.subTest(build.__name__):
                self.assertEqual(*seen)

    def test_a_callback_sees_and_changes_the_networks(self) -> None:
        def settings(model: Model, heard: list[Any], leading: tuple[int, ...]) -> dict[str, Any]:
            def callback(epoch: int, loss: Losses) -> bool:
                heard.append((epoch, loss, states(model)))
                if epoch == 2:
                    model.set_eta_scale(0, 0.0)
                if epoch == 4:
                    model.reset_state()
                    earlier = heard[1][2]
                    (model.load_state_dicts if leading else model.load_state_dict)(earlier)
                return epoch < 7

            return {**ADAM, "callback": callback, "reset_each_epoch": False, "validation": self.lessons(leading)[2],
                    "restore_best": True}

        self.assert_alike(settings)

    @staticmethod
    def scripted(given: list[float], validation: object) -> Callable[..., dict[str, Any]]:
        """The settings of a fit whose passes score what `given` lists."""
        def settings(model: Model, heard: list[Any], leading: tuple[int, ...]) -> dict[str, Any]:
            scores = iter(given)

            def score(scored: Model) -> float | list[float]:
                heard.append((scored is model, states(scored)))
                value = next(scores)
                return [value] * NETWORKS if leading else value

            return {"score": score, "patience": 3, "restore_best": True, "validation": validation(leading)[2],
                    "epochs": len(given), "min_delta": 0.05}

        return settings

    def test_a_score_picks_the_best_pass(self) -> None:
        self.assert_alike(self.scripted([0.1, 0.3, 0.9, 0.5, 0.4, 0.8], self.lessons))
        odd = self.scripted([float("nan"), float("-inf"), 2.0, float("inf"), 5.0, 6.0], self.lessons)
        for native in (True, False):
            model = network()
            history = self.fit(model, (), native=native, **{**odd(model, [], ()), "patience": None})
            self.assertEqual(history.best_epoch, 3)

    def test_the_library_scores_as_the_measures_do(self) -> None:
        draw = Random(8)
        labels = [[draw.randrange(WIDTHS[-1]) for _ in range(7)] for _ in range(NETWORKS)]
        rows = [[[draw.uniform(-1, 1) for _ in range(WIDTHS[-1])] for _ in range(8)] for _ in range(NETWORKS)]
        for measure in ("accuracy", "balanced_accuracy", "cross_entropy", "roc_auc", "mean_squared_error",
                        "mean_absolute_error", "r2_score"):
            answers = rows if measure in ("mean_squared_error", "mean_absolute_error", "r2_score") else labels

            def settings(model: Model, heard: list[Any], leading: tuple[int, ...], measure: str = measure,
                         answers: list[Any] = answers) -> dict[str, Any]:
                score = HeldOutScore(measure, self.lessons(leading)[2][0], answers if leading else answers[0], hold=3)
                return {**ADAM, "score": score, "restore_best": True, "patience": 4, "repeat": 2}

            with self.subTest(measure):
                self.assert_alike(settings)
        held = self.lessons(())[2][0]

        def held_out_accuracy(scored: MultilayerGLE) -> float:
            return accuracy(final_rates(scored.predict(held, from_rest=True, **TIMING), 3, 7), labels[0])

        ours, theirs = network(), network()
        self.assertEqual(told(self.fit(ours, (), score=HeldOutScore("accuracy", held, labels[0], hold=3))),
                         told(self.fit(theirs, (), score=held_out_accuracy)))

    def test_scores_refuse_what_does_not_fit(self) -> None:
        held = self.lessons(())[2][0]
        for wrong, error in ((lambda: HeldOutScore("beauty", held, [0]), "unknown measure"),
                             (lambda: HeldOutScore("accuracy", held, [0], hold=0), "at least 1")):
            with self.assertRaisesRegex(ValueError, error):
                wrong()
        for score, error in ((HeldOutScore("accuracy", held, [2]), "outside 0 to 1"),
                             (HeldOutScore("accuracy", held, []), "answers"),
                             (HeldOutScore("accuracy", held, [0] * 25), "expected 1 to 24"),
                             (HeldOutScore("accuracy", held, [0], hold=5), "whole number"),
                             (HeldOutScore("top_k_accuracy", held, [0], k=3), "k must lie"),
                             (HeldOutScore("r2_score", held, [[1.0]]), "2 values")):
            with self.subTest(error), self.assertRaisesRegex(ValueError, error):
                network().fit(*self.lessons(())[:2], epochs=2, eta=0.1, score=score, **TIMING)

    def test_schedules_and_lines(self) -> None:
        def adaptive(model: Model, heard: list[Any], leading: tuple[int, ...]) -> dict[str, Any]:
            return {"schedule": warmup(reduce_on_plateau(0.08, patience=1), 3), "validation": self.lessons(leading)[2]}

        def own(model: Model, heard: list[Any], leading: tuple[int, ...]) -> dict[str, Any]:
            def schedule(epoch: int) -> float:
                heard.append((epoch, states(model)))
                return 0.1 / (epoch + 1)

            schedule.observe = heard.append
            return {"schedule": schedule}

        self.assert_alike(adaptive)
        self.assert_alike(own)
        lines = []
        for native in (True, False):
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                self.fit(network(), (), native=native, verbose=True, validation=self.lessons(())[2])
            lines.append([line.rsplit(",", 1)[0] for line in printed.getvalue().splitlines()])
        self.assertEqual(*lines)
        self.assertEqual(len(lines[0]), 9)

    def test_a_refused_rate_says_what_train_says(self) -> None:
        messages = []
        for native in (True, False):
            with self.assertRaises(ValueError) as refused:
                self.fit(network(), (), native=native, schedule=lambda epoch: 0.1 if epoch < 2 else float("nan"))
            messages.append(str(refused.exception))
        self.assertEqual(*messages)

    def test_checkpoints_hold_the_best_or_the_last_pass(self) -> None:
        path = self.folder / "kept"

        def kept(model: Model, leading: tuple[int, ...], judged: bool) -> object:
            after: list[Any] = []
            history = self.fit(model, leading, checkpoint=path, validation=self.lessons(leading)[2] if judged else None,
                               callback=lambda epoch, loss: after.append(states(model)), **ADAM)
            return after[history.best_epoch if judged else -1]

        for build, leading in self.kinds:
            for judged in (False, True):
                model = build()
                with self.subTest(build.__name__, judged=judged):
                    self.assertEqual(kept(model, leading, judged), states(type(model).load(path)))
                    # The library writes what `save` writes, to the byte.
                    written = path.read_bytes()
                    type(model).load(path).save(path)
                    self.assertEqual(path.read_bytes(), written)

        def spoil(model: MultilayerGLE) -> float:
            model.layers[0].bias[0] = float("inf")
            return 1.0

        with self.assertRaisesRegex(ValueError, "infinite or not a number"):
            self.fit(network(), (), checkpoint=path, score=spoil)
        with self.assertRaises(OSError):
            self.fit(network(), (), checkpoint=self.folder / "nowhere" / "kept")
        self.assertEqual(os.listdir(self.folder), ["kept"])

    def test_a_resumed_fit_ends_as_one_that_never_stopped(self) -> None:
        for build, leading in self.kinds:
            def settings(leading: tuple[int, ...] = leading) -> dict[str, Any]:
                return {**ADAM, "validation": self.lessons(leading)[2], "restore_best": True, "patience": 4, "shuffle": True,
                        "hold": 2, "seed": 3, "schedule": reduce_on_plateau(0.02, patience=1)}

            whole = build()
            expected = self.fit(whole, leading, **settings())
            path = self.folder / build.__name__

            def stop(epoch: int, loss: Losses) -> None:
                if epoch == 3:
                    raise InterruptedError

            with self.assertRaises(InterruptedError):
                self.fit(build(), leading, resume=path, callback=stop, **settings())
            again = build()
            history = self.fit(again, leading, resume=path, **settings())
            with self.subTest(build.__name__):
                self.assertEqual(told(history), told(expected))
                self.assertEqual(states(again), states(whole))
                # A fit that is over has nothing left to do.
                finished = build()
                self.assertEqual(told(self.fit(finished, leading, resume=path, **settings())), told(expected))
                self.assertEqual(states(finished), states(whole))

    def test_a_fit_resumes_for_more_passes_but_not_from_another(self) -> None:
        path, whole, longer = self.folder / "fit", network(), network()
        self.fit(longer, (), epochs=4, resume=path)
        self.assertEqual(told(self.fit(longer, (), resume=path)), told(self.fit(whole, ())))
        self.assertEqual(states(longer), states(whole))
        wrong: dict[str, Any]
        for wrong in ({"epochs": 5}, {"validation": self.lessons(())[2]}, {"momentum": 0.5}):
            with self.subTest(wrong), self.assertRaisesRegex(ValueError, "damaged or is not"):
                self.fit(network(), (), resume=path, **wrong)
        damaged = bytearray(path.read_bytes())
        damaged[70] ^= 1
        path.write_bytes(damaged)
        with self.assertRaisesRegex(ValueError, "damaged or is not"):
            self.fit(network(), (), resume=path)
        with self.assertRaisesRegex(ValueError, "the library takes"):
            self.fit(network(), (), native=False, resume=path)

    def test_a_fit_that_cannot_be_kept_says_why_before_it_begins(self) -> None:
        def own(model: Model) -> Model:
            model.train = model.train  # type: ignore[method-assign]
            return model

        seen: list[int] = []
        other: dict[str, Any]
        for model, other, reason in ((own(network()), {}, "train is not"), (network(), {"epochs": 0}, "no passes"),
                                     (network(), {"eta_backwards": 0.1}, "no setting eta_backwards"),
                                     (network(), {"momentum": 2.0}, "momentum")):
            with self.subTest(reason), self.assertRaisesRegex(ValueError, reason):
                self.fit(model, (), resume=self.folder / "fit", callback=lambda epoch, _: seen.append(epoch), **other)
        self.assertEqual((seen, os.listdir(self.folder)), ([], []))

    def test_a_callback_that_adds_parts_hands_the_fit_to_python(self) -> None:
        def settings(model: Model, heard: list[Any], leading: tuple[int, ...]) -> dict[str, Any]:
            def callback(epoch: int, loss: Losses) -> None:
                heard.append((epoch, loss))
                if epoch == 5:
                    if leading:
                        # Moments that a population did not have.
                        model.load_state_dicts([{**state, "layers": [
                            {**layer, "velocity": [0.5] * (len(layer["weights"]) + len(layer["bias"]))} for layer in state["layers"]]}
                                                for state in model.state_dicts()])
                        return
                    layer = model.layers[0]
                    layer.plasticity = array("f", [0.5]) * (len(layer.weights) + len(layer.bias))

            return {"callback": callback, "validation": self.lessons(leading)[2], "restore_best": True, "patience": 3}

        self.assert_alike(settings)

    def raised(self, native: bool) -> tuple[Any, Any]:
        """What a callback raised, with the name of its thread, and the network it left."""
        model = network()

        def callback(epoch: int, loss: float) -> None:
            if epoch == 3:
                model.layers[0].bias[0] = 7.0
                raise KeyError(threading.current_thread().name)

        with self.assertRaises(KeyError) as caught:
            self.fit(model, (), native=native, callback=callback)
        return caught.exception.args, model.state_dict()

    def test_what_a_callback_raises_ends_the_fit_and_keeps_the_network(self) -> None:
        expected = self.raised(False)
        self.assertEqual(self.raised(True), expected)
        found: list[Any] = []
        thread = threading.Thread(target=lambda: found.append(self.raised(True)), name="own")
        thread.start()
        thread.join()
        self.assertEqual(found, [(("own",), expected[1])])

    def test_a_signal_ends_an_observed_fit(self) -> None:
        def stop(number: int, frame: object) -> None:
            raise InterruptedError

        if not hasattr(signal, "setitimer"):
            self.skipTest("no timers here")
        # Python drops what a signal raises while it collects garbage, such as that of other tests.
        gc.collect()
        gc.disable()
        self.addCleanup(gc.enable)
        for native, wait in ((True, 0.1), *((False, 0.01 + 0.0007 * turn) for turn in range(20))):
            model, seen, previous = network(), [], signal.signal(signal.SIGALRM, stop)
            try:
                signal.setitimer(signal.ITIMER_REAL, wait)
                with self.subTest(native=native, wait=wait), self.assertRaises(InterruptedError):
                    self.fit(model, (), native=native, epochs=1_000_000, eta=1e-6, callback=lambda epoch, loss: seen.append(epoch))
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, previous)
            self.assertEqual(model.state_dict()["steps"] % FRAMES, 0)
            self.assertGreaterEqual(model.state_dict()["steps"] // FRAMES, len(seen))


if __name__ == "__main__":
    unittest.main()
