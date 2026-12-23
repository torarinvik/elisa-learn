"""The library's networks against `MultilayerGLE`, bit for bit. Run it with `make test-library`."""

from __future__ import annotations

import ctypes
import os
import tempfile
import threading
import unittest
from array import array
from collections.abc import Sequence
from ctypes import byref, c_double, c_float, c_int32, c_uint64
from pathlib import Path
from random import Random
from time import process_time_ns, thread_time_ns
from typing import TYPE_CHECKING, Any, Union
from unittest import mock

from elisa_learn import DenseGLE, MultilayerGLE
from elisa_learn._layers import _ACTIVATIONS
from elisa_learn._library_binding import functions
from elisa_learn.networks import (
    Cancellation,
    DenseNetwork,
    DensePopulation,
    FitStopped,
    NetworkError,
)
from elisa_learn.networks._dense_network import (
    _COUNTS,
    PARTS,
    SIGNATURES,
    Rule,
    _functions,
)

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics

    # What the library's own calls and a network's arrays both give.
    Cells = Union[Sequence[Any], ctypes.Array[Any]]

BUILD = Path(__file__).resolve().parents[2] / "build"
SHAPE, CANCELLED, STORAGE, FORMAT, SETTING, DIVERGED = 1, 5, 6, 7, 11, 12
TIMING: Dynamics = {"dt": 0.1, "tau_m": 0.4, "tau_r": 0.3}


def counts_of(values: list[int]) -> tuple[ctypes.Array, int]:
    return (c_uint64 * len(values))(*values), len(values)


def frames(seed: int, count: int) -> array[float]:
    draw = Random(seed)
    return array("f", (draw.uniform(-1, 1) for _ in range(count)))


def lent(values: array[float]) -> tuple[ctypes.Array, int]:
    return (c_float * len(values)).from_buffer(values), len(values)


class Native:
    """A network of the library, as a C program would keep it."""

    def __init__(self, batch: int, widths: tuple[int, ...], activations: list[int], moments: int) -> None:
        self.call = functions("network_", SIGNATURES, c_int32)
        sizes = functions("network_", {"counts": (c_uint64,), "cells": _COUNTS}, c_uint64)
        self.counts, self.length = counts_of([0] * sizes["counts"](len(activations)))
        self.described = self.call["describe"](self.counts, self.length, batch, *counts_of(list(widths)),
                                               *counts_of(activations), *counts_of([0] * len(activations)), moments)
        self.size = sizes["cells"](self.counts, self.length)
        self.cells = (c_float * self.size)()
        self.lent = (self.counts, self.length, self.cells, self.size)

    def measured(self, name: str, rule: Rule, inputs: array[float], targets: array[float]) -> float:
        loss = c_double()
        status = self.call[name](*self.lent, byref(rule), *lent(inputs), *lent(targets), byref(loss), 1)
        assert status == 0, status
        return loss.value


def layers_of(counts: Cells, cells: Cells) -> list[dict[str, list[float]]]:
    """Each layer's parts in the names a checkpoint of `MultilayerGLE` gives them, but for its learning-rate scale."""
    place, lent_counts, found = _functions()["place"], counts_of(list(counts)), (c_uint64 * 2)()
    layers = []
    for layer in range(counts[1]):
        parts = {}
        for number, name in enumerate(PARTS):
            assert place(*lent_counts, layer, number, found, 2) == 0
            parts[name] = list(cells[found[0]:found[0] + found[1]])
        assert parts.pop("eta_scale") == [1.0]
        layers.append(parts)
    return layers


def shaped(values: array[float], batch: int, width: int) -> memoryview[float]:
    return memoryview(values).cast("B").cast("f", (len(values) // (batch * width), batch, width))


class NetworkLibraryTest(unittest.TestCase):
    def assert_same(self: unittest.TestCase, counts: Cells, cells: Cells, network: MultilayerGLE) -> None:
        state = network.state_dict()
        self.assertEqual(counts[2], state["steps"])
        for mine, theirs in zip(layers_of(counts, cells), state["layers"], strict=True):
            for name, values in mine.items():
                expected = theirs.get(name)
                if expected is None:
                    self.assertFalse(any(values), name)
                else:
                    self.assertEqual(values, list(expected), name)

    def test_networks_learn_as_in_python(self) -> None:
        adam = {"momentum": 0.9, "adam": 1, "second_decay": 0.999, "epsilon": 1e-8}
        cases = (
            (2, (3, 5, 2), ("tanh", "linear"), 0, {}, {}),
            (1, (4, 3), ("linear",), 0, {"weight_decay": 0.1}, {"weight_decay": 0.1}),
            (3, (6, 9, 7, 4), ("relu", "elu", "softmax"), 1, {"momentum": 0.8}, {"momentum": 0.8}),
            (2, (5, 8, 3), ("logistic", "softplus"), 1, {"momentum": 0.5, "nesterov": 1},
             {"momentum": 0.5, "nesterov": True}),
            (4, (17, 33, 5), ("leaky_relu", "linear"), 2, adam, {"optimizer": "adam"}),
            (16, (128, 256, 10), ("tanh", "linear"), 2, {**adam, "threads": 4}, {"optimizer": "adam", "threads": 4}),
        )
        ours: dict[str, Any]
        theirs: dict[str, Any]
        for batch, widths, activations, moments, ours, theirs in cases:
            with self.subTest(widths=widths, activations=activations):
                network = MultilayerGLE.from_widths(batch, widths, activation=activations[0],
                                                    output_activation=activations[-1], seed=7)
                for layer, activation in zip(network.layers, activations):
                    layer.activation = activation
                native = Native(batch, widths, [_ACTIVATIONS.index(name) for name in activations], moments)
                self.assertEqual(native.described, 0)
                self.assertEqual(native.call["begin"](*native.lent, 7), 0)
                self.assert_same(native.counts, native.cells, network)
                rule = Rule(**TIMING, eta=0.02, **ours)
                for chunk, steps in enumerate((3, 1, 8)):
                    inputs, targets = frames(chunk, steps * batch * widths[0]), frames(-chunk - 1, steps * batch * widths[-1])
                    views = shaped(inputs, batch, widths[0]), shaped(targets, batch, widths[-1])
                    self.assertEqual(native.measured("evaluate", rule, inputs, targets),
                                     network.evaluate(*views, **TIMING, from_rest=True))
                    self.assertEqual(native.measured("train", rule, inputs, targets),
                                     network.train(*views, **TIMING, eta=0.02, **theirs))
                    self.assert_same(native.counts, native.cells, network)
                    rates = array("f", bytes(4 * len(targets)))
                    self.assertEqual(native.call["predict"](*native.lent, byref(rule), *lent(inputs), *lent(rates)), 0)
                    predicted = network.predict(views[0], **TIMING, from_rest=True)
                    self.assertEqual(rates.tobytes(), predicted.tobytes())
                self.assertEqual(native.call["rest"](*native.lent), 0)
                network.reset_state()
                self.assert_same(native.counts, native.cells, network)

    def test_a_saved_network_carries_on_as_if_it_had_not_stopped(self) -> None:
        rule = Rule(**TIMING, eta=0.02, momentum=0.9, adam=1, second_decay=0.999, epsilon=1e-8)
        kept, resumed = (Native(2, (3, 5, 2), [1, 0], 2) for _ in range(2))
        inputs, targets = frames(1, 4 * 2 * 3), frames(2, 4 * 2 * 2)
        kept.call["begin"](*kept.lent, 3)
        kept.measured("train", rule, inputs, targets)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "network"
            name = str(path).encode()
            self.assertEqual(kept.call["save"](*kept.lent, name), 0)
            layers, cells = c_uint64(), c_uint64()
            self.assertEqual(kept.call["saved"](name, byref(layers), 1, byref(cells), 1), 0)
            self.assertEqual((layers.value, cells.value), (2, kept.size))
            self.assertEqual(resumed.call["load"](*resumed.lent, name), 0)
            whole = path.read_bytes()
            for damaged in (b"", whole[:-1], whole[:70] + bytes([whole[70] ^ 1]) + whole[71:]):
                path.write_bytes(damaged)
                self.assertEqual(kept.call["saved"](name, byref(layers), 1, byref(cells), 1), FORMAT)
            self.assertEqual(kept.call["saved"](name + b"-missing", byref(layers), 1, byref(cells), 1), STORAGE)
            path.write_bytes(whole)
            smaller = Native(2, (3, 4, 2), [1, 0], 2)
            self.assertEqual(smaller.call["load"](*smaller.lent, name), FORMAT)
        self.assertEqual(kept.measured("train", rule, inputs, targets), resumed.measured("train", rule, inputs, targets))
        self.assertEqual(bytes(kept.cells), bytes(resumed.cells))
        self.assertEqual(kept.counts[:], resumed.counts[:])

    def test_refusals_leave_the_network_as_it_was(self) -> None:
        network = Native(2, (3, 5, 2), [1, 0], 1)
        network.call["begin"](*network.lent, 3)
        before = bytes(network.cells), network.counts[:]
        inputs, targets, loss = frames(1, 4 * 2 * 3), frames(2, 4 * 2 * 2), c_double()
        wrong = ({"dt": 0.0}, {"tau_m": 0.05}, {"tau_r": float("nan")}, {"eta": 1e300}, {"weight_decay": -1.0},
                 {"weight_decay": 100.0}, {"momentum": 1.0}, {"nesterov": 1}, {"adam": 1, "epsilon": 1e-8})
        for change in wrong:
            rule = Rule(**{**TIMING, "eta": 0.02, **change})
            status = network.call["train"](*network.lent, byref(rule), *lent(inputs), *lent(targets), byref(loss), 1)
            self.assertEqual(status, SETTING, change)
        rule = Rule(**TIMING, eta=0.02)
        for given, wanted in ((inputs[1:], targets), (inputs, targets[2:]), (inputs[:0], targets[:0] or targets)):
            pair = (*((None, 0) if not given else lent(given)), *lent(wanted))
            self.assertEqual(network.call["train"](*network.lent, byref(rule), *pair, byref(loss), 1), SHAPE)
        self.assertEqual((bytes(network.cells), network.counts[:]), before)
        for widths, activations, moments, status in (((3, 0, 2), [1, 0], 0, SHAPE), ((3, 5, 2), [4, 0], 0, SETTING),
                                                     ((3, 5, 2), [1, 8], 0, SETTING), ((3, 5, 2), [1, 0], 3, SHAPE),
                                                     ((3, 5), [1, 0], 0, SHAPE), ((2**32 - 1,) * 3, [1, 0], 0, SHAPE)):
            self.assertEqual(Native(2, widths, activations, moments).described, status, (widths, activations, moments))


class FittingTest(unittest.TestCase):
    BATCH, WIDTHS, FRAMES = 2, (3, 6, 2), 12

    def lessons(self, seed: int) -> tuple[array, array]:
        return (frames(seed, self.FRAMES * self.BATCH * self.WIDTHS[0]),
                frames(seed + 100, self.FRAMES * self.BATCH * self.WIDTHS[-1]))

    def network(self, optimizer: str = "sgd") -> DenseNetwork:
        return DenseNetwork(self.BATCH, self.WIDTHS, ("tanh", "linear"), seed=5, optimizer=optimizer)

    def test_a_fit_takes_the_passes_python_takes(self) -> None:
        rates = [0.05 * 0.9 ** epoch for epoch in range(8)]
        cases: tuple[tuple[str, bool, dict[str, Any]], ...] = (
            ("sgd", False, {}),
            ("momentum", False, {"chunk_steps": 5, "reset_each_epoch": False}),
            ("adam", False, {"shuffle": True, "hold": 3, "seed": 9, "chunk_steps": 7}),
            ("sgd", False, {"repeat": 3, "chunk_steps": 8}),
            ("sgd", True, {"repeat": 2, "shuffle": True, "hold": 2, "seed": 4}),
            ("adam", True, {"patience": 2, "restore_best": True}),
            ("momentum", True, {"patience": 1, "min_delta": 0.01}),
            ("sgd", True, {"restore_best": True, "shuffle": True, "seed": 1, "chunk_steps": 1}),
        )
        inputs, targets = self.lessons(1)
        held = self.lessons(2)
        shapes = [(self.BATCH, self.WIDTHS[0]), (self.BATCH, self.WIDTHS[-1])]
        settings: dict[str, Any]
        for optimizer, validated, settings in cases:
            with self.subTest(optimizer=optimizer, settings=settings):
                ours = self.network(optimizer)
                theirs = MultilayerGLE.from_widths(self.BATCH, self.WIDTHS, activation="tanh",
                                                   output_activation="linear", seed=5)
                fitted = ours.fit(inputs, targets, rates=rates, validation=held if validated else None, **settings,
                                  **TIMING)
                views = [shaped(values, *shape) for values, shape in zip((inputs, targets, *held), shapes * 2)]
                how = {"sgd": {}, "momentum": {"momentum": 0.9}, "adam": {"optimizer": "adam"}}[optimizer]
                history = theirs.fit(*views[:2], epochs=len(rates), eta=0.0, schedule=rates.__getitem__,
                                     validation=tuple(views[2:]) if validated else None, **settings, **how, **TIMING)
                self.assertEqual(list(fitted.losses), list(history))
                self.assertEqual(list(fitted.validation), list(history.validation))
                self.assertEqual(fitted.best_epoch, history.best_epoch)
                self.assert_same(ours, theirs)

    def assert_same(self, ours: DenseNetwork, theirs: MultilayerGLE) -> None:
        NetworkLibraryTest.assert_same(self, ours._counts, ours._cells, theirs)

    @unittest.skipIf(os.environ.get("CI"), "measures CPU time, which a shared machine does not do evenly")
    def test_a_long_fit_spends_under_one_percent_of_its_time_in_python(self) -> None:
        # Python takes about a millisecond however long the fit is, so the fit must last more than a few tenths of a second.
        batch, widths, passes = 8, (32, 64, 10), 400
        inputs, targets = (shaped(frames(seed, 100 * batch * width), batch, width) for seed, width in ((1, 32), (2, 10)))
        library, native = _functions()["fit"], 0

        def timed(*arguments: Any) -> int:
            nonlocal native
            started = thread_time_ns()
            status = library(*arguments)
            native += thread_time_ns() - started
            return status

        fits = {"DenseNetwork": lambda: DenseNetwork(batch, widths, ("tanh", "linear")).fit(
                    inputs.cast("B").cast("f"), targets.cast("B").cast("f"), rates=[1e-3] * passes, threads=1, **TIMING),
                "MultilayerGLE": lambda: MultilayerGLE.from_widths(batch, widths).fit(
                    inputs, targets, epochs=passes, eta=1e-3, threads=1, **TIMING)}
        for name, fit in fits.items():
            with self.subTest(name), mock.patch.dict(_functions(), fit=timed):
                native, started = 0, process_time_ns()
                fit()
                whole = process_time_ns() - started
                self.assertGreater(native, 0)
                self.assertLess((whole - native) / whole, 0.01)

    def test_the_network_is_saved_and_described(self) -> None:
        network = self.network("adam")
        inputs, targets = self.lessons(1)
        network.fit(inputs, targets, rates=[0.01] * 2, **TIMING)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "network"
            network.save(path)
            loaded = DenseNetwork.load(path)
        self.assertEqual((loaded.batch, loaded.widths, loaded.activations, loaded.steps),
                         (self.BATCH, self.WIDTHS, ("tanh", "linear"), 2 * self.FRAMES))
        self.assertEqual(loaded.train(inputs, targets, eta=0.01, **TIMING),
                         network.train(inputs, targets, eta=0.01, **TIMING))
        self.assertEqual(loaded.predict(inputs, **TIMING).shape, (self.FRAMES, self.BATCH, self.WIDTHS[-1]))

    def test_layers_have_the_extras_they_are_given(self) -> None:
        extras = (("backward_weights",), ("tau_m", "tau_r", "learns_time_constants", "plasticity"))
        ours = DenseNetwork(self.BATCH, self.WIDTHS, ("tanh", "linear"), seed=5, extras=extras)
        feedback = DenseGLE.initialized(self.BATCH, 3, 6, activation="tanh", seed=5, backward_initialization="glorot")
        for name in ("weights", "backward_weights", "aligned_weights"):
            self.assertEqual(list(ours.part(0, name)), list(getattr(feedback, name)))
        inputs, targets = self.lessons(1)
        # Time constants have to be given first.
        with self.assertRaises(NetworkError) as refused:
            ours.train(inputs, targets, eta=0.05, **TIMING)
        self.assertEqual(refused.exception.status, SETTING)
        last = DenseGLE.initialized(self.BATCH, 6, 2, seed=6, tau_m=[0.5, 0.3], tau_r=[0.2, 0.4], learns_time_constants=True,
                                    plasticity=0.5, eta_scale=0.25)
        for name in ("tau_m", "tau_r", "plasticity"):
            ours.part(1, name)[:] = memoryview(getattr(last, name))
        ours.part(-1, "eta_scale")[0] = 0.25
        theirs = MultilayerGLE([feedback, last])
        rule: dict[str, Any] = {
            "eta": 0.05, "eta_backward": 0.02, "pal_noise": 0.05, "pal_rate": 0.1, "pal_seed": 9, "eta_tau": 0.01, **TIMING
        }
        views = shaped(inputs, self.BATCH, 3), shaped(targets, self.BATCH, 2)
        for _ in range(2):
            self.assertEqual(ours.train(inputs, targets, **rule), theirs.train(*views, **rule))
        self.assertEqual(ours.evaluate(inputs, targets, **TIMING), theirs.evaluate(*views, from_rest=True, **TIMING))
        self.assertEqual(bytes(ours.predict(inputs, **TIMING)), bytes(theirs.predict(views[0], from_rest=True, **TIMING)))
        with tempfile.TemporaryDirectory() as folder:
            ours.save(Path(folder) / "network")
            resumed = DenseNetwork.load(Path(folder) / "network")
        for position, layer in enumerate(theirs.layers):
            for name in PARTS:
                expected = getattr(layer, name)
                expected = [] if expected is None else [expected] if name == "eta_scale" else list(expected)
                self.assertEqual((list(ours.part(position, name)), list(resumed.part(position, name))), (expected,) * 2, name)
        for name, value in (("tau_m", 0.05), ("eta_scale", -1.0), ("plasticity", float("nan"))):
            before = ours.part(1, name)[0]
            ours.part(1, name)[0] = value
            with self.subTest(name), self.assertRaises(NetworkError):
                ours.train(inputs, targets, **rule)
            ours.part(1, name)[0] = before
        wrong: dict[str, Any]
        for wrong in ({"extras": (("tau",), ())}, {"extras": (("learns_time_constants",), ())}, {"extras": ((),)}):
            with self.subTest(wrong), self.assertRaises(ValueError):
                DenseNetwork(self.BATCH, self.WIDTHS, ("tanh", "linear"), **wrong)

    def test_a_population_learns_as_its_networks_do_alone(self) -> None:
        count, kinds = 3, ("tanh", "linear")
        inputs, targets = (array("f") for _ in range(2))
        lessons = [self.lessons(place) for place in range(count)]
        for given, wanted in lessons:
            inputs.extend(given)
            targets.extend(wanted)
        rule: dict[str, Any] = {"optimizer": "momentum", "extras": (("plasticity",), ())}
        together = DensePopulation(count, self.BATCH, self.WIDTHS, kinds, seed=5, **rule)
        alone = [DenseNetwork(self.BATCH, self.WIDTHS, kinds, seed=5 + 2 * place, **rule) for place in range(count)]
        self.assertEqual(len(together), count)
        for threads in (1, 4):
            settings: dict[str, Any] = {**TIMING, "eta": 0.05, "momentum": 0.5, "threads": threads}
            for name in ("evaluate", "train"):
                self.assertEqual(getattr(together, name)(inputs, targets, **settings),
                                 tuple(getattr(one, name)(*own, **settings) for one, own in zip(alone, lessons)))
            self.assertEqual(together.predict(inputs, **TIMING).tobytes(),
                             b"".join(bytes(one.predict(own[0], **TIMING)) for one, own in zip(alone, lessons)))
        fitted = together.fit(inputs, targets, rates=[0.05] * 4, chunk_steps=3, shuffle=True, **TIMING)
        each = [one.fit(*own, rates=[0.05] * 4, chunk_steps=3, shuffle=True, **TIMING) for one, own in zip(alone, lessons)]
        self.assertEqual(fitted.losses, list(zip(*(one.losses for one in each))))
        with tempfile.TemporaryDirectory() as folder:
            together.save(Path(folder) / "population")
            resumed = DensePopulation.load(Path(folder) / "population")
            with self.assertRaises(ValueError):
                DenseNetwork.load(Path(folder) / "population")
        self.assertEqual((len(resumed), resumed.steps), (count, together.steps))
        for place, one in enumerate(alone):
            for layer in range(2):
                for name in PARTS:
                    self.assertEqual(resumed.part(place, layer, name), one.part(layer, name), name)
        # Every network's own settings are checked, and every one needs frames.
        with self.assertRaises(NetworkError):
            together.train(inputs[:-self.BATCH * self.WIDTHS[0]], targets, eta=0.05, **TIMING)
        together.part(2, 0, "plasticity")[0] = -1.0
        with self.assertRaises(NetworkError):
            together.train(inputs, targets, eta=0.05, **TIMING)
        with self.assertRaises(ValueError):
            DensePopulation(0, self.BATCH, self.WIDTHS, kinds)

    def test_a_fit_stops_when_cancelled_or_diverged(self) -> None:
        inputs, targets = self.lessons(1)
        cancelled = Cancellation()
        cancelled.set()
        with self.assertRaises(FitStopped) as stopped:
            self.network().fit(inputs, targets, rates=[0.01], cancelled=cancelled, **TIMING)
        self.assertEqual((stopped.exception.status, len(stopped.exception.fitted.losses)), (CANCELLED, 0))
        later, network = Cancellation(), self.network()

        def cancel_once_begun() -> None:
            while network.steps < 2 * self.FRAMES:
                pass
            later.set()

        watcher = threading.Thread(target=cancel_once_begun)
        watcher.start()
        with self.assertRaises(FitStopped) as stopped:
            network.fit(inputs, targets, rates=[1e-6] * 1_000_000, cancelled=later, **TIMING)
        watcher.join()
        self.assertEqual(stopped.exception.status, CANCELLED)
        self.assertGreater(len(stopped.exception.fitted.losses), 0)
        huge = array("f", (3e38 for _ in targets))
        with self.assertRaises(FitStopped) as stopped:
            self.network().fit(inputs, huge, rates=[1.0] * 5, **TIMING)
        self.assertEqual(stopped.exception.status, DIVERGED)
        self.assertFalse(stopped.exception.fitted.losses[-1] < float("inf"))
        network, unknown = self.network(), array("f", (float("nan") for _ in targets))
        fitted = network.fit(inputs, targets, rates=[0.01] * 3, validation=(inputs, unknown), patience=2,
                             restore_best=True, **TIMING)
        self.assertEqual((len(fitted.losses), fitted.best_epoch, network.steps), (2, None, 2 * self.FRAMES))

    def test_a_fit_refuses_what_does_not_fit(self) -> None:
        inputs, targets = self.lessons(1)
        network = self.network()
        network.train(inputs, targets, eta=0.01, **TIMING)
        before = bytes(network._cells)
        wrong: tuple[tuple[int, dict[str, Any]], ...] = (
            (SHAPE, {"hold": 5}), (SHAPE, {"hold": 0}), (SHAPE, {"repeat": 0}), (SHAPE, {"patience": 1}),
            (SHAPE, {"restore_best": True}), (SHAPE, {"validation": (inputs[1:], targets)}),
            (SHAPE, {"validation": (array("f"), array("f"))}), (SETTING, {"min_delta": -1.0}),
            (SETTING, {"min_delta": float("nan")}), (SETTING, {"dt": 0.0}),
            (SETTING, {"rates": [0.01, float("nan")]}))
        for status, change in wrong:
            settings: dict[str, Any] = {"rates": [0.01], **TIMING, **change}
            with self.subTest(change=change), self.assertRaises(NetworkError) as refused:
                network.fit(inputs, targets, **settings)
            self.assertEqual(refused.exception.status, status)
        for change in ({"patience": -1}, {"chunk_steps": -1}):
            settings = {"rates": [0.01], **TIMING, **change}
            with self.subTest(change=change), self.assertRaises(ValueError):
                network.fit(inputs, targets, **settings)
        self.assertEqual(bytes(network._cells), before)
        with self.assertRaises(TypeError):
            network.train(array("d", inputs), targets, eta=0.01, **TIMING)


if __name__ == "__main__":
    unittest.main()
