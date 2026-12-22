"""The library's networks against `MultilayerGLE`, bit for bit. Run it with `make test-library`."""

import ctypes
import tempfile
import unittest
from array import array
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_double,
    c_float,
    c_int32,
    c_size_t,
    c_uint32,
    c_uint64,
)
from pathlib import Path
from random import Random

from elisa_learn import MultilayerGLE
from elisa_learn._layers import _ACTIVATIONS
from elisa_learn._library_binding import functions

BUILD = Path(__file__).resolve().parents[2] / "build"
SHAPE, STORAGE, FORMAT, SETTING = 1, 6, 7, 11
TIMING = {"dt": 0.1, "tau_m": 0.4, "tau_r": 0.3}


class Rule(Structure):
    _fields_ = [*((name, c_double) for name in ("dt", "tau_m", "tau_r", "eta", "weight_decay", "momentum",
                                                "second_decay", "epsilon")),
                *((name, c_uint32) for name in ("nesterov", "adam", "threads", "reserved"))]


COUNTS = (POINTER(c_uint64), c_size_t)
REALS = (POINTER(c_float), c_size_t)
LOSS = (POINTER(c_double), c_size_t)
SIGNATURES = {
    "describe": (*COUNTS, c_uint64, *COUNTS, *COUNTS, c_uint64),
    "begin": (*COUNTS, *REALS, c_uint64),
    "rest": (*COUNTS, *REALS),
    "train": (*COUNTS, *REALS, POINTER(Rule), *REALS, *REALS, *LOSS),
    "evaluate": (*COUNTS, *REALS, POINTER(Rule), *REALS, *REALS, *LOSS),
    "predict": (*COUNTS, *REALS, POINTER(Rule), *REALS, *REALS),
    "save": (*COUNTS, *REALS, c_char_p),
    "saved": (c_char_p, *COUNTS, *COUNTS),
    "load": (*COUNTS, *REALS, c_char_p),
}


def counts_of(values: list[int]) -> tuple[ctypes.Array, int]:
    return (c_uint64 * len(values))(*values), len(values)


def frames(seed: int, count: int) -> array:
    draw = Random(seed)
    return array("f", (draw.uniform(-1, 1) for _ in range(count)))


def lent(values: array) -> tuple[ctypes.Array, int]:
    return (c_float * len(values)).from_buffer(values), len(values)


class Native:
    """A network of the library, as a C program would keep it."""

    def __init__(self, batch: int, widths: tuple[int, ...], activations: list[int], moments: int) -> None:
        self.call = functions("network_", SIGNATURES, c_int32)
        sizes = functions("network_", {"counts": (c_uint64,), "cells": COUNTS}, c_uint64)
        self.counts, self.length = counts_of([0] * sizes["counts"](len(activations)))
        self.described = self.call["describe"](self.counts, self.length, batch, *counts_of(list(widths)),
                                               *counts_of(activations), moments)
        self.size = sizes["cells"](self.counts, self.length)
        self.cells = (c_float * self.size)()
        self.lent = (self.counts, self.length, self.cells, self.size)

    def measured(self, name: str, rule: Rule, inputs: array, targets: array) -> float:
        loss = c_double()
        status = self.call[name](*self.lent, byref(rule), *lent(inputs), *lent(targets), byref(loss), 1)
        assert status == 0, status
        return loss.value

    def layers(self) -> list[dict[str, list[float]]]:
        """Each layer's parts in the names a checkpoint of `MultilayerGLE` gives them."""
        batch, depth, _, _, moments = self.counts[:5]
        widths, start, found = self.counts[5:6 + depth], 0, []
        for width, outputs in zip(widths, widths[1:]):
            rows, weights = batch * outputs, width * outputs
            sizes = {"weights": weights, "bias": outputs, "soma": rows, "error_state": rows, "rates": rows, "errors": rows,
                     "feedback": batch * width, "velocity": (weights + outputs) * (moments > 0),
                     "second_moment": (weights + outputs) * (moments > 1)}
            parts = {}
            for name, size in sizes.items():
                parts[name] = self.cells[start:start + size]
                start += size
            found.append(parts)
        return found


class NetworkLibraryTest(unittest.TestCase):
    def assert_same(self, native: Native, network: MultilayerGLE) -> None:
        state = network.state_dict()
        self.assertEqual(native.counts[2], state["steps"])
        for mine, theirs in zip(native.layers(), state["layers"], strict=True):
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
        for batch, widths, activations, moments, ours, theirs in cases:
            with self.subTest(widths=widths, activations=activations):
                network = MultilayerGLE.from_widths(batch, widths, activation=activations[0],
                                                    output_activation=activations[-1], seed=7)
                for layer, activation in zip(network.layers, activations):
                    layer.activation = activation
                native = Native(batch, widths, [_ACTIVATIONS.index(name) for name in activations], moments)
                self.assertEqual(native.described, 0)
                self.assertEqual(native.call["begin"](*native.lent, 7), 0)
                self.assert_same(native, network)
                rule = Rule(**TIMING, eta=0.02, **ours)
                for chunk, steps in enumerate((3, 1, 8)):
                    inputs, targets = frames(chunk, steps * batch * widths[0]), frames(-chunk - 1, steps * batch * widths[-1])
                    views = (memoryview(inputs).cast("B").cast("f", (steps, batch, widths[0])),
                             memoryview(targets).cast("B").cast("f", (steps, batch, widths[-1])))
                    self.assertEqual(native.measured("evaluate", rule, inputs, targets),
                                     network.evaluate(*views, **TIMING, from_rest=True))
                    self.assertEqual(native.measured("train", rule, inputs, targets),
                                     network.train(*views, **TIMING, eta=0.02, **theirs))
                    self.assert_same(native, network)
                    rates = array("f", bytes(4 * len(targets)))
                    self.assertEqual(native.call["predict"](*native.lent, byref(rule), *lent(inputs), *lent(rates)), 0)
                    predicted = network.predict(views[0], **TIMING, from_rest=True)
                    self.assertEqual(rates.tobytes(), predicted.tobytes())
                self.assertEqual(native.call["rest"](*native.lent), 0)
                network.reset_state()
                self.assert_same(native, network)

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


if __name__ == "__main__":
    unittest.main()
