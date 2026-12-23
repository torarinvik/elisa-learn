"""The library's hierarchies and layers of changing width against Python's. Run it with `make test-library`."""

from __future__ import annotations

import math
import unittest
from array import array
from ctypes import Structure, byref, c_double, c_size_t, c_uint32, c_uint64
from random import Random
from typing import Any

from elisa_learn import MultilayerGLE
from elisa_learn._library_binding import library
from elisa_learn.networks._native_fit import dense_network_of
from elisa_learn.hierarchy import PredictiveHierarchy
from elisa_learn.plasticity import resized
from tests.interface.test_predictions import borrowed
from tests.interface.test_worlds import called

WIDTHS, ROWS, ROUNDS = (5, 4, 2), 3, 20
WEIGHTS, BIAS, VARIANCE, ACTIVITY, MISSES, SURPRISE = range(6)


class Rule(Structure):
    """`ElisaLearnHierarchyRule`."""

    _fields_ = [(name, c_double) for name in ("prior", "eta", "spread_rate", "floor")]


def many(name: str, *arguments: Any) -> int:
    """How many numbers a function of the library says there are."""
    count = getattr(library(), f"elisa_learn_{name}")
    count.restype = c_size_t
    return count(*arguments)


def floats(count: int) -> array[float]:
    return array("f", bytes(4 * count))


class HierarchyTest(unittest.TestCase):
    def test_library_explains_what_it_sees_as_python_does(self) -> None:
        generator = Random(2)
        rule = Rule(prior=0.5, eta=0.1, spread_rate=0.05, floor=1e-3)
        hierarchy = PredictiveHierarchy(WIDTHS, prior=rule.prior, rounds=ROUNDS, variance=0.7, floor=rule.floor, seed=6)
        counts = array("Q", bytes(8 * (len(WIDTHS) + 2)))
        called("hierarchy_describe", counts, c_uint64(ROWS), array("Q", WIDTHS))
        cells = floats(many("hierarchy_cells", *borrowed(counts)))
        called("hierarchy_begin", counts, cells, c_double(0.7), c_uint64(6))
        for lesson in range(12):
            rows = array("f", [math.nan if generator.random() < 0.2 else generator.gauss(0, 1)
                               for _ in range(ROWS * WIDTHS[0])])
            fresh = lesson % 3 == 0
            hierarchy.see(memoryview(rows).cast("B").cast("f", (ROWS, WIDTHS[0])), fresh=fresh)
            called("hierarchy_see", counts, cells, byref(rule), rows, c_uint64(ROUNDS), c_uint32(fresh))
            self.assertEqual(self.part(counts, cells, 1, ACTIVITY), hierarchy.activity(1).tobytes())
            self.assertEqual(self.part(counts, cells, 2, ACTIVITY), hierarchy.activity(2).tobytes())
            self.assertEqual(self.part(counts, cells, 1, MISSES), hierarchy.misses(1).tobytes())
            self.assertEqual(self.part(counts, cells, 2, SURPRISE), hierarchy.surprise.tobytes())
            hierarchy.learn(rule.eta, spread_rate=rule.spread_rate)
            called("hierarchy_learn", counts, cells, byref(rule))
            for level, learned in enumerate(hierarchy.state_dict()["levels"]):
                for number, name in ((WEIGHTS, "weights"), (BIAS, "bias"), (VARIANCE, "variance")):
                    self.assertEqual(self.part(counts, cells, level, number), learned[name].tobytes(), name)
        causes, predicted = array("f", [0.5, -1.0]), floats(WIDTHS[0])
        called("hierarchy_predict", counts, cells, c_uint64(2), causes, predicted)
        self.assertEqual(predicted.tobytes(), hierarchy.predict([causes.tolist()]).tobytes())

    def part(self, counts: array[int], cells: array[float], level: int, number: int) -> bytes:
        place = array("Q", [0, 0])
        called("hierarchy_place", counts, c_uint64(level), c_uint64(number), place)
        return cells[place[0]:sum(place)].tobytes()


class ResizeTest(unittest.TestCase):
    def test_library_gives_a_layer_the_same_neurons_as_python(self) -> None:
        generator = Random(4)
        for kept, added in (((0, 1, 2, 3), 3), ((3, 1), 0), ((2, 2, 0), 2)):
            for layer in range(2):
                network = MultilayerGLE.from_widths(2, (3, 4, 4, 2), seed=1)
                network.train([[[generator.gauss(0, 1) for _ in range(3)] for _ in range(2)]] * 4, [[[0.5, -0.5]] * 2] * 4,
                              dt=0.5, tau_m=1.0, tau_r=0.5, eta=0.01, optimizer="adam")
                own, expected = dense_network_of(network), dense_network_of(resized(network, layer, kept, added=added, seed=9))
                counts, cells = expected._counts[:], floats(len(expected._cells))
                called("network_resize", own._counts, own._cells, counts, cells, c_uint64(layer), array("I", kept),
                       c_uint64(9))
                self.assertEqual(counts, expected._counts)
                self.assertEqual(cells.tobytes(), memoryview(expected._cells).tobytes())


if __name__ == "__main__":
    unittest.main()
