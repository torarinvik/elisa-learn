"""The library's hierarchies against Python's. Run it with `make test-library`."""

from __future__ import annotations

import math
import unittest
from array import array
from ctypes import Structure, byref, c_double, c_size_t, c_uint32, c_uint64
from random import Random
from typing import Any

from elisa_learn._library_binding import library
from elisa_learn.hierarchy import PredictiveHierarchy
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


if __name__ == "__main__":
    unittest.main()
