"""Predictive coding: seeing by explaining, at every level with its own precision."""

from __future__ import annotations

from array import array
from math import log, pi, tanh
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import Any
import unittest

from elisa_learn.hierarchy import PredictiveHierarchy


def noise(count: int, seed: int = 1) -> array[float]:
    generator = Random(seed)
    return array("f", (generator.gauss(0, 1) for _ in range(count)))


def activities(hierarchy: PredictiveHierarchy) -> list[Any]:
    return [hierarchy.activity(level).tolist() for level in range(len(hierarchy.widths))]


def surprise(hierarchy: PredictiveHierarchy) -> float:
    return sum(map(sum, hierarchy.surprise.tolist()))


def energy(hierarchy: PredictiveHierarchy, seen: list[Any]) -> float:
    """The total surprise, worked out from every level's activities alone."""
    total, rows, levels = 0.0, len(seen[0]), hierarchy.state_dict()["levels"]
    top = seen[-1]
    for row in range(rows):
        total += sum(0.5 * (value * value + log(2 * pi)) for value in top[row])
        for position, level in enumerate(levels):
            below, above = seen[position][row], seen[position + 1][row]
            for unit, value in enumerate(below):
                if value == value:
                    weights = level["weights"][unit * len(above):(unit + 1) * len(above)]
                    expected = level["bias"][unit] + sum(w * tanh(a) for w, a in zip(weights, above))
                    variance = level["variance"][unit]
                    total += 0.5 * ((value - expected) ** 2 / variance + log(2 * pi * variance))
    return total


class SeeingTests(unittest.TestCase):
    def hierarchy(self, rounds: int = 200, seed: int = 1) -> PredictiveHierarchy:
        hierarchy = PredictiveHierarchy([6, 4, 2], rounds=rounds, seed=seed)
        state = hierarchy.state_dict()
        for level in state["levels"]:
            level["variance"][:] = array("f", (0.2 + abs(value) for value in noise(len(level["variance"]), 7)))
            level["bias"][:] = noise(len(level["bias"]), 8)
        hierarchy.load_state_dict(state)
        return hierarchy

    def test_surprise_is_what_it_says(self) -> None:
        hierarchy = self.hierarchy(rounds=3)
        values = noise(30)
        values[4] = values[17] = float("nan")
        hierarchy.see(values)
        self.assertAlmostEqual(surprise(hierarchy), energy(hierarchy, activities(hierarchy)), places=3)
        self.assertEqual(hierarchy.surprise.shape, (5, 3))
        self.assertEqual(hierarchy.misses(0).tolist()[0][4], 0.0)

    def test_more_rounds_explain_better_down_to_a_minimum(self) -> None:
        for seed in range(5):
            last, found = None, []
            for rounds in (1, 3, 10, 50, 500):
                hierarchy = self.hierarchy(rounds, seed)
                hierarchy.see(noise(30, seed))
                found.append(surprise(hierarchy))
            for before, after in zip(found, found[1:]):
                self.assertLess(after, before + 1e-3)
            last = hierarchy
            # At the minimum, no activity can be moved to lower the surprise.
            seen = activities(last)
            least = energy(last, seen)
            for position in (1, 2):
                for place in range(0, 5 * last.widths[position], 3):
                    row, unit = divmod(place, last.widths[position])
                    kept = seen[position][row][unit]
                    for step in (-0.05, 0.05):
                        seen[position][row][unit] = kept + step
                        self.assertGreater(energy(last, seen), least - 1e-4)
                    seen[position][row][unit] = kept

    def test_going_on_from_what_was_seen_is_quicker(self) -> None:
        hierarchy, values = self.hierarchy(rounds=2), noise(30)
        hierarchy.see(values)
        first = surprise(hierarchy)
        for _ in range(20):
            hierarchy.see(values, fresh=False)
        self.assertLess(surprise(hierarchy), first)

    def test_one_level_may_have_a_name(self) -> None:
        hierarchy = PredictiveHierarchy({"pixels": 6, "objects": 3})
        top = hierarchy.see(noise(12))
        self.assertEqual(top.shape, (2, 3))
        self.assertEqual(hierarchy.activity("objects").tolist(), top.tolist())
        self.assertEqual(hierarchy.activity("pixels").shape, (2, 6))
        self.assertEqual(hierarchy.predict(top).shape, (2, 6))

    def test_bad_arguments_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "levels"):
            PredictiveHierarchy([4])
        with self.assertRaisesRegex(ValueError, "positive"):
            PredictiveHierarchy([4, 2], prior=0.0)
        hierarchy = PredictiveHierarchy([4, 2])
        with self.assertRaisesRegex(RuntimeError, "see"):
            hierarchy.learn()
        with self.assertRaisesRegex(ValueError, "rows of 4"):
            hierarchy.see(noise(6))
        with self.assertRaisesRegex(ValueError, "another size"):
            hierarchy.load_state_dict(PredictiveHierarchy([4, 3]).state_dict())
        before = hierarchy.state_dict()
        for name, value in (("variance", 0.0), ("bias", float("inf"))):
            state = hierarchy.state_dict()
            state["levels"][0][name][1] = value  # type: ignore[literal-required]
            with self.assertRaisesRegex(ValueError, "finite"):
                hierarchy.load_state_dict(state)
        self.assertEqual(hierarchy.state_dict(), before)
        for read in (hierarchy.misses, hierarchy.precision):
            with self.assertRaisesRegex(ValueError, "topmost"):
                read(-1)
        for options in (dict(rounds=0), dict(variance=0.0), dict(floor=0.0), dict(seed=1 << 64)):
            with self.assertRaises(ValueError):
                PredictiveHierarchy([4, 2], **options)
        for look in (lambda: hierarchy.surprise, lambda: hierarchy.activity(0), lambda: hierarchy.misses(0)):
            with self.assertRaisesRegex(RuntimeError, "see"):
                look()

    def test_what_was_seen_stays_as_it_was(self) -> None:
        hierarchy = self.hierarchy(rounds=5)
        top, seen = hierarchy.see(noise(12)), hierarchy.activity(0)
        before = top.tolist(), seen.tolist()
        hierarchy.see(noise(18, 2))
        self.assertEqual((top.tolist(), seen.tolist()), before)
        self.assertEqual(hierarchy.activity(1).shape, (3, 4))

    def test_a_hierarchy_goes_on_from_a_file(self) -> None:
        hierarchy = PredictiveHierarchy({"pixels": 6, "objects": 3}, rounds=5)
        hierarchy.see(noise(12))
        hierarchy.learn()
        with TemporaryDirectory() as folder:
            hierarchy.save(Path(folder) / "hierarchy")
            again = PredictiveHierarchy.load(Path(folder) / "hierarchy", names=("pixels", "objects"), rounds=5)
            with self.assertRaisesRegex(ValueError, "2 levels"):
                PredictiveHierarchy.load(Path(folder) / "hierarchy", names=("pixels",))
        for one in (hierarchy, again):
            one.learn()
            one.see(noise(12), fresh=False)
            one.learn()
        self.assertEqual((again.widths, again.state_dict()), (hierarchy.widths, hierarchy.state_dict()))
        self.assertEqual(again.activity("objects").tolist(), hierarchy.activity("objects").tolist())


class LearningTests(unittest.TestCase):
    NOISE = [0.1] * 4 + [1.0] * 4

    def causes(self, rows: int, generator: Random, weights: list[list[float]]) -> array[float]:
        values = array("f")
        for _ in range(rows):
            causes = [generator.gauss(0, 1) for _ in range(2)]
            values.extend(sum(weight * tanh(cause) for weight, cause in zip(own, causes))
                          + spread * generator.gauss(0, 1) for own, spread in zip(weights, self.NOISE))
        return values

    def learned(self) -> tuple[PredictiveHierarchy, Random, list[list[float]]]:
        generator = Random(1)
        weights = [[generator.gauss(0, 1) for _ in range(2)] for _ in range(8)]
        hierarchy = PredictiveHierarchy([8, 2])
        for _ in range(600):
            hierarchy.see(self.causes(64, generator, weights))
            hierarchy.learn(0.5)
        return hierarchy, generator, weights

    def test_each_sensor_is_trusted_as_far_as_it_deserves(self) -> None:
        hierarchy, generator, weights = self.learned()
        precision = hierarchy.precision(0)
        self.assertGreater(min(precision[:4]), 20.0)
        for value in precision[4:]:
            self.assertAlmostEqual(value, 1.0, delta=0.3)
        # What is missing is filled in from what is seen, far better than by the average.
        whole = self.causes(100, generator, weights)
        holes = whole[:]
        holes[1::8] = array("f", [float("nan")]) * 100
        filled = hierarchy.complete(holes).cast("B").cast("f")
        miss = sum((filled[place] - whole[place]) ** 2 for place in range(1, 800, 8))
        self.assertLess(miss, 0.2 * sum(whole[place] ** 2 for place in range(1, 800, 8)))
        self.assertEqual([filled[place] for place in range(0, 800, 8)], list(whole[0::8]))
        copy = PredictiveHierarchy([8, 2])
        copy.load_state_dict(hierarchy.state_dict())
        self.assertEqual(copy.complete(holes).tolist(), hierarchy.complete(holes).tolist())


class LevelTests(unittest.TestCase):
    """Scenes have objects that mostly go together, and objects are patterns of pixels."""

    def rows(self, count: int, generator: Random, spread: float = 0.1, unusual: bool = False) -> array[float]:
        pixels = array("f")
        for _ in range(count):
            scene = [generator.choice((-1, 1)) for _ in range(2)]
            objects = [scene[0], scene[0], scene[1], scene[1]]
            if unusual:
                objects = [scene[0], -scene[0], scene[1], -scene[1]]
            objects = [0.5 * here + 0.2 * generator.gauss(0, 1) for here in objects]
            pixels.extend(here * sign + spread * generator.gauss(0, 1) for here in objects for sign in (1, 1, -1, 1))
        return pixels

    def test_each_level_is_surprised_by_its_own_kind(self) -> None:
        generator = Random(2)
        hierarchy = PredictiveHierarchy({"pixels": 16, "objects": 4, "scene": 2}, seed=3)
        for _ in range(2000):
            hierarchy.see(self.rows(32, generator))
            hierarchy.learn(0.3)

        def surprise(**options: Any) -> list[float]:
            hierarchy.see(self.rows(200, generator, **options))
            levels = [0.0] * 3
            for row in hierarchy.surprise.tolist():
                levels = [total + value / 200 for total, value in zip(levels, row)]
            return levels

        usual, noisy, unusual = surprise(), surprise(spread=0.4), surprise(unusual=True)
        # Noise is the pixels' surprise more than the objects', and odd company the objects' more than the pixels'.
        self.assertGreater(noisy[0] - usual[0], 3 * abs(unusual[0] - usual[0]))
        self.assertGreater(unusual[1] - usual[1], 3 * abs(noisy[1] - usual[1]))
        self.assertGreater(min(hierarchy.precision("pixels")), 2 * max(hierarchy.precision("objects")))


if __name__ == "__main__":
    unittest.main()
