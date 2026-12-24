"""Data sets and scales that the library keeps."""

from __future__ import annotations

from array import array
from collections import Counter
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from elisa_learn import MultilayerGLE, SampleScale, SampleSet, accuracy, final_rates, present, read_csv, standardize

ROWS = [[1.0, 10.0], [2.0, 30.0], [3.0, 20.0], [4.0, 40.0], [5.0, 60.0]]
LABELS = ["wet", "dry", "wet", "dry", "wet"]


class SampleSetTests(unittest.TestCase):
    def test_a_set_holds_what_it_was_given(self) -> None:
        samples = SampleSet(ROWS, LABELS)
        self.assertEqual((len(samples), samples.width, samples.names), (5, 2, ("dry", "wet")))
        self.assertEqual(samples.values.tolist(), ROWS)
        self.assertEqual(samples.classes.tolist(), [1, 0, 1, 0, 1])
        bare = SampleSet(ROWS)
        self.assertEqual((bare.names, len(bare.classes)), ((), 0))

    def test_what_is_no_set_is_refused(self) -> None:
        for samples, labels in (([], None), ([[]], None), ([[1.0], [1.0, 2.0]], None), (ROWS, ["wet"])):
            with self.subTest(samples=samples, labels=labels), self.assertRaises(ValueError):
                SampleSet(samples, labels)
        with self.assertRaisesRegex(TypeError, "labels must be text"):
            SampleSet(ROWS, [0, 1, 0, 1, 0])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            SampleSet(ROWS).classes[0] = 1

    def test_a_table_reads_as_read_csv_reads_it(self) -> None:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "table.csv"
            path.write_text("a;kind;b\n1;wet;2.5\n\n3;dry;4\n")
            found = SampleSet.read(path, label_column=1, header=True, delimiter=";")
            samples, labels = read_csv(path, label_column=1, header=True, delimiter=";")
            self.assertEqual(found.values.tolist(), samples)
            self.assertEqual([found.names[number] for number in found.classes], labels)
            path.write_text("1,2,a\n3,b\n")
            with self.assertRaisesRegex(ValueError, "line 2: expected 3 columns, received 2"):
                SampleSet.read(path)
            path.write_text("1,2,a\n3,x,b\n")
            with self.assertRaisesRegex(ValueError, "line 2: a feature is not a number"):
                SampleSet.read(path)
            with self.assertRaises(OSError):
                SampleSet.read(Path(folder) / "missing.csv")

    def test_parts_hold_out_every_sample_once_and_every_class_in_proportion(self) -> None:
        samples = SampleSet([[float(place)] for place in range(100)], ["rare" if place % 10 == 0 else "often" for place in range(100)])
        kept, held = samples.split(0.2, seed=3, stratify=True)
        self.assertEqual((len(kept), len(held)), (80, 20))
        self.assertEqual(Counter(held.classes), {0: 18, 1: 2})
        self.assertEqual(sorted(value for part in (kept, held) for value, in part.values.tolist()), list(range(100)))
        self.assertEqual(held.values.tolist(), samples.split(0.2, seed=3, stratify=True)[1].values.tolist())
        self.assertNotEqual(held.values.tolist(), samples.split(0.2, seed=4, stratify=True)[1].values.tolist())
        parts = [samples.fold(part, 3, seed=1)[1].values.tolist() for part in range(3)]
        self.assertEqual(sorted(value for part in parts for value, in part), list(range(100)))
        for refused in (lambda: samples.split(1.0), lambda: samples.fold(3, 3), lambda: samples.fold(-1, 3), lambda: samples.split(0.5, seed=-1)):
            with self.assertRaises(ValueError):
                refused()

    def test_places_and_other_numbers_for_the_classes(self) -> None:
        samples = SampleSet(ROWS, LABELS)
        self.assertEqual(samples.take([4, 0, 0]).values.tolist(), [ROWS[4], ROWS[0], ROWS[0]])
        for places in ([5], [-1]):
            with self.assertRaises(ValueError):
                samples.take(places)
        wide = SampleSet([[0.0, 0.0]] * 3, ["cold", "wet", "dry"])
        self.assertEqual(samples.numbered_as(wide).classes.tolist(), [2, 1, 2, 1, 2])
        with self.assertRaisesRegex(ValueError, "'cold' is not in the other set"):
            wide.numbered_as(samples)

    def test_frames_are_those_of_present(self) -> None:
        samples = SampleSet(ROWS, LABELS)
        self.assertEqual(samples.inputs(2, 3).tolist(), present(ROWS, 2, 3).tolist())
        rows = [[float(name == kind) * 2.0 - 1.0 for kind in ("dry", "wet")] for name in LABELS]
        self.assertEqual(samples.targets(2, 3, on=1.0, off=-1.0).tolist(), present(rows, 2, 3).tolist())
        with self.assertRaisesRegex(ValueError, "without labels"):
            SampleSet(ROWS).targets(2, 3)
        with self.assertRaises(ValueError):
            samples.inputs(0, 3)

    def test_a_scale_found_in_one_set_serves_another(self) -> None:
        train, held = SampleSet(ROWS[:4]), SampleSet(ROWS[4:])
        scale = SampleScale.standard(train)
        scale.apply(train)
        scale.apply(held)
        for found, expected in ((train, standardize(ROWS[:4])), (held, standardize(ROWS[4:], ROWS[:4]))):
            for row, wanted in zip(found.values.tolist(), expected):
                self.assertTrue(all(abs(left - right) < 1e-12 for left, right in zip(row, wanted)))
        answers = array("d", held.values.tolist()[0])
        scale.undo(answers)
        self.assertTrue(all(abs(left - right) < 1e-12 for left, right in zip(answers, ROWS[4])))
        span = SampleSet(ROWS)
        SampleScale.between(span, -1.0, 1.0).apply(span)
        self.assertEqual((min(span.values.tolist())[0], max(span.values.tolist())[0]), (-1.0, 1.0))
        with self.assertRaises(ValueError):
            scale.apply(array("d", [1.0]))
        with self.assertRaises(TypeError):
            scale.apply([1.0, 2.0])  # type: ignore[arg-type]

    def test_files_bring_back_a_set_and_a_scale(self) -> None:
        samples = SampleSet(ROWS, ["gr\u00fcn", "a", "gr\u00fcn", "a", "b"])
        with TemporaryDirectory() as folder:
            samples.save(Path(folder) / "set")
            found = SampleSet.load(Path(folder) / "set")
            SampleScale.standard(samples).save(Path(folder) / "scale")
            SampleScale.load(Path(folder) / "scale").apply(found)
            with self.assertRaises(ValueError):
                SampleScale.load(Path(folder) / "set")
        self.assertEqual((found.names, found.classes.tolist()), (("a", "b", "gr\u00fcn"), [2, 0, 2, 0, 1]))
        self.assertAlmostEqual(sum(row[1] ** 2 for row in found.values.tolist()) / 5, 1.0)

    def test_drawn_points_lie_where_they_should(self) -> None:
        moons = SampleSet.two_moons(1000, noise=0.0, seed=2)
        self.assertEqual((len(moons), moons.width, moons.names), (1000, 2, ("0", "1")))
        upper = [row for row, number in zip(moons.values.tolist(), moons.classes) if number == 0]
        self.assertTrue(all(abs(sqrt(x * x + y * y) - 1.0) < 1e-9 and y >= -1e-9 for x, y in upper))
        self.assertEqual(Counter(SampleSet.spirals(90, 3).classes), {0: 30, 1: 30, 2: 30})
        with self.assertRaises(ValueError):
            SampleSet.spirals(90, 1)

    def test_a_network_learns_from_a_set(self) -> None:
        train, held = SampleSet.two_moons(1000).split(0.2, stratify=True)
        scale = SampleScale.standard(train)
        scale.apply(train)
        scale.apply(held)
        network = MultilayerGLE.from_widths(32, (2, 32, 2), seed=1)
        network.fit(train.inputs(32, 1), train.targets(32, 1), epochs=10, eta=0.05, shuffle=True, repeat=20, dt=0.1, tau_m=0.4, tau_r=0.4)
        rates = network.predict(held.inputs(32, 1), repeat=20, dt=0.1, tau_m=0.4, tau_r=0.4)
        self.assertGreater(accuracy(final_rates(rates, 20, len(held)), held.classes.tolist()), 0.8)


if __name__ == "__main__":
    unittest.main()
