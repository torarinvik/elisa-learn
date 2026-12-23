"""Finding the weights that matter, and keeping what was learned."""

from __future__ import annotations

from array import array
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import MultilayerGLE, RowTrainer, SignalTrainer
from elisa_learn.plasticity import Importance, PathImportance, Protection, Rehearsal

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics

TIMING: Dynamics = {"dt": 0.1, "tau_m": 0.5, "tau_r": 0.3}
BATCH = 4


def noise(count: int, seed: int = 1) -> array[float]:
    generator = Random(seed)
    return array("f", (generator.gauss(0, 1) for _ in range(count)))


def network(*widths: int, batch: int = BATCH, seed: int = 3, **options: Any) -> MultilayerGLE:
    return MultilayerGLE.from_widths(batch, widths, seed=seed, **options)


def flat_weights(model: MultilayerGLE) -> list[float]:
    return [value for layer in model.layers for buffer in (layer.weights, layer.bias) for value in buffer]


class ImportanceTests(unittest.TestCase):
    def test_squares_are_summed_sample_by_sample(self) -> None:
        for steps in (1, 5):
            inputs, signals = noise(steps * BATCH * 3), noise(steps * BATCH * 2, 2)
            trainer = SignalTrainer(network(3, 5, 2), **TIMING)
            found = Importance(trainer)
            trainer.forward(inputs)
            found.observe(signals)
            expected = [0.0] * len(found.values)
            for sample in range(BATCH):
                alone = SignalTrainer(network(3, 5, 2, batch=1), **TIMING)

                def own(values: array[float], width: int) -> array[float]:
                    return array("f", (values[(step * BATCH + sample) * width + place] for step in range(steps)
                                       for place in range(width)))

                alone.forward(own(inputs, 3))
                alone.backward(own(signals, 2))
                for place, slope in enumerate(alone._gradients):
                    expected[place] += slope * slope / BATCH
            for mine, other in zip(found.values, expected):
                self.assertAlmostEqual(mine, other, places=4)

    def test_rows_are_weighed_one_by_one(self) -> None:
        rows, model = 2 * BATCH + 1, network(3, 5, 2)
        inputs, signals = noise(rows * 3), noise(rows * 2, 2)
        for kind, size in (("fisher", lambda slope: slope * slope), ("sensitivity", abs)):
            trainer, alone = RowTrainer(model), RowTrainer(model)
            found = Importance(trainer, kind=kind)
            trainer.rows(inputs)
            found.observe(signals)
            expected = [0.0] * len(found.values)
            for row in range(rows):
                alone.rows(inputs[3 * row:3 * row + 3])
                alone.backward(signals[2 * row:2 * row + 2], over=BATCH)
                for place, slope in enumerate(alone._gradients):
                    expected[place] += size(slope) / rows
                alone._gradients = None
            for own, other in zip(found.values, expected):
                self.assertAlmostEqual(own, other, places=4)

    def test_weights_that_do_nothing_do_not_matter(self) -> None:
        model = network(3, 4, 2)
        model.layers[1].weights[0] = model.layers[1].weights[4] = 0.0
        trainer = RowTrainer(model)
        options: dict[str, Any]
        for options in (dict(), dict(answers="choice"), dict(kind="sensitivity")):
            found = Importance(trainer, **options)
            for seed in range(20):
                rows = noise(BATCH * 3, seed)
                rows[::3] = array("f", bytes(4 * BATCH))
                trainer.rows(rows)
                found.observe()
            values = found.values
            # The first input is always zero, and nothing reads the first hidden neuron.
            self.assertEqual(sum(values[0:12:3]), 0.0)
            self.assertEqual(sum(values[0:3]) + values[12], 0.0)
            self.assertGreater(min(values[16:24]), 0.0)

    def test_what_was_found_goes_on_from_a_file(self) -> None:
        trainer = RowTrainer(network(3, 4, 2))
        options: dict[str, Any]
        with TemporaryDirectory() as folder:
            for options in (dict(), dict(answers="choice"), dict(kind="sensitivity")):
                whole, first, path = Importance(trainer, seed=5, **options), Importance(trainer, seed=5, **options), Path(folder, "found")
                for seed in range(6):
                    trainer.rows(noise(BATCH * 3, seed))
                    whole.observe()
                    first.observe()
                    if seed == 2:
                        first.save(path)
                        first = Importance.load(path, trainer)
                self.assertEqual(first.values, whole.values)
            with self.assertRaisesRegex(ValueError, "other layers"):
                Importance.load(path, RowTrainer(network(3, 5, 2)))
            with self.assertRaises(OSError):
                Importance.load(Path(folder, "nothing"), trainer)

    def test_blocks_and_signals_that_do_not_fit_are_refused(self) -> None:
        trainer = RowTrainer(network(3, 4, 2))
        found = Importance(trainer)
        trainer.rows(noise(BATCH * 3))
        for signals in (array("f"), noise(BATCH * 2 - 1)):
            with self.assertRaisesRegex(ValueError, "signals"):
                found.observe(signals)
        trainer.rows(noise(BATCH * 3), gates={0: [1.0, 0.0, 1.0]})
        with self.assertRaisesRegex(ValueError, "gates"):
            found.observe()
        self.assertEqual(sum(found.values), 0.0)

    def test_the_fisher_information_of_a_linear_network(self) -> None:
        """It is the mean square of each weight's input, whatever the weights are."""
        trainer = RowTrainer(network(2, 1, batch=50))
        found = Importance(trainer, seed=3)
        for seed in range(60):
            rows = noise(100, seed)
            rows[1::2] = array("f", (3.0 * value for value in rows[1::2]))
            trainer.rows(rows)
            found.observe()
        for own, expected in zip(found.values, (1.0, 9.0, 1.0)):
            self.assertAlmostEqual(own / expected, 1.0, delta=0.1)

    def test_a_path_says_what_each_weight_gained(self) -> None:
        """The first input is loud and the second silent."""
        trainer = RowTrainer(network(3, 1))
        path = PathImportance(trainer)
        for seed in range(200):
            rows = noise(BATCH * 3, seed)
            rows[0::3], rows[1::3] = array("f", (2.0 * value for value in rows[0::3])), array("f", bytes(4 * BATCH))
            answers = trainer.rows(rows)
            trainer.signals[:] = array("f", (rows[3 * row] - rows[3 * row + 2] - answers[row] for row in range(BATCH)))
            trainer.backward()
            path.step(0.05)
        values = path.values
        self.assertEqual(max(range(3), key=values.__getitem__), 0)
        self.assertEqual(values[1], 0.0)
        self.assertGreater(values[2], 0.0)
        path.restart()
        self.assertEqual(sum(path.values), 0.0)

    def test_bad_arguments_are_refused(self) -> None:
        trainer = RowTrainer(network(3, 2))
        with self.assertRaisesRegex(ValueError, "kind"):
            Importance(trainer, kind="size")
        with self.assertRaisesRegex(RuntimeError, "forward"):
            Importance(trainer).observe()
        protection = Protection(trainer)
        with self.assertRaisesRegex(ValueError, "numbers"):
            protection.consolidate([1.0])
        with self.assertRaisesRegex(ValueError, "negative"):
            protection.strength = -1.0


class ProtectionTests(unittest.TestCase):
    def test_no_strength_overshoots(self) -> None:
        trainer = RowTrainer(network(2, 1))
        for strength in (1.0, 1e6):
            protection = Protection(trainer, strength=strength)
            protection.consolidate([1.0, 0.0, 1.0])
            anchors = flat_weights(trainer.network)
            for layer in trainer.network.layers:
                layer.weights[:] = array("f", (value + 1.0 for value in layer.weights))
            protection.pull(0.5)
            first, second, _ = flat_weights(trainer.network)
            self.assertAlmostEqual(first - anchors[0], 1.0 / (1.0 + 0.5 * strength), places=5)
            self.assertAlmostEqual(second - anchors[1], 1.0, places=5)

    def test_what_mattered_before_still_counts(self) -> None:
        protection = Protection(RowTrainer(network(2, 1)), keep=0.5)
        protection.consolidate([2.0, 0.0, 0.0])
        protection.consolidate([0.0, 1.0, 0.0])
        self.assertEqual(list(protection.importance), [1.0, 1.0, 0.0])
        protection.shield()
        self.assertEqual(list(protection._trainer.network.layers[0].plasticity), [0.5, 0.5, 1.0])


    def test_a_protection_and_a_record_go_on_from_files(self) -> None:
        def learn(trainer: RowTrainer, path: PathImportance, protection: Protection) -> list[float]:
            for seed in range(5):
                answers = trainer.rows(noise(BATCH * 3, seed))
                trainer.signals[:] = array("f", (1.0 - answer for answer in answers))
                trainer.backward()
                path.step(0.05)
                protection.pull(0.05)
            return [*flat_weights(trainer.network), *path.values, *protection.importance]

        first = RowTrainer(network(3, 1))
        path, protection = PathImportance(first), Protection(first, strength=5.0, keep=0.5)
        learn(first, path, protection)
        protection.consolidate(path)
        with TemporaryDirectory() as folder:
            files = [Path(folder) / name for name in ("path", "protection")]
            path.save(files[0])
            protection.save(files[1])
            second = RowTrainer(first.network.copy())
            others = PathImportance.load(files[0], second), Protection.load(files[1], second, keep=0.5)
            self.assertEqual(others[1].strength, 5.0)
            self.assertEqual(learn(second, *others), learn(first, path, protection))
            with self.assertRaisesRegex(ValueError, "other layers"):
                Protection.load(files[1], RowTrainer(network(2, 1)))
            with self.assertRaisesRegex(ValueError, "records nothing"):
                PathImportance.load(files[1], second)

    def test_unsound_importance_is_refused_and_changes_nothing(self) -> None:
        protection = Protection(RowTrainer(network(2, 1)))
        protection.consolidate([1.0, 0.0, 1.0])
        for wrong in ([-1.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]):
            with self.assertRaisesRegex(ValueError, "finite"):
                protection.consolidate(wrong)
        self.assertEqual(list(protection.importance), [1.0, 0.0, 1.0])


class ForgettingTests(unittest.TestCase):
    """One task after another, on inputs that overlap in part."""

    WIDTHS = 8, 32, 2

    @staticmethod
    def task(kind: int, rows: int, seed: int) -> tuple[array[float], array[float]]:
        """The first three inputs matter in one task, and the last three in the other."""
        generator, inputs, targets = Random(seed), array("f"), array("f")
        for _ in range(rows):
            row = [generator.gauss(0, 1) if (place < 5) == (kind == 0) or place in (3, 4) else 0.0
                   for place in range(8)]
            first, second, third = row[:3] if kind == 0 else row[5:]
            inputs.extend(row)
            targets.extend((first * second, third) if kind == 0 else (-third, first - second))
        return inputs, targets

    def loss(self, trainer: RowTrainer, kind: int) -> float:
        inputs, targets = self.task(kind, 200, 999 + kind)
        answers = trainer.rows(inputs)
        return sum((target - answer) ** 2 for target, answer in zip(targets, answers)) / len(answers)

    def learn(self, way: str, seed: int = 1) -> tuple[float, float, float]:
        trainer = RowTrainer(network(*self.WIDTHS, batch=20, seed=seed), optimizer="adam")
        stepper, protection, rehearsal = trainer, None, None
        if way == "path":
            stepper = PathImportance(trainer)
        if way in ("fisher", "sensitivity", "path", "shield"):
            protection = Protection(trainer, strength={"path": 300.0, "shield": 3000.0}.get(way, 100.0))
        if way == "rehearsal":
            rehearsal = Rehearsal(200, inputs=8, targets=2)
        for kind in (0, 1):
            for step in range(600):
                inputs, targets = self.task(kind, 20, 10000 * kind + step)
                if rehearsal is not None:
                    if kind == 1:
                        drawn = rehearsal.sample(20)
                        inputs, targets = inputs + drawn["inputs"], targets + drawn["targets"]
                    else:
                        rehearsal.add(inputs=inputs, targets=targets)
                answers = trainer.rows(inputs)
                trainer.signals[:] = array("f", (target - answer for target, answer in zip(targets, answers)))
                trainer.backward()
                stepper.step(0.01)
                if protection is not None and kind == 1 and way != "shield":
                    protection.pull(0.01)
            if kind == 0:
                before = self.loss(trainer, 0)
                if way == "path":
                    protection.consolidate(stepper)
                elif protection is not None:
                    found = Importance(trainer, kind="sensitivity" if way == "sensitivity" else "fisher")
                    for seed in range(20):
                        trainer.rows(self.task(0, 20, 5000 + seed)[0])
                        found.observe()
                    protection.consolidate(found)
                    if way == "shield":
                        protection.shield()
        return before, self.loss(trainer, 0), self.loss(trainer, 1)

    def test_every_protection_saves_the_first_task(self) -> None:
        unprotected = self.learn("none")
        self.assertGreater(unprotected[1], 3 * unprotected[0])
        for way in ("fisher", "sensitivity", "path", "shield", "rehearsal"):
            with self.subTest(way=way):
                before, after, other = self.learn(way)
                self.assertLess(after - before, 0.5 * (unprotected[1] - unprotected[0]))
                self.assertLess(other, 0.5)


class RehearsalTests(unittest.TestCase):
    def test_every_example_is_as_likely_to_be_kept(self) -> None:
        counts = [0] * 100
        for seed in range(400):
            kept = Rehearsal(10, seed=seed, value=1)
            for number in range(0, 100, 7):
                kept.add(value=[float(value) for value in range(number, min(100, number + 7))])
            self.assertEqual((len(kept), kept.seen), (10, 100))
            for value in set(kept.sample(300)["value"]):
                counts[int(value)] += 1
        for first in range(0, 100, 10):
            self.assertAlmostEqual(sum(counts[first:first + 10]) / 4000, 0.1, delta=0.02)

    def test_parts_stay_together(self) -> None:
        kept = Rehearsal(5, seed=1, inputs=2, target=1)
        for number in range(50):
            kept.add(inputs=[number, -number], target=[10.0 * number])
        drawn = kept.sample(30)
        for row in range(30):
            number = drawn["target"][row] / 10
            self.assertEqual(list(drawn["inputs"][2 * row:2 * row + 2]), [number, -number])
        self.assertEqual(len(set(drawn["target"])), 5)
        self.assertNotEqual(list(kept.sample(30)["target"]), list(drawn["target"]))

    def test_examples_go_on_from_a_file(self) -> None:
        kept = Rehearsal(5, seed=3, inputs=2, target=1)
        for number in range(12):
            kept.add(inputs=[number, -number], target=[10.0 * number])
        with TemporaryDirectory() as folder:
            kept.save(Path(folder, "kept"))
            other = Rehearsal.load(Path(folder, "kept"), "inputs", "target")
            with self.assertRaisesRegex(ValueError, "2 parts"):
                Rehearsal.load(Path(folder, "kept"), "inputs")
        for store in (kept, other):
            store.add(inputs=[99, -99], target=[990.0])
        self.assertEqual((len(other), other.seen, other.sample(20)), (len(kept), kept.seen, kept.sample(20)))

    def test_bad_examples_are_refused(self) -> None:
        kept = Rehearsal(5, inputs=2, target=1)
        with self.assertRaisesRegex(ValueError, "yet"):
            kept.sample(1)
        parts: dict[str, Any]
        for parts in (dict(inputs=[1.0, 2.0]), dict(inputs=[1.0] * 4, target=[1.0]), dict(inputs=[1.0], target=[1.0])):
            with self.assertRaises(ValueError):
                kept.add(**parts)


if __name__ == "__main__":
    unittest.main()
