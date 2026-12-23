"""Choosing what to read, and networks that grow and shrink."""

from __future__ import annotations

from array import array
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import Any
import unittest

from elisa_learn import DenseGLE, MultilayerGLE, RowTrainer, SignalTrainer
from elisa_learn.plasticity import AdaptiveCapacity, FeatureGates, resized
from plasticity.reference_resizing import reference_resized


def network(*widths: int, batch: int = 4, seed: int = 1, **options: Any) -> MultilayerGLE:
    return MultilayerGLE.from_widths(batch, widths, seed=seed, **options)


def noise(count: int, seed: int = 1) -> array[float]:
    generator = Random(seed)
    return array("f", (generator.uniform(-1, 1) for _ in range(count)))


class FeatureGateTests(unittest.TestCase):
    def test_signals_follow_the_loss(self) -> None:
        """What a step teaches the scores is the slope of the loss, where gates are neither shut nor wide open."""
        gates = FeatureGates(3, price=0.0, spread=0.1, start=0.5)
        inputs, drawn = noise(12), gates.draw(4)
        trainer = RowTrainer(network(3, 2))

        def loss(values: array[float]) -> float:
            return sum(0.5 * rate * rate for rate in trainer.rows(inputs, gates={0: values}))

        answers = trainer.rows(inputs, gates={0: drawn})
        trainer.backward(array("f", (-rate for rate in answers)), over=1)
        gates.learn(1.0, trainer.gate_signals(0))
        for gate in range(3):
            slope = 0.0
            for row in range(4):
                ends = []
                for nudge in (0.01, -0.01):
                    values = array("f", drawn)
                    values[row * 3 + gate] += nudge
                    ends.append(loss(values))
                slope += (ends[0] - ends[1]) / 0.02 / 4
            self.assertAlmostEqual(min(0.9, max(0.1, gates.scores[gate])), min(0.9, max(0.1, 0.5 - slope)), places=3)

    def test_only_what_matters_is_read(self) -> None:
        """Three inputs of forty matter, and few examples leave much to be fooled by."""
        examples, unseen = noise(400 * 40, 2), noise(500 * 40, 3)

        def targets(inputs: array[float]) -> array[float]:
            return array("f", (2 * inputs[row] * inputs[row + 1] + inputs[row + 2]
                               for row in range(0, len(inputs), 40)))

        def error(gates: FeatureGates | None) -> float:
            trainer = RowTrainer(network(40, 24, 1, batch=400), optimizer="adam")
            for _ in range(2000):
                answers = trainer.rows(examples, gates=gates and {0: gates.draw(400)})
                trainer.backward(array("f", (aim - own for aim, own in zip(targets(examples), answers))))
                if gates:
                    gates.learn(0.1, trainer.gate_signals(0))
                trainer.step(0.003)
            answers = trainer.rows(unseen, gates=gates and {0: gates.settled()})
            return sum((aim - own) ** 2 for aim, own in zip(targets(unseen), answers)) / 500

        gates = FeatureGates(40)
        self.assertLess(error(gates), 0.02 * error(None))
        self.assertEqual(gates.open, [0, 1, 2])

    def test_bad_arguments_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "spread"):
            FeatureGates(3, spread=0.0)
        gates = FeatureGates(3)
        gates.draw(2)
        with self.assertRaisesRegex(ValueError, "drawn"):
            gates.learn(0.1, [0.0] * 3)
        with self.assertRaisesRegex(ValueError, "rows"):
            gates.draw(0)

    def test_gates_from_a_file_go_on(self) -> None:
        gates = FeatureGates(3, price=0.1, seed=4)

        def lesson(gates: FeatureGates, seed: int) -> tuple[list[float], list[float]]:
            drawn = list(gates.draw(4))
            gates.learn(0.2, noise(12, seed))
            return drawn, list(gates.scores)

        lesson(gates, 1)
        gates.price = 0.2
        with TemporaryDirectory() as folder:
            gates.save(Path(folder) / "gates")
            others = FeatureGates.load(Path(folder) / "gates")
        self.assertEqual(others.price, 0.2)
        for seed in range(5):
            self.assertEqual(lesson(others, seed), lesson(gates, seed))


class ResizingTests(unittest.TestCase):
    def answers(self, model: MultilayerGLE, inputs: array[float]) -> array[float]:
        return array("f", model.run([inputs] * 3, [[0.0] * (model.layers[-1].outputs * 4)] * 3, dt=1.0, tau_m=1.0,
                                    tau_r=1.0, eta=0.0, record_layer=-1).cast("B").cast("f"))

    def assertClose(self, own: array[float] | list[float], other: array[float] | list[float]) -> None:
        self.assertEqual(len(own), len(other))
        for mine, yours in zip(own, other):
            self.assertAlmostEqual(mine, yours, places=5)

    def test_new_neurons_and_copies_change_no_answer(self) -> None:
        original, inputs = network(3, 5, 4, 2), noise(12)
        answers = self.answers(original, inputs)
        for changed in (resized(original, 0, range(5), added=3, seed=1), resized(original, 1, [2, 0, 1, 3, 2, 2]),
                        resized(original, 0, [4, 3, 2, 1, 0])):
            self.assertClose(self.answers(changed, inputs), answers)
        self.assertEqual([layer.outputs for layer in resized(original, 0, [0, 0], added=1).layers], [3, 4, 2])
        self.assertEqual(original.layers[0].outputs, 5)

    def test_the_last_layer_answers_for_the_neurons_listed(self) -> None:
        original, inputs = network(3, 5, 2), noise(12)
        answers = self.answers(original, inputs).tolist()
        changed = self.answers(resized(original, -1, [1, 0, 1], added=1), inputs).tolist()
        rows = [[answers[at + 1], answers[at], answers[at + 1], 0.0] for at in range(0, len(answers), 2)]
        self.assertClose(changed, sum(rows, []))

    def test_everything_about_a_neuron_goes_with_it(self) -> None:
        layers = [DenseGLE(4, 3, 5, noise(15, 2), bias=noise(5, 3), activation="tanh", tau_m=[1, 2, 3, 4, 5],
                           tau_r=[2, 2, 3, 4, 4], backward_weights=noise(15, 4)),
                  DenseGLE(4, 5, 2, noise(10, 5), backward_weights=noise(10, 6))]
        original = MultilayerGLE(layers)
        original.set_plasticity(0, array("f", (place / 20 for place in range(20))))
        options: dict[str, Any] = dict(dt=0.1, tau_m=1.0, tau_r=1.0, eta=0.1, optimizer="adam")
        original.train([noise(12)] * 4, [noise(8)] * 4, **options)
        back = resized(resized(original, 0, [0, 1, 2, 3, 4], added=2, seed=9), 0, range(5))
        self.assertEqual(back.state_dict(), original.state_dict())
        turned = resized(original, 0, [4, 2, 0, 1, 3])
        self.assertEqual(list(turned.layers[0].tau_m), [5, 3, 1, 2, 4])
        for inputs in ([noise(12, 7)] * 3, [noise(12, 8)] * 3):
            losses = [model.train(inputs, [noise(8)] * 3, **options) for model in (original, turned)]
            self.assertAlmostEqual(*losses, places=5)
        grown = resized(original, 0, [0, 1], added=1)
        self.assertEqual(list(grown.layers[0].plasticity)[6:9], [1.0] * 3)
        self.assertEqual(grown.layers[0].tau_m[2], 3.0)

    def test_it_is_what_is_written_out(self) -> None:
        def part(seed: int, inputs: int, outputs: int) -> DenseGLE:
            return DenseGLE(4, inputs, outputs, noise(inputs * outputs, seed), bias=noise(outputs, seed + 1), activation="tanh",
                            tau_m=[1.0 + place for place in range(outputs)], tau_r=[2.0] * outputs, eta_scale=0.5,
                            backward_weights=noise(inputs * outputs, seed + 2))

        for optimizer in ("sgd", "adam"):
            original = MultilayerGLE([part(2, 3, 5), part(5, 5, 4), part(8, 4, 2)])
            original.set_plasticity(1, array("f", (place / 24 for place in range(24))))
            original.train([noise(12)] * 4, [noise(8)] * 4, dt=0.1, tau_m=1.0, tau_r=1.0, eta=0.1, optimizer=optimizer)
            for layer in range(3):
                for neurons, added in (([1, 0], 0), ([1, 1, 0], 2), ([0, 1], 3), ([], 2)):
                    with self.subTest(optimizer=optimizer, layer=layer, neurons=neurons, added=added):
                        own = resized(original, layer, neurons, added=added, seed=9).state_dict()
                        expected = reference_resized(original, layer, neurons, added=added, seed=9).state_dict()
                        self.assertEqual(own.keys(), expected.keys())
                        self.assertEqual(own["steps"], expected["steps"])
                        for mine, yours in zip(own["layers"], expected["layers"]):
                            self.assertEqual(mine.keys(), yours.keys())
                            for name, value in mine.items():
                                if isinstance(value, list):
                                    self.assertClose(value, yours[name])
                                else:
                                    self.assertEqual(value, yours[name])

    def test_bad_arguments_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "neurons"):
            resized(network(3, 5, 2), 0, [5])
        with self.assertRaisesRegex(ValueError, "some must be left"):
            resized(network(3, 5, 2), 0, [])
        learning = DenseGLE(4, 5, 2, noise(10), tau_m=[1.0] * 2, tau_r=[1.0] * 2, learns_time_constants=True)
        with self.assertRaisesRegex(ValueError, "keeps its neurons"):
            resized(MultilayerGLE([DenseGLE(4, 3, 5, noise(15)), learning]), 0, [0])


class CapacityTests(unittest.TestCase):
    def learn(self, width: int, *, steps: int = 3000, spread: float = 0.0, **options: Any) -> tuple[float, list[int]]:
        generator = Random(1)
        trainer = RowTrainer(network(2, width, 1, batch=64), optimizer="adam")
        capacity, widths = AdaptiveCapacity(trainer, **options), [width]
        for step in range(steps):
            inputs = noise(128, step)
            signals = array("f", (2 * inputs[row] * inputs[row + 1] + generator.gauss(0, spread)
                                  for row in range(0, 128, 2)))
            for row, own in enumerate(trainer.rows(inputs)):
                signals[row] -= own
            error = sum(signal * signal for signal in signals) / 64
            trainer.backward(signals)
            trainer.step(0.01)
            if capacity.observe(error):
                widths.append(capacity.width)
        return error, widths

    def test_a_layer_too_small_grows(self) -> None:
        error, widths = self.learn(1, good=0.001)
        self.assertGreater(widths[-1], 2)
        self.assertLess(error, 0.005)

    def test_a_layer_too_large_shrinks(self) -> None:
        error, widths = self.learn(60, good=0.01, idle=0.3)
        self.assertLess(widths[-1], 35)
        self.assertLess(error, 0.01)

    def test_noise_does_not_make_it_grow(self) -> None:
        _, widths = self.learn(4, spread=1.0, good=0.01, grow=4)
        self.assertLessEqual(widths[-1], 8)

    def test_growth_that_did_not_help_is_undone(self) -> None:
        for width, grow in ((3, 8), (12, 4), (4, 4)):
            with self.subTest(width=width, grow=grow):
                generator = Random(1)
                trainer = RowTrainer(MultilayerGLE.from_widths(8, (3, width, 1), seed=0))
                capacity, widths = AdaptiveCapacity(trainer, grow=grow, idle=0.0, settle=5), [width]
                while len(widths) < 3:
                    trainer.rows(array("f", [generator.gauss(0, 1) for _ in range(24)]))
                    if capacity.observe(1.0):
                        widths.append(capacity.width)
                self.assertEqual(widths, [width, width + grow, width])

    def test_one_from_a_file_goes_on_while_new_neurons_are_on_trial(self) -> None:
        trainer = RowTrainer(network(3, 4, 1))
        capacity = AdaptiveCapacity(trainer, grow=2, idle=0.0, settle=5, seed=3)

        def lesson(trainer: RowTrainer, capacity: AdaptiveCapacity, seed: int) -> tuple[bool, int, list[float]]:
            trainer.rows(noise(12, seed))
            return capacity.observe(1.0), capacity.width, list(capacity.worth)

        seed = 0
        while not lesson(trainer, capacity, seed)[0]:
            seed += 1
        lesson(trainer, capacity, 1000)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "capacity"
            capacity.save(path)
            other = RowTrainer(trainer.network.copy())
            loaded = AdaptiveCapacity.load(path, other)
            for seed in range(60):
                self.assertEqual(lesson(other, loaded, seed), lesson(trainer, capacity, seed))
            self.assertEqual(other.network.state_dict(), trainer.network.state_dict())
            with self.assertRaisesRegex(ValueError, "other layers"):
                AdaptiveCapacity.load(path, RowTrainer(network(3, 9, 1)))

    def test_bad_arguments_are_refused(self) -> None:
        trainer = SignalTrainer(network(2, 3, 1), dt=1.0, tau_m=1.0, tau_r=1.0)
        with self.assertRaisesRegex(ValueError, "hidden"):
            AdaptiveCapacity(trainer, 1)
        with self.assertRaisesRegex(ValueError, "least"):
            AdaptiveCapacity(trainer, least=3, most=2)


if __name__ == "__main__":
    unittest.main()
