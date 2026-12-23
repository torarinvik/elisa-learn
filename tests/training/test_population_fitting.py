"""A class of its own that trains many networks gets GLEPopulation's fit by subclassing PopulationFitting."""

from __future__ import annotations

import os
from random import Random
from typing import TYPE_CHECKING, Any
import tempfile
import unittest

import elisa_learn
from elisa_learn import DenseGLE, GLEPopulation, MultilayerGLE, PopulationFitting

if TYPE_CHECKING:
    from collections.abc import Sequence

    from elisa_learn._types import Checkpoint, FilePath, Floats


DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
WIDTHS = (3, 5, 2)
BATCH, STEPS, NETWORKS = 4, 6, 3
SETTINGS: dict[str, Any] = dict(dt=.25, tau_m=2., tau_r=1., eta=.05)


def population() -> GLEPopulation:
    """Networks drawn from fixed seeds, the same on every call."""
    def network(seed: int) -> MultilayerGLE:
        random = Random(seed)
        return MultilayerGLE(DenseGLE(BATCH, inputs, outputs,
                                      [random.uniform(-.5, .5) for _ in range(inputs * outputs)])
                             for inputs, outputs in zip(WIDTHS, WIDTHS[1:]))
    return GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)


def chunks(seed: int, width: int) -> list[list[list[list[float]]]]:
    """One chunk of random frames per network."""
    random = Random(seed)
    return [[[[random.uniform(-1., 1.) for _ in range(width)] for _ in range(BATCH)]
             for _ in range(STEPS)] for _ in range(NETWORKS)]


class HandedOn(PopulationFitting):
    """Many networks trained by a class of its own, which hands each call the epoch loop makes to a GLEPopulation
    it holds and counts the calls to train."""

    def __init__(self, held: GLEPopulation) -> None:
        self._held, self._count, self._shape = held, held._count, held._shape
        self.trained = 0

    def train(self, inputs: list[memoryview[float]], targets: list[memoryview[float]],
              **settings: Any) -> tuple[float, ...]:
        self.trained += 1
        return self._held.train(inputs, targets, **settings)

    def evaluate(self, inputs: list[list[list[list[float]]]], targets: list[list[list[list[float]]]],
                 **settings: Any) -> tuple[float, ...]:
        return self._held.evaluate(inputs, targets, **settings)

    def reset_state(self) -> None:
        self._held.reset_state()

    def state_dicts(self) -> list[Checkpoint]:
        return self._held.state_dicts()

    def load_state_dicts(self, checkpoints: list[Checkpoint]) -> None:
        self._held.load_state_dicts(checkpoints)

    def save(self, path: FilePath) -> None:
        self._held.save(path)

    def _sequences(self, inputs: list[list[list[list[float]]]],
                   targets: list[list[list[list[float]]]]) -> tuple[Sequence[Floats], Sequence[Floats], int]:
        return self._held._sequences(inputs, targets)


class PopulationFittingTests(unittest.TestCase):
    def test_the_loop_is_public_and_glepopulation_fits_with_it(self) -> None:
        self.assertIn("PopulationFitting", elisa_learn.__all__)
        self.assertTrue(issubclass(GLEPopulation, PopulationFitting))

    def test_shuffled_chunks_split_repeats_and_held_blocks(self) -> None:
        inputs, targets = chunks(1, WIDTHS[0]), chunks(2, WIDTHS[-1])
        for repeat in (1, 3):
            manual = population()
            expected = []
            for epoch in range(2):
                manual.reset_state()
                order = list(range(STEPS // 2))
                Random(7 + epoch).shuffle(order)
                indices = [2 * block + offset for block in order for offset in (0, 1) for _ in range(repeat)]
                totals = [0.] * NETWORKS
                for start in range(0, len(indices), 5):
                    part = indices[start:start + 5]
                    losses = manual.train([[rows[i] for i in part] for rows in inputs],
                                          [[rows[i] for i in part] for rows in targets], **SETTINGS)
                    totals = [total + loss * len(part) for total, loss in zip(totals, losses)]
                expected.append(tuple(total / len(indices) for total in totals))
            for model in (population(), HandedOn(population())):
                history = model.fit(inputs, targets, epochs=2, chunk_steps=5, shuffle=True,
                                    repeat=repeat, hold=2, seed=7, **SETTINGS)
                self.assertEqual(history, expected)
                self.assertEqual(model.state_dicts(), manual.state_dicts())

    def test_a_class_of_its_own_fits_as_glepopulation_does(self) -> None:
        inputs, targets = chunks(1, WIDTHS[0]), chunks(2, WIDTHS[-1])
        options: dict[str, Any] = dict(epochs=4, validation=(chunks(3, WIDTHS[0]), chunks(4, WIDTHS[-1])), patience=2,
                       restore_best=True, shuffle=True, hold=2, seed=7, **SETTINGS)
        direct = population()
        expected = direct.fit(inputs, targets, **options)
        handed_on = HandedOn(population())
        history = handed_on.fit(inputs, targets, **options)
        self.assertGreater(handed_on.trained, 0)
        self.assertEqual(history, expected)
        self.assertEqual(history.validation, expected.validation)
        self.assertEqual(history.best_epoch, expected.best_epoch)
        self.assertEqual(handed_on.state_dicts(), direct.state_dicts())

    def test_the_loop_saves_checkpoints_through_the_class(self) -> None:
        handed_on = HandedOn(population())
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "population.json")
            handed_on.fit(chunks(1, WIDTHS[0]), chunks(2, WIDTHS[-1]), epochs=2, checkpoint=path, **SETTINGS)
            self.assertEqual(GLEPopulation.load(path).state_dicts(), handed_on.state_dicts())


if __name__ == "__main__":
    unittest.main()
