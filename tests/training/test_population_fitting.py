"""A class of its own that trains many networks gets GLEPopulation's fit by subclassing PopulationFitting."""
import os
from random import Random
import tempfile
import unittest

import elisa_learn
from elisa_learn import DenseGLE, GLEPopulation, MultilayerGLE, PopulationFitting


DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
WIDTHS = (3, 5, 2)
BATCH, STEPS, NETWORKS = 4, 6, 3
SETTINGS = dict(dt=.25, tau_m=2., tau_r=1., eta=.05)


def population():
    """Networks drawn from fixed seeds, the same on every call."""
    def network(seed):
        random = Random(seed)
        return MultilayerGLE(DenseGLE(BATCH, inputs, outputs,
                                      [random.uniform(-.5, .5) for _ in range(inputs * outputs)])
                             for inputs, outputs in zip(WIDTHS, WIDTHS[1:]))
    return GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)


def chunks(seed, width):
    """One chunk of random frames per network."""
    random = Random(seed)
    return [[[[random.uniform(-1., 1.) for _ in range(width)] for _ in range(BATCH)]
             for _ in range(STEPS)] for _ in range(NETWORKS)]


class HandedOn(PopulationFitting):
    """Many networks trained by a class of its own, which hands each call the epoch loop makes to a GLEPopulation
    it holds and counts the calls to train."""

    def __init__(self, held):
        self._held, self._count, self._shape = held, held._count, held._shape
        self.trained = 0

    def train(self, inputs, targets, **settings):
        self.trained += 1
        return self._held.train(inputs, targets, **settings)

    def evaluate(self, inputs, targets, **settings):
        return self._held.evaluate(inputs, targets, **settings)

    def reset_state(self):
        self._held.reset_state()

    def state_dicts(self):
        return self._held.state_dicts()

    def load_state_dicts(self, checkpoints):
        self._held.load_state_dicts(checkpoints)

    def save(self, path):
        self._held.save(path)

    def _sequences(self, inputs, targets):
        return self._held._sequences(inputs, targets)


class PopulationFittingTests(unittest.TestCase):
    def test_the_loop_is_public_and_glepopulation_fits_with_it(self):
        self.assertIn("PopulationFitting", elisa_learn.__all__)
        self.assertTrue(issubclass(GLEPopulation, PopulationFitting))

    def test_a_class_of_its_own_fits_as_glepopulation_does(self):
        inputs, targets = chunks(1, WIDTHS[0]), chunks(2, WIDTHS[-1])
        options = dict(epochs=4, validation=(chunks(3, WIDTHS[0]), chunks(4, WIDTHS[-1])), patience=2,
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

    def test_the_loop_saves_checkpoints_through_the_class(self):
        handed_on = HandedOn(population())
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "population.json")
            handed_on.fit(chunks(1, WIDTHS[0]), chunks(2, WIDTHS[-1]), epochs=2, checkpoint=path, **SETTINGS)
            self.assertEqual(GLEPopulation.load(path).state_dicts(), handed_on.state_dicts())


if __name__ == "__main__":
    unittest.main()
