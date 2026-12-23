"""The library's gates for contexts against the ones Python learns. Run it with `make test-library`."""

from __future__ import annotations

import unittest
from array import array
from ctypes import Structure, byref, c_double, c_uint32, c_uint64
from random import Random

from elisa_learn import MultilayerGLE, RowTrainer
from elisa_learn.networks._native_fit import dense_network_of
from elisa_learn.objectives import ChoiceLikelihood, NormalLikelihood, SquaredError
from elisa_learn.plasticity import ContextAdapters
from tests.interface.test_worlds import called

ROWS, BATCHES, CONTEXTS, WIDTHS = 6, 5, 3, (4, 5, 4)


class Goal(Structure):
    """`ElisaLearnGoal`."""

    _fields_ = [("aim", c_uint32), ("any_right", c_uint32), ("parts", c_uint64), ("weight", c_double),
                ("floor", c_double), ("even", c_double)]


class AdapterTest(unittest.TestCase):
    def test_library_learns_the_gates_that_python_does_bit_for_bit(self) -> None:
        generator = Random(5)
        for objective, wanted in ((SquaredError(0.7), 4), (NormalLikelihood(floor=0.01, even=0.5), 2), (ChoiceLikelihood(), 4)):
            for layers in ((0, 1), (1,)):
                with self.subTest(objective=type(objective).__name__, layers=layers):
                    network = MultilayerGLE.from_widths(ROWS, WIDTHS, seed=2)
                    lent, adapters = dense_network_of(network), ContextAdapters(RowTrainer(network), CONTEXTS, layers=layers)
                    contexts = array("I", [generator.randrange(CONTEXTS) for _ in range(ROWS * BATCHES)])
                    inputs = array("f", [generator.gauss(0, 1) for _ in range(ROWS * BATCHES * WIDTHS[0])])
                    targets = array("f", [float(generator.random() < 0.3) for _ in range(ROWS * BATCHES * wanted)])
                    gates = array("f", [1.0]) * (CONTEXTS * sum(WIDTHS[:2]))
                    losses = array("d", bytes(8 * BATCHES))
                    aim = objective._goal()
                    goal = Goal(aim["aim"], aim["any_right"], aim["parts"], aim["weight"], aim["floor"], aim["even"])
                    called("adapter_fit", lent._counts, lent._cells, gates, array("Q", layers), contexts, byref(goal),
                           array("f"), inputs, targets, c_uint64(ROWS), c_double(0.05), c_uint32(1), losses)
                    self.assertEqual(losses, adapters.fit(inputs, targets, contexts, objective, batch=ROWS, eta=0.05))
                    for layer, first in ((0, 0), (1, CONTEXTS * WIDTHS[0])):
                        learned = gates[first:first + CONTEXTS * WIDTHS[layer]]
                        self.assertEqual(learned, adapters.tables.get(layer, array("f", [1.0]) * len(learned)))
                    answers = array("f", bytes(4 * ROWS * WIDTHS[-1]))
                    called("adapter_predict", lent._counts, lent._cells, gates, array("Q", layers), contexts[:ROWS],
                           inputs[:ROWS * WIDTHS[0]], c_uint32(1), answers)
                    expected = adapters._trainer.rows(inputs[:ROWS * WIDTHS[0]], gates=adapters.gates(contexts[:ROWS]))
                    self.assertEqual(answers.tobytes(), memoryview(expected).tobytes())


if __name__ == "__main__":
    unittest.main()
