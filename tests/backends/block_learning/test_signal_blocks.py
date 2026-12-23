"""Blocks learned from by an objective in one call on a GPU: the same as each block run, judged and learned from by hand."""

from __future__ import annotations

import signal
import unittest
from array import array
from random import Random
from typing import TYPE_CHECKING, Any

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT
from elisa_learn import MultilayerGLE, SignalTrainer
from elisa_learn.objectives import ChoiceLikelihood, NormalLikelihood, SquaredError

if TYPE_CHECKING:
    from elisa_learn.objectives._objective import Objective

BATCH, INPUTS, OUTPUTS, STEPS, BLOCK, EPOCHS = 3, 2, 4, 17, 5, 3
DRAWN = Random(1)
SHOWN = array("f", (DRAWN.gauss(0, 1) for _ in range(STEPS * BATCH * INPUTS)))
WANTED = array("f", (DRAWN.gauss(0, 1) for _ in range(STEPS * BATCH * OUTPUTS)))
CHOSEN = [DRAWN.randrange(OUTPUTS) for _ in range(STEPS * BATCH)]
ANSWERS = array("f", (float(option == right) for right in CHOSEN for option in range(OUTPUTS)))


def trainer(**options: Any) -> SignalTrainer:
    network = MultilayerGLE.from_widths(BATCH, (INPUTS, 6, OUTPUTS), seed=2, device=BLOCK_DEVICE)
    return SignalTrainer(network, dt=0.1, tau_m=0.4, tau_r=0.2, **options)


def learned(teacher: SignalTrainer) -> list[Any]:
    return [(layer["weights"], layer["bias"]) for layer in teacher.network.state_dict()["layers"]]


class Enough(Exception):
    """What a signal's handler raises here, as Python's own does on Ctrl-C."""


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class SignalBlocksTest(unittest.TestCase):
    def by_hand(self, teacher: SignalTrainer, objective: Objective, targets: array[float], width: int) -> float:
        """One epoch's mean loss."""
        total, name = 0.0, "answers" if isinstance(objective, ChoiceLikelihood) else "targets"
        for first in range(0, STEPS, BLOCK):
            last = min(first + BLOCK, STEPS)
            rates = teacher.forward(SHOWN[first * BATCH * INPUTS:last * BATCH * INPUTS])
            loss = objective.add(rates, teacher.signals, **{name: targets[first * BATCH * width:last * BATCH * width]})
            total += loss * (last - first) / STEPS
            teacher.learn(0.05)
        return total

    def test_it_learns_what_single_blocks_do(self) -> None:
        options: dict[str, Any]
        for objective, targets, width, options in (
                (SquaredError(precision=[0.5] * OUTPUTS), WANTED, OUTPUTS, {"optimizer": "adam", "weight_decay": 0.01}),
                (NormalLikelihood(), WANTED[:STEPS * BATCH * 2], 2, {"momentum": 0.9, "nesterov": True}),
                (ChoiceLikelihood(), ANSWERS, OUTPUTS, {})):
            with self.subTest(objective=type(objective).__name__):
                one, many = trainer(**options), trainer(**options)
                losses = many.fit(SHOWN, targets, objective, eta=0.05, block=BLOCK, epochs=EPOCHS)
                self.assertEqual(len(losses), EPOCHS)
                for loss in losses:
                    self.assertAlmostEqual(loss, self.by_hand(one, objective, targets, width), places=12)
                self.assertEqual(learned(many), learned(one))
                self.assertEqual(many.network._steps, EPOCHS * STEPS)
                self.assertEqual(self.by_hand(many, objective, targets, width), self.by_hand(one, objective, targets, width))

    def test_it_stops_when_nothing_gets_better(self) -> None:
        self.assertEqual(len(trainer().fit(SHOWN, WANTED, SquaredError(), eta=0.0, block=BLOCK, epochs=20, patience=3)), 4)

    def test_what_does_not_fit_is_refused(self) -> None:
        teacher = trainer()
        before = learned(teacher)
        with self.assertRaisesRegex(ValueError, "whole steps"):
            teacher.fit(SHOWN, WANTED[1:], SquaredError(), eta=0.1, block=BLOCK)
        with self.assertRaisesRegex(ValueError, "from rest"):
            teacher.fit(SHOWN, WANTED, SquaredError(), eta=0.1, block=BLOCK, fresh=False)
        self.assertEqual(learned(teacher), before)

    def test_learning_leaves_the_rates_of_the_block(self) -> None:
        teacher = trainer()
        before = array("f", teacher.forward(SHOWN).cast("B").cast("f"))
        teacher.learn(0.1, WANTED)
        self.assertEqual(array("f", teacher.rates().cast("B").cast("f")), before)

    @unittest.skipUnless(hasattr(signal, "setitimer"), "needs a timer that sends signals")
    def test_a_signal_ends_it_between_two_blocks(self) -> None:
        def enough(*_: object) -> None:
            raise Enough

        teacher = trainer()
        teacher.fit(SHOWN, WANTED, SquaredError(), eta=1e-6, block=BLOCK, epochs=2)
        self.addCleanup(signal.signal, signal.SIGALRM, signal.signal(signal.SIGALRM, enough))
        self.addCleanup(signal.setitimer, signal.ITIMER_REAL, 0.0)
        signal.setitimer(signal.ITIMER_REAL, 0.3)
        with self.assertRaises(Enough):
            teacher.fit(SHOWN, WANTED, SquaredError(), eta=1e-6, block=BLOCK, epochs=10**5)
        self.assertGreater(teacher.network._steps, 2 * STEPS)
        self.assertEqual(len(teacher.fit(SHOWN, WANTED, SquaredError(), eta=1e-6, block=BLOCK)), 1)


if __name__ == "__main__":
    unittest.main()
