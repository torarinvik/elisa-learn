"""Many blocks learned from in one native call, against the same blocks taken one by one."""

from __future__ import annotations

import unittest
from array import array
from random import Random
from typing import Any

from elisa_learn import LoopTrainer, MultilayerGLE, SignalTrainer
from elisa_learn.objectives import (
    ChoiceLikelihood,
    NormalLikelihood,
    SquaredError,
    VarianceFloor,
)

BATCH, INPUTS, OUTPUTS, STEPS, BLOCK, EPOCHS = 3, 2, 4, 17, 5, 3
FRAME, ANSWER = BATCH * INPUTS, BATCH * OUTPUTS
TIMING = {"dt": 0.1, "tau_m": 0.4, "tau_r": 0.2}
DRAWN = Random(1)
SHOWN = array("f", (DRAWN.gauss(0, 1) for _ in range(STEPS * FRAME)))
WANTED = array("f", (DRAWN.gauss(0, 1) for _ in range(STEPS * ANSWER)))


def trainer(**options: Any) -> SignalTrainer:
    return SignalTrainer(MultilayerGLE.from_widths(BATCH, (INPUTS, 6, OUTPUTS), seed=2), **TIMING, **options)


class BlockPracticeTest(unittest.TestCase):
    def by_hand(self, teacher: SignalTrainer, objective: Any, targets: array[float], width: int, fresh: bool) -> float:
        """One epoch's mean loss."""
        total = 0.0
        for first in range(0, STEPS, BLOCK):
            steps = min(BLOCK, STEPS - first)
            rates = teacher.forward(SHOWN[first * FRAME:(first + steps) * FRAME], fresh=fresh)
            name = "answers" if isinstance(objective, ChoiceLikelihood) else "targets"
            loss = objective.add(rates, teacher.signals, **{name: targets[first * BATCH * width:(first + steps) * BATCH * width]})
            total += loss * steps / STEPS
            teacher.learn(0.05)
        return total

    def test_it_learns_what_single_blocks_do(self) -> None:
        chosen = [DRAWN.randrange(OUTPUTS) for _ in range(STEPS * BATCH)]
        answers = array("f", (float(option == right) for right in chosen for option in range(OUTPUTS)))
        for objective, targets, width, fresh, options in (
                (SquaredError(0.7), WANTED, OUTPUTS, True, {}),
                (SquaredError(precision=[0.5] * OUTPUTS), WANTED, OUTPUTS, False, {"optimizer": "adam", "weight_decay": 0.01}),
                (NormalLikelihood(), WANTED[:STEPS * BATCH * 2], 2, True, {"momentum": 0.9, "nesterov": True}),
                (ChoiceLikelihood(), answers, OUTPUTS, False, {"credit": "traces"})):
            with self.subTest(objective=type(objective).__name__, fresh=fresh, **options):
                one, many = trainer(**options), trainer(**options)
                losses = many.fit(SHOWN, targets, objective, eta=0.05, block=BLOCK, epochs=EPOCHS, fresh=fresh)
                expected = [self.by_hand(one, objective, targets, width, fresh) for _ in range(EPOCHS)]
                self.assertEqual(len(losses), EPOCHS)
                for loss, wanted in zip(losses, expected):
                    self.assertAlmostEqual(loss, wanted, places=12)
                self.assertEqual(many.network.state_dict(), one.network.state_dict())
                # Blocks taken one by one go on from there.
                self.assertEqual(self.by_hand(many, objective, targets, width, fresh),
                                 self.by_hand(one, objective, targets, width, fresh))

    def test_it_stops_when_nothing_gets_better(self) -> None:
        teacher = trainer()
        losses = teacher.fit(SHOWN, WANTED, SquaredError(), eta=0.0, block=BLOCK, epochs=20, patience=3)
        self.assertEqual(len(losses), 4)
        self.assertEqual(teacher.network._steps, 4 * STEPS)

    def test_what_does_not_fit_is_refused(self) -> None:
        teacher, before = trainer(), trainer().network.state_dict()
        for shown, wanted, options, words in ((SHOWN, WANTED[1:], {}, "whole steps"), (SHOWN, WANTED, {"block": 0}, "at least 1"),
                                              (SHOWN, WANTED, {"patience": 0}, "patience")):
            with self.subTest(words), self.assertRaisesRegex(ValueError, words):
                teacher.fit(shown, wanted, SquaredError(), **{"eta": 0.1, "block": BLOCK, **options})
        with self.assertRaisesRegex(TypeError, "VarianceFloor"):
            teacher.fit(SHOWN, WANTED, VarianceFloor(), eta=0.1, block=BLOCK)
        with self.assertRaisesRegex(ValueError, "read nothing back"):
            LoopTrainer(teacher.network, {0: 1}, **TIMING).fit(SHOWN, WANTED, SquaredError(), eta=0.1, block=BLOCK)
        self.assertEqual(teacher.network.state_dict(), before)


if __name__ == "__main__":
    unittest.main()
