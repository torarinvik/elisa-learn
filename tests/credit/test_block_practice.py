"""Many blocks learned from in one native call, against the same blocks taken one by one."""

from __future__ import annotations

import signal
import unittest
from array import array
from random import Random
from typing import TYPE_CHECKING, Any

from elisa_learn import LoopTrainer, MultilayerGLE, RowTrainer, SignalTrainer
from elisa_learn.objectives import (
    ChoiceLikelihood,
    NormalLikelihood,
    SquaredError,
    VarianceFloor,
)

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics
    from elisa_learn.objectives._objective import Objective

BATCH, INPUTS, OUTPUTS, STEPS, BLOCK, EPOCHS = 3, 2, 4, 17, 5, 3
FRAME, ANSWER = BATCH * INPUTS, BATCH * OUTPUTS
TIMING: Dynamics = {"dt": 0.1, "tau_m": 0.4, "tau_r": 0.2}
DRAWN = Random(1)
SHOWN = array("f", (DRAWN.gauss(0, 1) for _ in range(STEPS * FRAME)))
WANTED = array("f", (DRAWN.gauss(0, 1) for _ in range(STEPS * ANSWER)))
# The second input never comes, and the first one misses now and then.
UNSEEN = array("f", (float("nan") if place % INPUTS or place % 10 == 4 else value for place, value in enumerate(SHOWN)))


def trainer(feedback: dict[int, int] | None = None, *, times: float | None = None, **options: Any) -> SignalTrainer:
    network = MultilayerGLE.from_widths(BATCH, (INPUTS, 6, OUTPUTS), seed=2)
    if times:
        network.layers[0].tau_m = array("f", [times]) * 6
    return LoopTrainer(network, feedback, **TIMING, **options) if feedback else SignalTrainer(network, **TIMING, **options)


class BlockPracticeTest(unittest.TestCase):
    def by_hand(self, teacher: SignalTrainer, objective: Objective, targets: array[float], width: int, fresh: bool,
                shown: array[float]) -> float:
        """One epoch's mean loss."""
        total = 0.0
        for first in range(0, STEPS, BLOCK):
            steps = min(BLOCK, STEPS - first)
            rates = teacher.forward(shown[first * FRAME:(first + steps) * FRAME], fresh=fresh)
            name = "answers" if isinstance(objective, ChoiceLikelihood) else "targets"
            loss = objective.add(rates, teacher.signals, **{name: targets[first * BATCH * width:(first + steps) * BATCH * width]})
            total += loss * steps / STEPS
            teacher.learn(0.05)
        return total

    def test_it_learns_what_single_blocks_do(self) -> None:
        chosen = [DRAWN.randrange(OUTPUTS) for _ in range(STEPS * BATCH)]
        answers = array("f", (float(option == right) for right in chosen for option in range(OUTPUTS)))
        options: dict[str, Any]
        for objective, targets, width, fresh, options in (
                (SquaredError(0.7), WANTED, OUTPUTS, True, {}),
                (SquaredError(precision=[0.5] * OUTPUTS), WANTED, OUTPUTS, False, {"optimizer": "adam", "weight_decay": 0.01}),
                (NormalLikelihood(), WANTED[:STEPS * BATCH * 2], 2, True, {"momentum": 0.9, "nesterov": True}),
                (ChoiceLikelihood(), answers, OUTPUTS, False, {"credit": "traces"}),
                (SquaredError(), WANTED, OUTPUTS, True, {"feedback": {0: 1, 1: 3}}),
                (SquaredError(), WANTED, OUTPUTS, False, {"feedback": {1: 0}, "optimizer": "adam"}),
                (SquaredError(), WANTED, OUTPUTS, True, {"times": 0.15}),
                (SquaredError(), WANTED, OUTPUTS, False, {"times": 0.15, "feedback": {1: 0}})):
            with self.subTest(objective=type(objective).__name__, fresh=fresh, **options):
                one, many = trainer(**options), trainer(**options)
                shown = UNSEEN if "feedback" in options else SHOWN
                losses = many.fit(shown, targets, objective, eta=0.05, block=BLOCK, epochs=EPOCHS, fresh=fresh)
                expected = [self.by_hand(one, objective, targets, width, fresh, shown) for _ in range(EPOCHS)]
                self.assertEqual(len(losses), EPOCHS)
                for loss, wanted in zip(losses, expected):
                    self.assertAlmostEqual(loss, wanted, places=12)
                self.assertEqual(many.network.state_dict(), one.network.state_dict())
                # Blocks taken one by one go on from there.
                self.assertEqual(self.by_hand(many, objective, targets, width, fresh, shown),
                                 self.by_hand(one, objective, targets, width, fresh, shown))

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
        apart = trainer(times=0.15, credit="traces")
        apart.forward(SHOWN)
        for call in (apart.backward, lambda: apart.fit(SHOWN, WANTED, SquaredError(), eta=0.1, block=BLOCK)):
            with self.assertRaisesRegex(ValueError, "time constants of their own"):
                call()
        with self.assertRaisesRegex(TypeError, "VarianceFloor"):
            teacher.fit(SHOWN, WANTED, VarianceFloor(), eta=0.1, block=BLOCK)
        self.assertEqual(teacher.network.state_dict(), before)


class Enough(Exception):
    """What a signal's handler raises here, as Python's own does on Ctrl-C."""


@unittest.skipUnless(hasattr(signal, "setitimer"), "needs a timer that sends signals")
class InterruptionTest(unittest.TestCase):
    def setUp(self) -> None:
        def enough(*_: object) -> None:
            raise Enough

        self.addCleanup(signal.signal, signal.SIGALRM, signal.signal(signal.SIGALRM, enough))
        self.addCleanup(signal.setitimer, signal.ITIMER_REAL, 0.0)

    def test_a_signal_ends_a_fit_between_two_blocks(self) -> None:
        teacher = trainer()
        signal.setitimer(signal.ITIMER_REAL, 0.1)
        with self.assertRaises(Enough):
            teacher.fit(SHOWN, WANTED, SquaredError(), eta=1e-6, block=BLOCK, epochs=10**6)
        taken = teacher.network._steps
        self.assertGreater(taken, 0)
        self.assertEqual(teacher.network.state_dict()["steps"], taken)
        # The network is whole, and goes on.
        self.assertEqual(len(teacher.fit(SHOWN, WANTED, SquaredError(), eta=1e-6, block=BLOCK, epochs=2)), 2)
        self.assertEqual(teacher.network._steps, taken + 2 * STEPS)

    def test_a_signal_ends_a_fit_of_rows_between_two_epochs(self) -> None:
        network = MultilayerGLE.from_widths(1, (INPUTS, 6, OUTPUTS), seed=2)
        teacher = RowTrainer(network, optimizer="adam")
        rows = len(SHOWN) // INPUTS
        signal.setitimer(signal.ITIMER_REAL, 0.1)
        with self.assertRaises(Enough):
            teacher.fit(SHOWN, WANTED, SquaredError(), eta=1e-6, epochs=10**6, batch=rows)
        self.assertGreater(network._steps, 0)
        self.assertEqual(network._adam_steps, network._steps)


if __name__ == "__main__":
    unittest.main()
