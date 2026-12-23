"""The exploration classes against the C library, from the same seeds. Run it with `make test-library`."""

from __future__ import annotations

import tempfile
import unittest
from array import array
from collections.abc import Sequence
from ctypes import (
    CDLL,
    Structure,
    byref,
    c_char,
    c_double,
    c_size_t,
    c_uint32,
    c_uint64,
)
from pathlib import Path
from random import Random
from typing import Any, ClassVar

import elisa_learn
from elisa_learn.exploration import (
    UCB,
    ExplorationRate,
    IntrinsicReward,
    LinearBandit,
    ThompsonSampling,
)

LIBRARY = next(Path(elisa_learn.__file__).parent.glob("_library.*"), None)
ARMS, FEATURES, STEPS = 5, 3, 300
WEIGHTS: dict[str, Any] = dict(zip(IntrinsicReward.SOURCES, (1.0, 2.0, 0.5, 0.25, 0.125, 1.5)))


class Rule(Structure):
    _fields_: ClassVar = [*((name, c_double) for name in (
        "discount", "cost_limit", "confidence", "variance", "prior", "drift")), ("kind", c_uint32), ("reserved", c_uint32)]


def lent(values: array[float]) -> tuple[Any, c_size_t]:
    """An array as the library takes it: a pointer and a length."""
    return byref(c_char.from_buffer(values)), c_size_t(len(values))


@unittest.skipUnless(LIBRARY, "run make library")
class ExplorationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.library = CDLL(str(LIBRARY))
        self.library.elisa_learn_bandit_cells.restype = c_uint64
        self.draw = Random(8)

    def call(self, name: str, *values: Any) -> None:
        self.assertEqual(getattr(self.library, f"elisa_learn_{name}")(*values), 0, name)

    def begin(self, kind: int, features: int, **settings: float) -> array[float]:
        size = self.library.elisa_learn_bandit_cells(c_uint64(ARMS), c_uint64(features))
        cells = array("d", bytes(8 * size))
        self.call("bandit_begin", *lent(cells), c_uint64(ARMS), c_uint64(features),
                  byref(Rule(kind=kind, **settings)), c_uint64(5))
        return cells

    def chosen(self, cells: array[float], context: Sequence[float]) -> int:
        arm = c_uint32()
        self.call("bandit_choose", *lent(cells), *(lent(array("d", context)) if context else (None, c_size_t(0))),
                  None, c_size_t(0), byref(arm), c_size_t(1))
        return arm.value

    def test_bandits_choose_and_learn_as_the_library_does(self) -> None:
        common: dict[str, Any] = {"discount": 0.99, "cost_limit": 0.6}
        for policy, cells in (
                (UCB(ARMS, confidence=1.5, seed=5, **common), self.begin(1, 0, confidence=1.5, **common)),
                (ThompsonSampling(ARMS, seed=5, **common), self.begin(2, 0, **common)),
                (LinearBandit(ARMS, FEATURES, confidence=0.5, noise=0.2, prior=2.0, drift=0.01, seed=5, **common),
                 self.begin(3, FEATURES, confidence=0.5, variance=0.2, prior=2.0, drift=0.01, **common))):
            with self.subTest(type(policy).__name__), tempfile.TemporaryDirectory() as folder:
                for step in range(STEPS):
                    context = [self.draw.gauss(0, 1) for _ in range(FEATURES)] if isinstance(policy, LinearBandit) else []
                    arm = policy.choose(context)
                    self.assertEqual(arm, self.chosen(cells, context), step)
                    reward, cost = self.draw.gauss(arm, 1), self.draw.random()
                    policy.learn(arm, reward, cost=cost, context=context)
                    row = lent(array("d", context)) if context else (None, c_size_t(0))
                    self.call("bandit_learn", *lent(cells), c_uint64(arm), c_double(reward), c_double(cost), *row)
                    if step == STEPS // 2:
                        path = str(Path(folder, "bandit")).encode()
                        self.call("bandit_save", *lent(cells), path)
                        cells = array("d", bytes(8 * len(cells)))
                        self.call("bandit_load", *lent(cells), path)
                parts = array("d", bytes(8 * 4 * ARMS))
                self.call("bandit_statistics", *lent(cells), *lent(parts))
                self.assertEqual(parts[:ARMS].tolist(), policy.counts)
                self.assertEqual([parts[ARMS + arm] / parts[arm] if parts[arm] else 0.0 for arm in range(ARMS)],
                                 [policy.mean(arm) for arm in range(ARMS)])

    def test_rates_are_those_of_the_library(self) -> None:
        rate = ExplorationRate(low=0.1, high=0.8, speed=0.3, patience=4)
        cells = array("d", bytes(48))
        self.call("exploration_rate_begin", *lent(cells), c_double(0.1), c_double(0.8), c_double(0.3), c_uint64(4))
        for _ in range(STEPS):
            uncertainty, progress, changed = self.draw.random(), self.draw.choice((0.0, 0.1)), self.draw.random() < 0.05
            self.call("exploration_rate_update", *lent(cells), c_double(uncertainty), c_double(progress), c_uint32(changed))
            self.assertEqual(rate.update(uncertainty, progress=progress, changed=changed), cells[5])

    def test_intrinsic_rewards_are_those_of_the_library(self) -> None:
        curious = IntrinsicReward(**WEIGHTS)
        progress = curious.progress
        cells = array("d", bytes(8 * 35))
        self.call("curiosity_begin", *lent(cells), *(c_double(value) for value in (*progress._rates, progress._confidence)),
                  *lent(array("d", (WEIGHTS[name] for name in IntrinsicReward.SOURCES))))
        for step in range(STEPS):
            error, success, before, after, blind = (self.draw.random() * 0.99**step for _ in range(5))
            found, streams = array("d", [0.0]), [lent(array("d", [value])) for value in (error, success, before, after, blind)]
            self.call("curiosity_reward", *lent(cells), *(part for stream in streams for part in stream),
                      c_double(0.0), *lent(found))
            reward = curious.reward(error=error, success=success, entropy=(before, after), blind_error=blind)
            self.assertEqual(list(curious.latest.values()), cells[23:29].tolist(), step)
            # Python's sum() keeps the bits that adding one part after another drops.
            self.assertAlmostEqual(reward, found[0], places=12)
        self.assertEqual(list(curious.totals.values()), cells[29:].tolist())


if __name__ == "__main__":
    unittest.main()
