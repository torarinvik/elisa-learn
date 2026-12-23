"""`MixtureLearner` against `ReferenceExperts`, which runs one network at a time."""

from __future__ import annotations

import unittest
from array import array
from random import Random
from typing import TYPE_CHECKING, Any

from elisa_learn import MultilayerGLE
from elisa_learn.networks import DenseNetwork, DensePopulation, MixtureLearner

from .reference import ReferenceExperts

if TYPE_CHECKING:
    from collections.abc import Sequence

ROWS, INPUTS, OUTPUTS = 6, 3, 2
ALIKE = ((INPUTS, 7, OUTPUTS),) * 4
DIFFERENT = ((INPUTS, 7, OUTPUTS), (INPUTS, OUTPUTS), (INPUTS, 4, 9, OUTPUTS))
DECAY = 0.01
DESCENTS: dict[str, dict[str, Any]] = {"sgd": {}, "momentum": {"momentum": 0.5}, "adam": {"optimizer": "adam"}}


class Pair:
    """A mixture, and its reference with the same weights."""

    def __init__(self, shapes: Sequence[Sequence[int]], descent: str, **aims: Any) -> None:
        self.draw, self.pace = Random(9), {"momentum": 0.5} if descent == "momentum" else {}
        work = [sum(before * after for before, after in zip(shape, shape[1:])) for shape in shapes]
        kinds = [("tanh",) * (len(shape) - 2) + ("linear",) for shape in shapes]
        experts = (DensePopulation(len(shapes), 1, shapes[0], kinds[0], seed=2, optimizer=descent) if shapes is ALIKE else
                   [DenseNetwork(1, shape, kind, seed=place, optimizer=descent)
                    for place, (shape, kind) in enumerate(zip(shapes, kinds))])
        self.mixture = MixtureLearner(DenseNetwork(ROWS, (INPUTS, len(shapes)), ("linear",), seed=1, optimizer=descent), experts,
                                      costs=[cost / max(work) for cost in work], seed=4, **aims)
        self.slow = ReferenceExperts([MultilayerGLE.from_widths(1, shape, activation="tanh", output_activation="linear")
                                      for shape in shapes],
                                     MultilayerGLE.from_widths(ROWS, (INPUTS, len(shapes)), output_activation="linear"),
                                     seed=4, weight_decay=DECAY, **aims, **DESCENTS[descent])
        for own, other in self.weights():
            other[:] = array("f", own)

    def weights(self) -> list[tuple[memoryview[float], array[float]]]:
        router, *experts = self.slow.networks()
        members, places = self.mixture.experts, range(len(experts))
        return [(self.mixture.router.part(position, name), getattr(layer, name)) for position, layer in enumerate(router.layers)
                for name in ("weights", "bias")] + [(members.part(place, position, name), getattr(layer, name)) for place in places
                                                    for position, layer in enumerate(experts[place].layers) for name in ("weights", "bias")]

    def noise(self, count: int) -> array[float]:
        return array("f", (self.draw.gauss(0, 1) for _ in range(count)))

    def lesson(self, test: unittest.TestCase, explore: bool) -> None:
        inputs, signals = self.noise(ROWS * INPUTS), self.noise(ROWS * OUTPUTS)
        test.assertEqual(list(self.mixture.rows(inputs, explore=explore)), list(self.slow.rows(inputs, explore=explore)))
        test.assertEqual((self.mixture.chosen, self.mixture.usage), (self.slow.chosen, self.slow.usage))
        rewards = self.noise(ROWS) if explore else None
        self.mixture.learn(0.02, signals, rewards=rewards, weight_decay=DECAY, **self.pace)
        self.slow.learn(0.02, signals, rewards=rewards)


class MixtureTest(unittest.TestCase):
    def test_experts_of_one_shape_and_of_several_learn_what_one_at_a_time_would(self) -> None:
        for shapes in (ALIKE, DIFFERENT):
            for descent in DESCENTS:
                for keep in (1, 2, len(shapes)):
                    with self.subTest(experts=len(shapes), descent=descent, keep=keep):
                        pair = Pair(shapes, descent, keep=keep, price=0.1, entropy=0.02)
                        for lesson in range(20):
                            if lesson == 10 and keep < len(shapes):
                                pair.mixture.sleep(1)
                                pair.slow.sleep(1)
                            pair.lesson(self, explore=lesson % 2 == 1)
                        for own, other in pair.weights():
                            self.assertEqual(own.tolist(), other.tolist())


if __name__ == "__main__":
    unittest.main()
