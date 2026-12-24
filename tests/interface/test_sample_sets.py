"""The library's data sets against orders and draws of Python's own generator. Run it with `make test-library`."""

from __future__ import annotations

import unittest
from array import array
from random import Random

from elisa_learn import folds, split, two_moons
from elisa_learn._handles import Handle, done
from elisa_learn._library_calls import choice, lend, quick, real, whole

# No count of samples makes this share end on a half, which Python rounds to the even number and the library up.
SHARE = 0.2871


def held_out(handle: Handle, name: str, *settings: object, count: int) -> tuple[list[int], list[int]]:
    """The places of the samples to learn from, and of those held out."""
    places, held = array("Q", bytes(8 * count)), array("Q", (0,))
    done(quick(f"sample_set_{name}")(handle.number, *settings, *lend(places), *lend(held)))
    return places[held[0]:].tolist(), places[:held[0]].tolist()


class SampleSetTest(unittest.TestCase):
    def test_moons_and_divisions_are_those_that_python_draws(self) -> None:
        for seed in range(40):
            count, stratify = Random(seed).randrange(5, 60), seed % 2 == 0
            samples, labels = two_moons(count, noise=0.2, seed=seed)
            moons = Handle("sample_set", whole(count), real(0.2), whole(seed), how="moons")
            values, classes = moons.lent("dIBQ")[:2]
            self.assertEqual(list(values), [value for sample in samples for value in sample])
            self.assertEqual(list(classes), labels)
            kept, _, held, _ = split(range(count), labels, SHARE, seed=seed, stratify=stratify)
            self.assertEqual(held_out(moons, "divide", real(SHARE), whole(seed), choice(stratify), count=count), (kept, held))
            for part, (kept, _, held, _) in enumerate(folds(range(count), labels, 4, seed=seed, stratify=stratify)):
                self.assertEqual(held_out(moons, "fold", whole(part), whole(4), whole(seed), choice(stratify), count=count),
                                 (kept, held))


if __name__ == "__main__":
    unittest.main()
