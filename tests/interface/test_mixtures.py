"""The Python binding of mixtures against their C header. Run it with `make test-library`."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from elisa_learn.experts import _lessons, _tree

HEADER = Path(__file__).resolve().parents[2] / "build" / "elisa_learn_mixtures.h"


@unittest.skipUnless(HEADER.is_file(), "run make library")
class HeaderTest(unittest.TestCase):
    def test_the_structures_are_those_of_the_header(self) -> None:
        header = HEADER.read_text()
        letters = {"double": "c_double", "float": "c_float", "uint32_t": "c_uint", "uint64_t": "c_ulong"}
        for name, kind in (("MixtureRule", _lessons.Rule), ("MixtureStep", _lessons.Step), ("MixturePractice", _lessons.Practice),
                           ("MixtureContest", _lessons.ContestRule), ("SpecialistRule", _lessons.SpecialistRule)):
            fields = re.search(rf"struct ElisaLearn{name} \{{(.*?)\}}", header, re.DOTALL)
            self.assertIsNotNone(fields)
            self.assertEqual([(field, letters[letter]) for letter, field in re.findall(r"(\w+) (\w+);", fields.group(1))],
                             [(field, letter.__name__) for field, letter in kind._fields_])

    def test_the_arrays_of_a_mixture_are_lent_as_the_header_has_them(self) -> None:
        header = HEADER.read_text()
        letters = {"uint64_t ": "c_ulong", "uintptr_t *": "LP_c_ulong", "uint64_t *": "LP_c_ulong", "uint32_t *": "LP_c_uint",
                   "float *": "LP_c_float", "double *": "LP_c_double", "ElisaLearnLentNetwork ": "LentNetwork"}
        for name, kind in (("LentNetwork", _tree.LentNetwork), ("Mixture", _tree.LentMixture)):
            fields = re.search(rf"struct ElisaLearn{name} \{{(.*?)\}}", header, re.DOTALL)
            self.assertIsNotNone(fields)
            self.assertEqual([(field, letters[letter]) for letter, field in re.findall(r"(\w+ \*?)(\w+);", fields.group(1))],
                             [(field, letter.__name__) for field, letter in kind._fields_])


if __name__ == "__main__":
    unittest.main()
