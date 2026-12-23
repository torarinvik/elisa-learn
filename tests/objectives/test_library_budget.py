"""The clocks inside the C library, and what the benchmark of teams of experts asks of them."""

from __future__ import annotations

import gc
import unittest
from contextlib import redirect_stdout
from ctypes import c_uint64
from io import StringIO
from shutil import which
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks import _library_budget, teams
from benchmarks._cpu_budget import Budget


class LibraryClocks(unittest.TestCase):
    def test_a_wrapper_hands_every_argument_on_and_reads_the_clock_around_the_call_alone(self) -> None:
        code = _library_budget.wrapper("int32_t ", "step", "const double *arg0, size_t arg0_len, ElisaLearnRule *arg1")
        self.assertIn("int32_t elisa_learn_step(const double *arg0, size_t arg0_len, ElisaLearnRule *arg1) {", code)
        around = "uint64_t start = thread_ns();\n    int32_t found = real_step(arg0, arg0_len, arg1); elapsed += thread_ns() - start;"
        self.assertIn(around, code)
        nothing = _library_budget.wrapper("void ", "stop", "void")
        self.assertIn("real_stop(); elapsed", nothing)
        self.assertNotIn("return found", nothing)

    @unittest.skipUnless(which("cc") and list(_library_budget.HEADERS.glob("elisa_learn*.h")),
                         "needs a C compiler and the headers that `make library` writes")
    def test_teams_learn_the_same_under_the_clocks_and_every_call_is_counted(self) -> None:
        with patch.multiple(teams, SCHEDULES=2, WINDOWS=2), TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            expected = {teams.measure(3, form, "adam", 0.0, True) for form in teams.FORMS}
            self.assertEqual(len(expected), 1)
            clocks = _library_budget.build(directory)
            budget = Budget(clocks, 10)
            with _library_budget.timed(clocks):
                self.assertEqual({teams.measure(3, form, "adam", 0.0, True, budget) for form in teams.FORMS}, expected)
            # The networks that called the functions with clocks give their memory back through them.
            gc.collect()
            clocks.learn_calls.restype = c_uint64
            counted = clocks.learn_calls()
            # What is made after the clocks calls the library itself again.
            teams.measure(3, "whole", "adam", 0.0, True)
            self.assertEqual(clocks.learn_calls(), counted)
            self.assertGreater(counted, 0)


if __name__ == "__main__":
    unittest.main()
