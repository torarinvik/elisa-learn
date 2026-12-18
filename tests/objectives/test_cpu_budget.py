"""The CPU gate includes conversion and rejects missing or misrouted native work."""
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import Mock, patch

from benchmarks._cpu_budget import (
    Budget,
    binding_breakdown,
    instrument,
    outside_percent,
)


class ObjectiveBudget(unittest.TestCase):
    def test_wraps_only_the_expected_call(self):
        call = "    bool native_result = elisa_pymodule_example_apply(value);\n"
        wrapper = "prepare();\n" + call + "report();\n"
        timed = instrument(wrapper, "example", ["apply"])
        self.assertLess(timed.index("prepare();"), timed.index("started = thread_ns()"))
        self.assertLess(timed.index("started = thread_ns()"), timed.index(call))
        self.assertLess(timed.index(call), timed.index("elapsed +="))
        self.assertLess(timed.index("elapsed +="), timed.index("report();"))
        for invalid in ("", call + call):
            with self.assertRaises(ValueError):
                instrument(invalid, "example", ["apply"])

    def test_void_kernel_excludes_its_declaration(self):
        declaration = "extern void elisa_pymodule_example_fill(float);\n"
        call = "    elisa_pymodule_example_fill(value);\n"
        timed = instrument(declaration + call, "example", ["fill"])
        self.assertLess(timed.index(declaration), timed.index("started = thread_ns()"))
        self.assertLess(timed.index("started = thread_ns()"), timed.index(call))
        with self.assertRaises(ValueError):
            instrument(declaration, "example", ["fill"])

    def test_binding_profile_requires_the_matching_wrapper(self):
        header = "static PyObject *elisa_py_apply(PyObject *self, PyObject *args, PyObject *kwargs) {\n"
        call = "    bool native_result = elisa_pymodule_example_apply(value);\n"
        source = header + "    prepare();\n" + call + "    return PyBool_FromLong(native_result);\n}\n"
        timed = instrument(source, "example", ["apply"], profile_binding=True)
        self.assertEqual(timed.count(call), 1)
        self.assertLess(timed.index("preparation = thread_ns()"), timed.index("elisa_py_apply_body(self"))
        self.assertLess(timed.index("elisa_py_apply_body(self"), timed.index("cleanup = thread_ns() - cleanup"))
        self.assertLess(timed.index("prepare();"), timed.index("started = thread_ns()"))
        self.assertLess(timed.index(call), timed.index("elapsed +="))
        for invalid in (call, header + source, header + "}\n" + call, call + header):
            with self.assertRaises(ValueError):
                instrument(invalid, "example", ["apply"], profile_binding=True)
        with self.assertRaises(ValueError):
            instrument(source, "example", ["apply", "other"], profile_binding=True)

    def test_binding_time_stays_outside_elisa(self):
        costs = binding_breakdown(1000, 900, 60, 30)
        self.assertEqual(costs, (60, 30, 10))
        self.assertEqual(outside_percent(1000, 900, 1), 10)
        for sample in ((1000, 900, 60, 41), (1000, 0, 0, 0), (1000, 900, -1, 0)):
            with self.assertRaises(RuntimeError):
                binding_breakdown(*sample)

    def test_multiple_crossings_require_the_complete_step(self):
        self.assertEqual(outside_percent(100, 95, 19, expected=19), 5)
        for calls in (0, 1, 18, 20):
            with self.assertRaises(RuntimeError):
                outside_percent(100, 95, calls, expected=19)
        with self.assertRaises(RuntimeError):
            outside_percent(100, 95, 0, expected=0)

    def test_cannot_credit_missing_or_inconsistent_native_time(self):
        for native, calls in ((0, 1), (101, 1), (80, 0), (80, 2)):
            with self.assertRaises(RuntimeError):
                outside_percent(100, native, calls)

    def run_gate(self, limit, native, entry=b"apply"):
        clock = Mock()
        clock.learn_calls.side_effect = [0, 1, 1, 2]
        clock.learn_elapsed.side_effect = [0, native, native, native + 10000]
        clock.learn_entry.return_value = entry
        budget = Budget(clock, limit)
        with patch("benchmarks._cpu_budget.process_time_ns", side_effect=[0, 10000, 10000, 20000]), redirect_stdout(StringIO()):
            budget.check("example", "apply", lambda: None, 2)
        return budget.passed

    def test_each_sample_must_meet_the_selected_ceiling(self):
        for limit in (1, 5):
            boundary = 10000 - 100 * limit
            self.assertTrue(self.run_gate(limit, boundary))
            self.assertFalse(self.run_gate(limit, boundary - 1))

    def test_wrong_backend_entry_fails(self):
        with self.assertRaisesRegex(RuntimeError, "expected apply"):
            self.run_gate(5, 9999, b"other")
