"""The CPU gate includes conversion and rejects missing or misrouted native work."""

from __future__ import annotations

import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from io import StringIO
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock, patch

from benchmarks._cpu_budget import (
    Budget,
    instrument,
    outside_percent,
    thread_outside_percent,
)

if TYPE_CHECKING:
    from array import array
    from collections.abc import Iterator



@contextmanager
def clocks(times: list[int]) -> Iterator[None]:
    """Make the process and calling-thread clocks read the same instants."""
    with patch("benchmarks._cpu_budget.process_time_ns", side_effect=list(times)), \
            patch("benchmarks._cpu_budget.thread_time_ns", side_effect=list(times)):
        yield


class ObjectiveBudget(unittest.TestCase):
    def test_budget_commands_require_a_measured_sample_before_building(self) -> None:
        from benchmarks import estimation, objectives, stateful

        for command in (estimation, objectives, stateful):
            argv = [command.__name__, "--cpu-budget", "10", "--repeats", "1"]
            with self.subTest(command=command.__name__), patch("sys.argv", argv):
                with redirect_stderr(StringIO()) as error, patch("benchmarks._cpu_budget.build") as build, \
                        self.assertRaises(SystemExit) as result:
                    command.main()
                self.assertEqual(result.exception.code, 2)
                self.assertIn("at least one measured sample", error.getvalue())
                build.assert_not_called()

    def test_mixed_objective_gate_times_the_selected_entry_and_checks_reports(self) -> None:
        from benchmarks.stateful import measure

        def evaluate(dynamic: bool, rates: array[float], signals: array[float], scratch: array[float],
                     totals: array[float], losses: array[float], sizes: array[float]) -> bool:
            for values in (signals, totals, losses, sizes):
                for i in range(len(values)):
                    values[i] = i
            return True

        extension, budget = Mock(), Mock()
        extension.evaluate_mixed.side_effect = evaluate
        with patch("benchmarks.stateful.process_time_ns", return_value=10), redirect_stdout(StringIO()) as output:
            measure(evaluate, 2, 3, 2, (extension, budget), entry="evaluate_mixed")
        self.assertIn("paired CPU ratio unavailable", output.getvalue())
        self.assertEqual([call.args[:2] for call in budget.check.call_args_list],
                         [("direct", "evaluate_mixed"), ("dynamic", "evaluate_mixed")])
        extension.evaluate.assert_not_called()

        def changed(*args: Any) -> bool:
            evaluate(*args)
            args[-1][-1] += 1
            return True

        for invalid in (changed, lambda *args: True):
            extension.evaluate_mixed.side_effect = invalid
            with self.assertRaisesRegex(ValueError, "instrumented objective changed"):
                measure(evaluate, 2, 3, 2, (extension, budget), entry="evaluate_mixed")

    def test_wraps_only_the_expected_call(self) -> None:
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

    def test_row_classification_counts_without_native_cpu_credit(self) -> None:
        call = "    return PyBool_FromLong(elisa_pymodule__cpu_concrete_rows(rows, lists, tuples));\n"
        timed = instrument(call, "_cpu", ["concrete_rows"], process_interval=True, worker_cpu=True)
        self.assertIn('    ++calls; last_entry = "concrete_rows";\n' + call, timed)
        self.assertNotIn("elapsed +=", timed[timed.index("    ++calls;"):])

    def test_streamed_actions_charge_iterator_callbacks_to_the_host(self) -> None:
        call = "    int32_t native_status = elisa_pymodule__cpu_stream_actions(&native_result, rows);\n"
        timed = instrument(call, "_cpu", ["stream_actions"], process_interval=True, worker_cpu=True)
        self.assertIn('    ++calls; last_entry = "stream_actions";\n' + call, timed)
        self.assertNotIn("elapsed +=", timed[timed.index("    ++calls;"):])

    def test_known_outcome_lookup_stays_in_the_host_budget(self) -> None:
        call = "    return PyBool_FromLong(elisa_pymodule__cpu_known_outcomes(rows, events));\n"
        timed = instrument(call, "_cpu", ["known_outcomes"], process_interval=True, worker_cpu=True)
        self.assertIn('    ++calls; last_entry = "known_outcomes";\n' + call, timed)
        self.assertNotIn("elapsed +=", timed[timed.index("    ++calls;"):])

    def test_fresh_targets_do_not_credit_allocation_or_publication(self) -> None:
        for entry in ("fresh_prediction_targets", "fresh_replay_targets", "snapshot_fp32_slabs"):
            call = (f"    return PyLong_FromLongLong((long long)elisa_pymodule__cpu_{entry}(rows, result));\n"
                    if entry == "snapshot_fp32_slabs" else
                    f"    int32_t native_status = elisa_pymodule__cpu_{entry}(&native_result, rows);\n")
            with self.assertRaisesRegex(ValueError, "internal kernel timing"):
                instrument(call, "_cpu", [entry])
            timed = instrument(call, "_cpu", [entry], process_interval=True, worker_cpu=True)
            self.assertIn(f'    ++calls; last_entry = "{entry}";\n' + call, timed)
            self.assertNotIn("elapsed +=", timed[timed.index("    ++calls;"):])

    def test_error_union_times_only_the_native_status_call(self) -> None:
        call = "    int32_t native_status = elisa_pymodule_example_apply(&native_result, value);\n"
        timed = instrument(call + "report(native_status);\n", "example", ["apply"])
        self.assertLess(timed.index("started = thread_ns()"), timed.index(call))
        self.assertLess(timed.index(call), timed.index("elapsed +="))
        self.assertLess(timed.index("elapsed +="), timed.index("report(native_status)"))

    def test_void_kernel_excludes_its_declaration(self) -> None:
        declaration = "extern void elisa_pymodule_example_fill(float);\n"
        call = "    elisa_pymodule_example_fill(value);\n"
        timed = instrument(declaration + call, "example", ["fill"])
        self.assertLess(timed.index(declaration), timed.index("started = thread_ns()"))
        self.assertLess(timed.index("started = thread_ns()"), timed.index(call))
        with self.assertRaises(ValueError):
            instrument(declaration, "example", ["fill"])

    def test_multiple_crossings_require_the_complete_step(self) -> None:
        self.assertEqual(outside_percent(100, 95, 19, expected=19), 5)
        for calls in (0, 1, 18, 20):
            with self.assertRaises(RuntimeError):
                outside_percent(100, 95, calls, expected=19)
        with self.assertRaises(RuntimeError):
            outside_percent(100, 95, 0, expected=0)

    def test_cannot_credit_missing_or_inconsistent_native_time(self) -> None:
        for native, calls in ((0, 1), (101, 1), (80, 0), (80, 2)):
            with self.assertRaises(RuntimeError):
                outside_percent(100, native, calls)

    def test_a_coarse_process_clock_charges_its_tick_to_the_host(self) -> None:
        # A 1 µs process clock can read less than the nanosecond thread clock inside Elisa.
        self.assertAlmostEqual(outside_percent(2209000, 2209250, 1, resolution=1000), 100 * 750 / 2210000)
        self.assertEqual(outside_percent(9000, 9000, 1, resolution=1000), 10)
        for native, resolution in ((2210001, 1000), (2209250, 0), (100, -1)):
            with self.assertRaises(RuntimeError):
                outside_percent(2209000, native, 1, resolution=resolution)

    def test_the_thread_clock_needs_no_tick_and_charges_other_threads_to_the_host(self) -> None:
        # 82 µs of calling-thread CPU, 81 µs of it native: the process clock's 1 µs ticks add nothing.
        self.assertAlmostEqual(thread_outside_percent(82000, 81000, 82000), 100 * 1000 / 82000)
        self.assertAlmostEqual(thread_outside_percent(82000, 81000, 81000), 100 * 1000 / 82000)
        # CPU on other threads that no worker accounts for is charged as read.
        self.assertAlmostEqual(thread_outside_percent(82000, 81000, 90000), 100 * 9000 / 90000)
        # Worker tasks are credited, and only process CPU beyond them is charged.
        self.assertAlmostEqual(thread_outside_percent(82000, 81000, 150000, 60000), 100 * 9000 / 150000)
        for native, workers in ((0, 0), (82001, 0), (81000, -1)):
            with self.assertRaises(RuntimeError):
                thread_outside_percent(82000, native, 82000, workers)

    def run_gate(self, limit: int, native: int, entry: bytes = b"apply", total: int = 10000) -> bool:
        clock = Mock()
        clock.learn_calls.side_effect = [0, 1, 1, 2]
        clock.learn_elapsed.side_effect = [0, native, native, 2 * native]
        clock.learn_entry.return_value = entry
        budget = Budget(clock, limit, resolution=0)
        with clocks([0, total, total, 2 * total]), redirect_stdout(StringIO()):
            budget.check("example", "apply", lambda: None, 2)
        return budget.passed

    def test_each_sample_must_meet_the_selected_ceiling(self) -> None:
        for limit in (1, 5, 10):
            boundary = 10000 - 100 * limit
            self.assertTrue(self.run_gate(limit, boundary + 1))
            self.assertTrue(self.run_gate(limit, boundary))
            self.assertFalse(self.run_gate(limit, boundary - 1))

    def test_exact_clock_ratios_at_all_thresholds(self) -> None:
        total = 10**19
        for limit in (1, 5, 10):
            for delta in (-1, 0, 1):
                host = total * limit // 100 + delta
                native = total - host
                self.assertEqual(100 * host / total, limit)
                self.assertEqual(self.run_gate(limit, native, total=total), delta <= 0)
                self.assertEqual(thread_outside_percent(total, native, total) <= limit, delta <= 0)
                workers = total // 2
                share = thread_outside_percent(total - workers, native - workers, total, workers)
                self.assertEqual(share <= limit, delta <= 0)

    def sampled_budget(self, outside: list[int]) -> Budget:
        """A budget whose successive two-run controls spend `outside` ns of 10,000 outside Elisa in each run."""
        clock = Mock()
        samples = [spent for spent in outside for _ in range(2)]
        clock.learn_calls.side_effect = [value for index in range(len(samples)) for value in (index, index + 1)]
        totals = [0]
        for spent in samples:
            totals.append(totals[-1] + 10000 - spent)
        clock.learn_elapsed.side_effect = [value for index in range(len(samples))
                                           for value in (totals[index], totals[index + 1])]
        clock.learn_entry.return_value = b"apply"
        times = [value for index in range(len(samples)) for value in (index * 10000, (index + 1) * 10000)]
        self.process_times = clocks(times)
        return Budget(clock, 5, resolution=0)

    def test_a_bound_control_passes_only_through_its_native_control(self) -> None:
        for native_outside, passed in ((400, True), (600, False)):
            budget = self.sampled_budget([native_outside, 9000])
            with self.process_times, redirect_stdout(StringIO()) as output:
                budget.check("packed", "apply", lambda: None, 2)
                budget.check("unpacked", "apply", lambda: None, 2, form=("conversion", "packed"))
            self.assertIs(budget.passed, passed)
            self.assertIn("unpacked outside Elisa 90.000–90.000%, 1 measured", output.getvalue())
            self.assertIn(f"conversion of packed, selected 5% {passed}", output.getvalue())

    def test_a_bound_control_names_a_native_control_measured_once(self) -> None:
        cases = ((["packed"], ("conversion", "missing")), (["packed", "packed"], ("conversion", "packed")),
                 (["packed"], ("rewrite", "packed")))
        for natives, form in cases:
            budget = self.sampled_budget([0] * len(natives))
            with self.process_times, redirect_stdout(StringIO()):
                for native in natives:
                    budget.check(native, "apply", lambda: None, 2)
            with self.assertRaises(ValueError):
                budget.check("bound", "apply", lambda: None, 2, form=form)
        budget = self.sampled_budget([0, 0])
        with self.process_times, redirect_stdout(StringIO()):
            budget.check("first", "apply", lambda: None, 2, form=None)
            budget.check("second", "apply", lambda: None, 2, form=("single step", "first"))
        with self.assertRaises(ValueError):
            budget.check("third", "apply", lambda: None, 2, form=("setup", "second"))

    def test_worker_interval_cannot_override_the_calling_thread_gate(self) -> None:
        clock = Mock()
        clock.learn_calls.side_effect = [0, 1, 1, 2]
        clock.learn_elapsed.side_effect = [0, 100, 100, 200]
        clock.learn_process_elapsed.side_effect = [0, 9900, 9900, 19800]
        clock.learn_entry.return_value = b"apply"
        budget = Budget(clock, 5, process_interval=True, resolution=0)
        output = StringIO()
        with clocks([0, 10000, 10000, 20000]), redirect_stdout(output):
            budget.check("parallel", "apply", lambda: None, 2)
        self.assertFalse(budget.passed)
        self.assertIn("outside interval 1.000", output.getvalue())
        self.assertIn("outside Elisa 99.000", output.getvalue())

    def test_only_measured_worker_durations_count_toward_both_limits(self) -> None:
        def check(tasks: int, worker: int, interval: int, limit: int = 5, extra_caller: int = 0) -> bool:
            clock = Mock()
            clock.learn_calls.side_effect = [10, 11, 11, 12]
            clock.learn_elapsed.side_effect = [200, 1200, 1200, 2200]
            clock.learn_process_elapsed.side_effect = [50, 50 + interval, 50 + interval, 50 + 2 * interval]
            clock.learn_worker_tasks.side_effect = [4, 4 + tasks, 4 + tasks, 4 + 2 * tasks]
            clock.learn_worker_elapsed.side_effect = [800, 800 + worker, 800 + worker, 800 + 2 * worker]
            clock.learn_entry.return_value = b"apply"
            budget = Budget(clock, limit, process_interval=True, worker_cpu=True, resolution=0)
            # The process spends 10 µs a call; the workers' part of it is not the calling thread's.
            caller = 10000 - worker + extra_caller
            with patch("benchmarks._cpu_budget.process_time_ns", side_effect=[0, 10000, 10000, 20000]), \
                    patch("benchmarks._cpu_budget.thread_time_ns", side_effect=[0, caller, caller, 2 * caller]), \
                    redirect_stdout(StringIO()):
                budget.check("parallel", "apply", lambda: None, 2)
            return budget.passed

        for limit in (1, 5, 10):
            boundary = 9000 - 100 * limit
            self.assertTrue(check(2, boundary, 9999, limit))
            self.assertFalse(check(2, boundary - 1, 9999, limit))
        # The native bodies fit in the interval, but the whole caller plus
        # workers would exceed the process clock by one nanosecond.
        with self.assertRaisesRegex(RuntimeError, "inconsistent worker"):
            check(2, 8900, 9999, extra_caller=1)
        self.assertFalse(check(0, 0, 9900))
        self.assertFalse(check(1, 0, 9900))
        for invalid in ((0, 100, 9900), (2, 9000, 9900), (-1, 0, 9900), (2, -1, 9900)):
            with self.assertRaisesRegex(RuntimeError, "inconsistent worker"):
                check(*invalid)

    def test_workers_without_crossing_intervals_are_bounded_by_process_cpu(self) -> None:
        def check(worker: int, process: int) -> bool:
            clock = Mock()
            clock.learn_calls.side_effect = [10, 11, 11, 12]
            clock.learn_elapsed.side_effect = [200, 1200, 1200, 2200]
            clock.learn_worker_tasks.side_effect = [4, 6, 6, 8]
            clock.learn_worker_elapsed.side_effect = [800, 800 + worker, 800 + worker, 800 + 2 * worker]
            clock.learn_entry.return_value = b"apply"
            budget = Budget(clock, 5, worker_cpu=True, resolution=0)
            caller = 1100
            with patch("benchmarks._cpu_budget.process_time_ns", side_effect=[0, process, process, 2 * process]), \
                    patch("benchmarks._cpu_budget.thread_time_ns", side_effect=[0, caller, caller, 2 * caller]), \
                    redirect_stdout(StringIO()) as output:
                budget.check("parallel", "apply", lambda: None, 2)
            self.assertNotIn("outside interval", output.getvalue())
            clock.learn_process_elapsed.assert_not_called()
            return budget.passed

        # 1,100 ns on the calling thread, 1,000 of them native, and 8,900 on workers: 1% outside.
        self.assertTrue(check(8900, 10000))
        # Workers may not claim more than the process spent beside the calling thread.
        with self.assertRaisesRegex(RuntimeError, "inconsistent worker"):
            check(9000, 10000)

    def test_the_first_run_warms_up_and_is_not_gated(self) -> None:
        runs: list[int] = []
        clock = Mock()
        clock.learn_calls.side_effect = [0, 1, 1, 2]
        clock.learn_elapsed.side_effect = [0, 1000, 1000, 10900]
        clock.learn_entry.return_value = b"apply"
        budget = Budget(clock, 5, resolution=0)
        with clocks([0, 10000, 10000, 20000]), \
                redirect_stdout(StringIO()) as output:
            budget.check("example", "apply", lambda: runs.append(len(runs)), 2)
        self.assertEqual(runs, [0, 1])
        self.assertTrue(budget.passed)
        self.assertIn("[(10000, 10000, 1000), (10000, 10000, 9900)], the first a warm-up at 90.000%", output.getvalue())
        with self.assertRaises(ValueError):
            budget.check("single", "apply", lambda: None, 1)

    def test_wrong_backend_entry_fails(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "expected apply"):
            self.run_gate(5, 9999, b"other")


if __name__ == "__main__":
    unittest.main()
