"""The native clocks charge conversion to the host and reject missing or misrouted native work."""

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
    def test_clocked_commands_require_a_measured_sample_before_building(self) -> None:
        from benchmarks import estimation, objectives, stateful

        for command in (estimation, objectives, stateful):
            argv = [command.__name__, *(["--native-clocks"] if command is not estimation else []), "--repeats", "1"]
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

    def test_known_outcome_lookup_is_charged_to_the_host(self) -> None:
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

    def reported(self, native: int, entry: bytes = b"apply", total: int = 10000) -> str:
        clock = Mock()
        clock.learn_calls.side_effect = [0, 1, 1, 2]
        clock.learn_elapsed.side_effect = [0, native, native, 2 * native]
        clock.learn_entry.return_value = entry
        with clocks([0, total, total, 2 * total]), redirect_stdout(StringIO()) as output:
            Budget(clock, resolution=0).check("example", "apply", lambda: None, 2)
        return output.getvalue()

    def test_a_control_reports_its_native_time_and_the_share_outside(self) -> None:
        self.assertIn("example in Elisa 9.9 µs, outside 1.000–1.000%, 1 measured, one crossing each", self.reported(9900))
        self.assertIn("example in Elisa 1.0 µs, outside 90.000–90.000%", self.reported(1000))

    def test_worker_interval_cannot_override_the_calling_thread(self) -> None:
        clock = Mock()
        clock.learn_calls.side_effect = [0, 1, 1, 2]
        clock.learn_elapsed.side_effect = [0, 100, 100, 200]
        clock.learn_process_elapsed.side_effect = [0, 9900, 9900, 19800]
        clock.learn_entry.return_value = b"apply"
        budget = Budget(clock, process_interval=True, resolution=0)
        output = StringIO()
        with clocks([0, 10000, 10000, 20000]), redirect_stdout(output):
            budget.check("parallel", "apply", lambda: None, 2)
        self.assertIn("outside interval 1.000", output.getvalue())
        self.assertIn("in Elisa 0.1 µs, outside 99.000", output.getvalue())

    def test_only_measured_worker_durations_are_credited(self) -> None:
        def check(tasks: int, worker: int, interval: int, extra_caller: int = 0) -> str:
            clock = Mock()
            clock.learn_calls.side_effect = [10, 11, 11, 12]
            clock.learn_elapsed.side_effect = [200, 1200, 1200, 2200]
            clock.learn_process_elapsed.side_effect = [50, 50 + interval, 50 + interval, 50 + 2 * interval]
            clock.learn_worker_tasks.side_effect = [4, 4 + tasks, 4 + tasks, 4 + 2 * tasks]
            clock.learn_worker_elapsed.side_effect = [800, 800 + worker, 800 + worker, 800 + 2 * worker]
            clock.learn_entry.return_value = b"apply"
            budget = Budget(clock, process_interval=True, worker_cpu=True, resolution=0)
            # The process spends 10 µs a call; the workers' part of it is not the calling thread's.
            caller = 10000 - worker + extra_caller
            with patch("benchmarks._cpu_budget.process_time_ns", side_effect=[0, 10000, 10000, 20000]), \
                    patch("benchmarks._cpu_budget.thread_time_ns", side_effect=[0, caller, caller, 2 * caller]), \
                    redirect_stdout(StringIO()) as output:
                budget.check("parallel", "apply", lambda: None, 2)
            return output.getvalue()

        for percent in (1, 5, 10):
            self.assertIn(f"outside {percent}.000–{percent}.000%", check(2, 9000 - 100 * percent, 9999))
        # The native bodies fit in the interval, but the whole caller plus
        # workers would exceed the process clock by one nanosecond.
        with self.assertRaisesRegex(RuntimeError, "inconsistent worker"):
            check(2, 8900, 9999, extra_caller=1)
        for tasks in (0, 1):
            self.assertIn("outside 90.000–90.000%", check(tasks, 0, 9900))
        for invalid in ((0, 100, 9900), (2, 9000, 9900), (-1, 0, 9900), (2, -1, 9900)):
            with self.assertRaisesRegex(RuntimeError, "inconsistent worker"):
                check(*invalid)

    def test_workers_without_crossing_intervals_are_bounded_by_process_cpu(self) -> None:
        def check(worker: int, process: int) -> str:
            clock = Mock()
            clock.learn_calls.side_effect = [10, 11, 11, 12]
            clock.learn_elapsed.side_effect = [200, 1200, 1200, 2200]
            clock.learn_worker_tasks.side_effect = [4, 6, 6, 8]
            clock.learn_worker_elapsed.side_effect = [800, 800 + worker, 800 + worker, 800 + 2 * worker]
            clock.learn_entry.return_value = b"apply"
            budget = Budget(clock, worker_cpu=True, resolution=0)
            caller = 1100
            with patch("benchmarks._cpu_budget.process_time_ns", side_effect=[0, process, process, 2 * process]), \
                    patch("benchmarks._cpu_budget.thread_time_ns", side_effect=[0, caller, caller, 2 * caller]), \
                    redirect_stdout(StringIO()) as output:
                budget.check("parallel", "apply", lambda: None, 2)
            self.assertNotIn("outside interval", output.getvalue())
            clock.learn_process_elapsed.assert_not_called()
            return output.getvalue()

        # 1,100 ns on the calling thread, 1,000 of them native, and 8,900 on workers: 1% outside.
        self.assertIn("outside 1.000–1.000%", check(8900, 10000))
        # Workers may not claim more than the process spent beside the calling thread.
        with self.assertRaisesRegex(RuntimeError, "inconsistent worker"):
            check(9000, 10000)

    def test_the_first_run_warms_up_and_is_reported_apart(self) -> None:
        runs: list[int] = []
        clock = Mock()
        clock.learn_calls.side_effect = [0, 1, 1, 2]
        clock.learn_elapsed.side_effect = [0, 1000, 1000, 10900]
        clock.learn_entry.return_value = b"apply"
        budget = Budget(clock, resolution=0)
        with clocks([0, 10000, 10000, 20000]), \
                redirect_stdout(StringIO()) as output:
            budget.check("example", "apply", lambda: runs.append(len(runs)), 2)
        self.assertEqual(runs, [0, 1])
        self.assertIn("in Elisa 9.9 µs, outside 1.000–1.000%, 1 measured", output.getvalue())
        self.assertIn("[(10000, 10000, 1000), (10000, 10000, 9900)], the first a warm-up at 90.000%", output.getvalue())
        with self.assertRaises(ValueError):
            budget.check("single", "apply", lambda: None, 1)

    def test_work_on_a_thread_of_its_own_is_compared_with_the_process(self) -> None:
        clock = Mock()
        clock.learn_elapsed.side_effect = [0, 90, 90, 180]
        clock.learn_calls.side_effect = [0, 1, 1, 2]
        clock.learn_entry.return_value = b"fit"

        def check(own_thread: bool) -> str:
            printed = StringIO()
            with patch("benchmarks._cpu_budget.process_time_ns", side_effect=[0, 100, 100, 200]), \
                    patch("benchmarks._cpu_budget.thread_time_ns", side_effect=[0, 5, 5, 10]), redirect_stdout(printed):
                Budget(clock, resolution=0).check("example", "fit", lambda: None, 2, own_thread=own_thread)
            return printed.getvalue()

        self.assertIn("outside 10.000–10.000%", check(own_thread=True))
        clock.learn_elapsed.side_effect, clock.learn_calls.side_effect = [0, 90, 90, 180], [0, 1, 1, 2]
        with self.assertRaisesRegex(RuntimeError, "invalid CPU sample"):
            check(own_thread=False)

    def test_wrong_backend_entry_fails(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "expected apply"):
            self.reported(9999, b"other")


if __name__ == "__main__":
    unittest.main()
