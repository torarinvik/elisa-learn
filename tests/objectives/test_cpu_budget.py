"""The CPU gate includes conversion and rejects missing or misrouted native work."""

from __future__ import annotations

import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from io import StringIO
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock, patch

from benchmarks._cpu_budget import (
    Budget,
    binding_breakdown,
    instrument,
    outside_percent,
    preparation_intervals,
    thread_outside_percent,
)

if TYPE_CHECKING:
    from array import array
    from collections.abc import Callable, Iterator

    from elisa_learn._types import BlockOptimizer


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

    def test_flat_team_throughput_excludes_warmup_windows(self) -> None:
        from benchmarks.teams import WARM_UP_WINDOWS, measure_sequences

        durations = [9_000_000] * WARM_UP_WINDOWS + [3_000_000, 1_000_000, 2_000_000]
        ticks = [tick for duration in durations for tick in (0, duration)]
        output = StringIO()
        with patch("benchmarks.teams.perf_counter_ns", side_effect=ticks), redirect_stdout(output):
            measure_sequences(3, False, packed_routes=True, flat_parameters=True, sustained_calls=1)
        # Each measured window processes 28 batches of 32 rows in a median of 2 ms.
        self.assertIn(f"wall ns {durations}, 448000.0 rows/s", output.getvalue())

    def test_retained_layout_releases_buffers_when_training_is_rejected(self) -> None:
        from benchmarks import flat_routes
        from elisa_learn import _cpu

        with patch.object(_cpu, "train_retained_routes", return_value=False) as train, \
                patch.object(_cpu, "release_routes", wraps=_cpu.release_routes) as release:
            with self.assertRaisesRegex(RuntimeError, "native training rejected"):
                flat_routes.measure(3, False, "retained", "adam")
            release.assert_called_once_with(train.call_args.args[0])

    def test_flat_entry_carries_the_budget_of_the_separate_layout(self) -> None:
        from benchmarks import flat_routes

        shares = {"separate": 19, "flat": 2, "retained": 3}

        def measured(count: int, accumulate: bool, layout: str, optimizer: BlockOptimizer,
                     budget: Budget) -> tuple[str, list[tuple[int, int, int]]]:
            return "same", [(100, 100 - shares[layout], 1)]

        for flat_share, passed in ((2, True), (11, False)):
            shares["flat"] = flat_share
            budget = Budget(Mock(), 10, resolution=0)
            options = Mock(accumulate=False, optimizer="adam")
            with patch.object(flat_routes, "measure", side_effect=measured), redirect_stdout(StringIO()) as output:
                flat_routes.measure_layouts(options, tuple(flat_routes.ENTRIES), budget)
            self.assertIs(budget.passed, passed)
            self.assertEqual(set(budget.native_counts), {flat_routes.layout_name(layout, count)
                                                         for layout in ("flat", "retained") for count in (3, 32, 128, 512)})
            self.assertIn("conversion of flat routes, 3 experts", output.getvalue())

        budget = Budget(Mock(), 10, resolution=0)
        with patch.object(flat_routes, "measure", side_effect=measured), redirect_stdout(StringIO()):
            flat_routes.measure_layouts(Mock(accumulate=False, optimizer="adam"), ("separate",), budget)
        self.assertFalse(budget.passed)

    def test_retained_training_checks_its_own_entry_and_every_window(self) -> None:
        from benchmarks.teams import WARM_UP_WINDOWS, measure_sequences

        budget = Mock()
        budget.elapsed.return_value = 0
        budget.calls.side_effect = range(0, 4 * (WARM_UP_WINDOWS + 3), 2)
        counter = budget.clock.learn_calls_train_retained_routes
        counter.side_effect = range(0, 4 * (WARM_UP_WINDOWS + 3), 2)
        budget.entry.return_value = b"train_retained_routes"
        with patch("benchmarks.teams.check_samples") as check, redirect_stdout(StringIO()):
            measure_sequences(3, False, budget, optimizer="adam", packed_routes=True,
                              retained_parameters=True, sustained_calls=2)
        count, samples, observed, crossings, form, _ = check.call_args.args
        self.assertEqual((count, len(samples), crossings, form), (3, 3, 2, None))
        self.assertIs(observed, budget)
        self.assertEqual([sample[2] for sample in samples], [2, 2, 2])
        # Correct total and final entry, but the first call used another function.
        budget.calls.side_effect = range(0, 4 * (WARM_UP_WINDOWS + 3), 2)
        counter.side_effect = range(2 * (WARM_UP_WINDOWS + 3))
        with self.assertRaisesRegex(RuntimeError, "2 times, measured 1"), redirect_stdout(StringIO()):
            measure_sequences(3, False, budget, optimizer="adam", packed_routes=True,
                              retained_parameters=True, sustained_calls=2)
        counter.side_effect = range(2 * (WARM_UP_WINDOWS + 3))
        budget.entry.return_value = b"train_flat_routes_with_workspace"
        budget.calls.side_effect = None
        budget.calls.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "expected native train_retained_routes"), redirect_stdout(StringIO()):
            measure_sequences(3, False, budget, optimizer="adam", packed_routes=True,
                              retained_parameters=True, sustained_calls=1)

    def test_rate_reference_checks_every_crossing_and_binds_to_scheduled_training(self) -> None:
        from benchmarks.flat_routes import RATE_ENTRIES, measure_rate_schedules

        clock = Mock()
        budget = Budget(clock, 10, resolution=0)
        clock.learn_calls.side_effect = [0, 28, 28, 30]
        clock.learn_calls_finite_fp32_bits.side_effect = [0, 0, 0, 1]
        clock.learn_entry.side_effect = [RATE_ENTRIES[0].encode()] * 2
        clock.learn_elapsed.side_effect = [0, 50, 50, 145]
        clock.learn_calls_train_flat_routes_with_workspace.side_effect = [0, 28, 28, 29]
        clock.learn_scheduled_rates.side_effect = [0, 0, 0, 28]
        with patch("benchmarks.flat_routes.process_time_ns", side_effect=[0, 100, 100, 200]), redirect_stdout(StringIO()):
            measure_rate_schedules(3, False, "adam", budget, samples=1)
        self.assertTrue(budget.passed)
        self.assertEqual(budget.native_counts, {"scheduled rates, 3 experts": 1})

        clock.learn_calls.side_effect = [0, 28]
        clock.learn_calls_finite_fp32_bits.side_effect = [0, 0]
        clock.learn_entry.side_effect = [RATE_ENTRIES[0].encode()]
        clock.learn_elapsed.side_effect = [0, 50]
        clock.learn_scheduled_rates.side_effect = [0]
        clock.learn_calls_train_flat_routes_with_workspace.side_effect = [0, 27]
        with self.assertRaisesRegex(RuntimeError, "unexpected crossing count"):
            measure_rate_schedules(3, False, "adam", budget, samples=1)

    def test_scheduled_training_rejects_a_missing_rate_column(self) -> None:
        from benchmarks.flat_routes import RATE_ENTRIES, measure_rate_schedules

        clock = Mock()
        budget = Budget(clock, 10)
        clock.learn_calls.side_effect = [0, 28, 28, 30]
        clock.learn_calls_finite_fp32_bits.side_effect = [0, 0, 0, 1]
        clock.learn_entry.return_value = RATE_ENTRIES[0].encode()
        clock.learn_elapsed.side_effect = [0, 50, 50, 145]
        clock.learn_calls_train_flat_routes_with_workspace.side_effect = [0, 28, 28, 29]
        clock.learn_scheduled_rates.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "unexpected scheduled rate count"), redirect_stdout(StringIO()):
            measure_rate_schedules(3, False, "adam", budget, samples=1)

    def test_scheduled_training_requires_native_rate_validation(self) -> None:
        from benchmarks.flat_routes import RATE_ENTRIES, measure_rate_schedules

        clock = Mock()
        budget = Budget(clock, 10)
        clock.learn_calls.side_effect = [0, 28, 28, 29]
        clock.learn_entry.return_value = RATE_ENTRIES[0].encode()
        clock.learn_elapsed.side_effect = [0, 50, 50, 145]
        clock.learn_calls_train_flat_routes_with_workspace.side_effect = [0, 28, 28, 29]
        clock.learn_scheduled_rates.side_effect = [0, 0, 0, 28]
        clock.learn_calls_finite_fp32_bits.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "unexpected rate validation count"), redirect_stdout(StringIO()):
            measure_rate_schedules(3, False, "adam", budget, samples=1)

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

    def test_binding_profile_requires_the_matching_wrapper(self) -> None:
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

    def test_preparation_markers_must_be_unique_and_ordered_inside_the_binding(self) -> None:
        header = "static PyObject *elisa_py_apply(PyObject *self, PyObject *args, PyObject *kwargs) {\n"
        call = "    bool native_result = elisa_pymodule_example_apply(value);\n"
        source = header + "    layers();\n    check_buffers();\n" + call + "}\n"
        markers = ("layers();", "check_buffers();")
        timed = instrument(source, "example", ["apply"], profile_binding=True, preparation_markers=markers)
        self.assertLess(timed.index("learn_offsets[0] = thread_ns()"), timed.index("layers();"))
        self.assertLess(timed.index("layers();"), timed.index("learn_offsets[1] = thread_ns()"))
        self.assertLess(timed.index("check_buffers();"), timed.index("started = thread_ns()"))
        for invalid in (markers[::-1], ("missing",), markers * 2):
            with self.assertRaises(ValueError):
                instrument(source, "example", ["apply"], profile_binding=True, preparation_markers=invalid)
        with self.assertRaises(ValueError):
            instrument(source, "example", ["apply"], preparation_markers=markers)

    def test_preparation_intervals_partition_the_original_charge(self) -> None:
        self.assertEqual(preparation_intervals(65, [8, 40, 40]), (8, 32, 0, 25))
        for offsets in ([-1], [40, 39], [66], [2**64 - 1]):
            with self.assertRaises(RuntimeError):
                preparation_intervals(65, offsets)

    def test_binding_time_stays_outside_elisa(self) -> None:
        costs = binding_breakdown(1000, 900, 60, 30)
        self.assertEqual(costs, (60, 30, 10))
        self.assertEqual(outside_percent(1000, 900, 1), 10)
        for sample in ((1000, 900, 60, 41), (1000, 0, 0, 0), (1000, 900, -1, 0)):
            with self.assertRaises(RuntimeError):
                binding_breakdown(*sample)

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
        from benchmarks.teams import check_samples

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
                budget = Budget(Mock(), limit, resolution=1)
                with redirect_stdout(StringIO()):
                    check_samples(2, [(total - 1, native, 1)], budget, 1)
                self.assertEqual(budget.passed, delta <= 0)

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


class RouteBudget(unittest.TestCase):
    def test_momentum_digest_tracks_velocity_without_an_adam_clock(self) -> None:
        from benchmarks.teams import TrainingRoute, make_team, noise, sequence_digest

        team = make_team(3, "momentum")
        team.sleep(2)
        results = team.train_routes([TrainingRoute(noise(96, 1), noise(64, 5))], eta=0.001)
        expected = sequence_digest(team, results, "momentum")
        for trainer in (team.router, team.experts[0]):
            velocity = trainer.network.layers[0].velocity
            saved = velocity[:]
            velocity[0] += 1
            self.assertNotEqual(sequence_digest(team, results, "momentum"), expected)
            del velocity[:]
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                sequence_digest(team, results, "momentum")
            velocity[:] = saved
        idle = team.experts[2].network
        idle.layers[0].velocity.pop()
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            sequence_digest(team, results, "momentum")
        del idle.layers[0].velocity[:]
        self.assertEqual(sequence_digest(team, results, "momentum"), expected)
        idle._adam_steps = 1
        with self.assertRaisesRegex(RuntimeError, "Adam clock"):
            sequence_digest(team, results, "momentum")

    def test_selected_moment_replacement_changes_only_the_requested_storage(self) -> None:
        from benchmarks.teams import (
            TrainingRoute,
            make_team,
            noise,
            replace_selected_moment,
            sequence_digest,
        )

        for optimizer in ("adam", "momentum"):
            team = make_team(3, optimizer)
            results = team.train_routes([TrainingRoute(noise(96, 1), noise(64, 5))], eta=0.001)
            expected = sequence_digest(team, results, optimizer)
            selected = team.experts[team._choice["chosen"][0]].network.layers[0]
            for index in (1, 2):
                with self.subTest(optimizer=optimizer, index=index):
                    velocity, second = selected.velocity, selected.second_moment
                    replace_selected_moment(team, optimizer, index)
                    replace_second = optimizer == "adam" and index == 2
                    self.assertEqual(selected.velocity is velocity, replace_second)
                    self.assertEqual(selected.second_moment is second, not replace_second)
                    self.assertEqual(sequence_digest(team, results, optimizer), expected)


class SequenceBudget(unittest.TestCase):
    def test_epoch_gate_requires_all_crossings_in_each_sample(self) -> None:
        for calls in (5, 6, 7):
            clock = Mock()
            clock.learn_calls.side_effect = [4, 4 + calls, 4 + calls, 4 + 2 * calls]
            clock.learn_elapsed.side_effect = [0, 9600, 9600, 19200]
            clock.learn_process_elapsed.side_effect = [0, 9800, 9800, 19600]
            clock.learn_entry.return_value = b"train_sequence"
            budget = Budget(clock, 5, process_interval=True, resolution=0)
            with clocks([0, 10000, 10000, 20000]), redirect_stdout(StringIO()):
                if calls == 6:
                    budget.check("epoch", "train_sequence", lambda: None, 2, expected_calls=6)
                    self.assertTrue(budget.passed)
                else:
                    with self.assertRaisesRegex(RuntimeError, "invalid CPU sample"):
                        budget.check("epoch", "train_sequence", lambda: None, 2, expected_calls=6)

    def test_epoch_gate_detects_substitution_with_matching_total_and_last_entry(self) -> None:
        clock = Mock()
        clock.learn_calls.side_effect = [0, 6, 6, 12]
        clock.learn_elapsed.side_effect = [0, 9600, 9600, 19200]
        clock.learn_entry.return_value = b"train_sequence"
        clock.learn_calls_epoch_order_from_seed.side_effect = [0, 2, 2, 3]
        clock.learn_calls_shuffled_chunk.side_effect = [0, 2, 2, 5]
        clock.learn_calls_train_sequence.side_effect = [0, 2, 2, 4]
        budget = Budget(clock, 10, resolution=0)
        schedule = {"epoch_order_from_seed": 2, "shuffled_chunk": 2, "train_sequence": 2}
        with clocks([0, 10000, 10000, 20000]), self.assertRaisesRegex(RuntimeError, "expected crossings"):
            budget.check("epoch", "train_sequence", lambda: None, 2, expected_calls=schedule)

    def test_epoch_gate_rejects_wrong_order_and_restores_backend(self) -> None:
        from benchmarks.multilayer import _FIT_ENTRIES, measure_fit
        from elisa_learn import _cpu

        def check(label: str, entry: str, run: Callable[..., Any], repeats: int, *,
                  expected_calls: dict[str, int]) -> None:
            self.assertEqual((entry, repeats, expected_calls), ("train_sequence", 5, dict.fromkeys(_FIT_ENTRIES, 2)))
            for _ in range(repeats):
                run()

        installed = {name: getattr(_cpu, name) for name in _FIT_ENTRIES}
        extension = Mock(**installed)

        def reversed_order(seed: int, order: array[int]) -> bool:
            self.assertTrue(installed["epoch_order_from_seed"](seed, order))
            order.reverse()
            return True

        extension.epoch_order_from_seed = reversed_order
        with self.assertRaisesRegex(RuntimeError, "instrumentation changed"):
            measure_fit(2, (2, 3, 1), 8, Mock(check=check), extension)
        for name, implementation in installed.items():
            self.assertIs(getattr(_cpu, name), implementation)

    def test_sequence_gate_detects_wrong_loss_and_restores_installed_backend(self) -> None:
        from benchmarks.multilayer import measure
        from elisa_learn import _cpu

        def check(label: str, entry: str, run: Callable[..., Any], repeats: int, *,
                  form: tuple[str, str] | None = None) -> None:
            self.assertEqual(entry, "train_sequence")
            self.assertEqual(repeats, 3)
            self.assertIsNone(form)
            for _ in range(repeats):
                run()

        installed = _cpu.train_sequence
        extension = Mock()
        extension.train_sequence.side_effect = lambda *args: installed(*args) + 1.0
        with redirect_stdout(StringIO()), self.assertRaisesRegex(RuntimeError, "instrumentation changed"):
            measure(2, (2, 3, 1), steps=4, supervised=True, budget=Mock(check=check), extension=extension)
        self.assertEqual(extension.train_sequence.call_count, 3)
        self.assertIs(_cpu.train_sequence, installed)

    def test_replay_gate_rejects_corrupt_snapshot_even_with_correct_scales(self) -> None:
        from benchmarks.multilayer import measure_replay
        from elisa_learn import _cpu

        installed = _cpu.snapshot_replay

        def corrupt(*args: Any) -> bool:
            valid = installed(*args)
            args[-2][0] ^= 1
            return valid

        def check(label: str, entry: str, run: Callable[..., Any], repeats: int, *,
                  expected_calls: dict[str, int]) -> None:
            self.assertEqual((entry, repeats, expected_calls), ("snapshot_replay", 5, {"snapshot_replay": 16}))
            for _ in range(repeats):
                run()

        extension = Mock(snapshot_replay=corrupt, replay_scales=_cpu.replay_scales)
        with self.assertRaisesRegex(RuntimeError, "index snapshot"):
            measure_replay(16, 4, False, Mock(check=check), extension)
        self.assertIs(_cpu.snapshot_replay, installed)
