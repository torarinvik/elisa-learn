"""Measure synchronous CPU kernels inside the generated Python binding."""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import sysconfig
from collections.abc import Callable
from fractions import Fraction
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import get_clock_info, process_time_ns, thread_time_ns
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection
    from types import ModuleType

    from elisa_learn._types import FilePath

# A control that is not a sustained native workload passes through the native control a
# sustained caller uses instead: a reference implementation, a conversion of Python
# objects, a single step dominated by its crossing, or one-time setup.
FORM_KINDS = ("reference", "conversion", "single step", "setup")

# Credit only timed native bodies. Unattributed threads, wrapper work and
# outer instrumentation stay in the conservative outside-Elisa residual.
_CLOCK = """
#include <stdint.h>
#include <time.h>
static _Thread_local uint64_t elapsed, calls;
static _Thread_local const char *last_entry;
const char *learn_entry(void) { return last_entry; }
static uint64_t thread_ns(void) {
    struct timespec value;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value)) abort();
    return (uint64_t)value.tv_sec * 1000000000ULL + value.tv_nsec;
}
uint64_t learn_elapsed(void) { return elapsed; }
uint64_t learn_calls(void) { return calls; }
"""


# Process CPU includes native workers but can include unrelated threads too.
# Keep this interval separate from the calling-thread compliance gate.
_PROCESS_CLOCK = """
static _Thread_local uint64_t process_elapsed;
uint64_t learn_process_elapsed(void) { return process_elapsed; }
static uint64_t process_ns(void) {
    struct timespec value;
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &value)) abort();
    return (uint64_t)value.tv_sec * 1000000000ULL + value.tv_nsec;
}
"""


_WORKER_CLOCK = """
static _Thread_local int learn_in_kernel;
static _Thread_local uint64_t worker_elapsed, worker_tasks;
static _Thread_local uint64_t target_start, target_process_start;
void learn_start_target(void) {
    target_process_start = process_ns();
    target_start = thread_ns();
}
void learn_finish_target(void) {
    elapsed += thread_ns() - target_start;
    process_elapsed += process_ns() - target_process_start;
}
uint64_t learn_worker_elapsed(void) { return worker_elapsed; }
uint64_t learn_worker_tasks(void) { return worker_tasks; }
/* Inline execution is already included in the submitting thread's CPU. */
uint64_t learn_worker_ns(void) { return learn_in_kernel ? 0 : thread_ns(); }
void learn_charge_worker(uint64_t duration) {
    if (!learn_in_kernel) abort();
    worker_elapsed += duration;
    ++worker_tasks;
}
"""


_BINDING_CLOCK = """
static _Thread_local uint64_t preparation, cleanup;
uint64_t learn_preparation(void) { return preparation; }
uint64_t learn_cleanup(void) { return cleanup; }
"""


def _mark_preparation(lines: list[str], start: int, stop: int, markers: tuple[str, ...]) -> str:
    """Record offsets within the wrapper without crediting any of them to Elisa."""
    previous = start
    for number, marker in enumerate(markers):
        matches = [i for i in range(start + 1, stop) if marker in lines[i]]
        if len(matches) != 1 or matches[0] <= previous:
            raise ValueError(f"missing, repeated or out-of-order preparation marker: {marker}")
        previous = matches[0]
        lines[previous] = f"    learn_offsets[{number}] = thread_ns() - preparation;\n" + lines[previous]
    return (f"static _Thread_local uint64_t learn_offsets[{len(markers)}];\n"
            f"uint64_t learn_offset(unsigned i) {{ return i < {len(markers)} ? learn_offsets[i] : UINT64_MAX; }}\n")


def preparation_intervals(preparation: int, offsets: list[int]) -> tuple[int, ...]:
    """Partition preparation exactly, rejecting missing or inconsistent timings."""
    points = [0, *offsets, preparation]
    if any(end < start for start, end in zip(points, points[1:])):
        raise RuntimeError("inconsistent preparation clocks")
    return tuple(end - start for start, end in zip(points, points[1:]))


def instrument(source: str, module: str, entries: Collection[str], *, profile_binding: bool = False,
               preparation_markers: tuple[str, ...] = (), process_interval: bool = False,
               worker_cpu: bool = False) -> str:
    """Require one complete generated call for every selected entry."""
    lines = source.splitlines(keepends=True)
    if preparation_markers and not profile_binding:
        raise ValueError("preparation markers require binding profiling")
    clocks = _BINDING_CLOCK if profile_binding else ""
    # Worker targets read the process clock themselves; the interval around
    # each crossing is a diagnostic, and its clock reads are charged to the host.
    if process_interval or worker_cpu:
        clocks += _PROCESS_CLOCK
    if worker_cpu:
        if profile_binding:
            raise ValueError("worker timing cannot be combined with binding profiling")
        clocks += _WORKER_CLOCK
    if profile_binding and len(entries) != 1:
        raise ValueError("binding profiling requires one entry")
    for entry in entries:
        marker = f"elisa_pymodule_{module}_{entry}("
        host_rows = module == "_cpu" and entry in ("concrete_rows", "stream_actions", "known_outcomes")
        matches = [
            i for i, line in enumerate(lines)
            if ((host_rows and line.lstrip().startswith(f"return PyBool_FromLong({marker}"))
                or (module == "_cpu" and entry == "snapshot_fp32_slabs"
                    and line.lstrip().startswith(f"return PyLong_FromLongLong((long long){marker}"))
                or f" native_result = {marker}" in line or f" native_status = {marker}" in line
                or line.lstrip().startswith(marker))
            and line.rstrip().endswith(");")
        ]
        if len(matches) != 1:
            raise ValueError(f"cannot identify a unique native call for {entry}")
        i = matches[0]
        clocks += (f"static _Thread_local uint64_t count_{entry};\n"
                   f"uint64_t learn_calls_{entry}(void) {{ return count_{entry}; }}\n")
        if module == "_cpu" and entry == "train_flat_routes_with_workspace":
            # Count the rate column passed to the native call, independently of the caller's mode.
            if "&arg8_value," not in lines[i] or "ScheduledRouteUpdate arg8_value" not in source:
                raise ValueError("cannot identify the flat training update")
            clocks += ("static _Thread_local uint64_t scheduled_rates;\n"
                       "uint64_t learn_scheduled_rates(void) { return scheduled_rates; }\n")
        # These row adapters inspect Python objects. Count each crossing,
        # but charge even the Elisa loop to the host.
        # These wrappers allocate and publish Python storage. Only their
        # inner expansion or block copy earns native time.
        internal = module == "_cpu" and entry in (
            "fresh_prediction_targets", "fresh_replay_targets", "snapshot_fp32_slabs")
        if internal and not worker_cpu:
            raise ValueError("Python buffer publication requires internal kernel timing")
        if host_rows or internal:
            if profile_binding:
                raise ValueError("row classification is charged entirely to the host")
            lines[i] = f'    ++count_{entry};\n    ++calls; last_entry = "{entry}";\n' + lines[i]
            continue
        finish = "thread_ns()"
        if profile_binding:
            # Time the complete generated function, including early returns and
            # result conversion. Only the inner native interval earns credit.
            name = f"elisa_py_{entry}"
            args = "(PyObject *self, PyObject *args, PyObject *kwargs)"
            signature = f"static PyObject *{name}{args}"
            header = signature + " {\n"
            if lines.count(header) != 1 or lines.index(header) >= i:
                raise ValueError(f"cannot identify the binding for {entry}")
            start = lines.index(header)
            if "}\n" in lines[start:i]:
                raise ValueError(f"native call outside the binding for {entry}")
            if preparation_markers:
                clocks += _mark_preparation(lines, start, i, preparation_markers)
            reset = ("    for (unsigned i = 0; i < " + str(len(preparation_markers))
                     + "; ++i) learn_offsets[i] = UINT64_MAX;\n") if preparation_markers else ""
            lines[start] = (f"static PyObject *{name}_body{args};\n"
                            + header + reset
                            + "    preparation = thread_ns();\n"
                            + f"    PyObject *result = {name}_body(self, args, kwargs);\n"
                            + "    cleanup = thread_ns() - cleanup;\n"
                            + "    return result;\n}\n"
                            + f"static PyObject *{name}_body{args} {{\n")
            finish = "(cleanup = thread_ns())"
        lines[i] = ("    uint64_t started = thread_ns();\n" + lines[i]
                    + f'    elapsed += {finish} - started; ++count_{entry}; ++calls; last_entry = "{entry}";\n'
                    + ("    preparation = started - preparation;\n" if profile_binding else ""))
        if module == "_cpu" and entry == "train_flat_routes_with_workspace":
            lines[i] += "    scheduled_rates += arg8_value.rates.len;\n"
        if worker_cpu:
            lines[i] = ("    learn_in_kernel = 1;\n" + lines[i] + "    learn_in_kernel = 0;\n")
        if process_interval:
            lines[i] = ("    uint64_t process_started = process_ns();\n" + lines[i]
                        + "    process_elapsed += process_ns() - process_started;\n")
    return "#include <stdlib.h>\n" + _CLOCK + clocks + "".join(lines)


def binding_breakdown(total: int, native: int, preparation: int, cleanup: int) -> tuple[int, int, int]:
    """Return costs outside the kernel for one crossing, in nanoseconds."""
    residual = total - native - preparation - cleanup
    if native <= 0 or min(residual, preparation, cleanup) < 0:
        raise RuntimeError("inconsistent binding clocks")
    return preparation, cleanup, residual


def build(compiler: str, directory: FilePath, source: Path, module: str, entries: Collection[str], *,
          strict: bool = False, profile_binding: bool = False, preparation_markers: tuple[str, ...] = (),
          process_interval: bool = False, worker_cpu: bool = False) -> tuple[ModuleType, ctypes.CDLL]:
    """Use the shipping optimization level and load only this temporary build."""
    obj, source_text = compile_kernel(compiler, directory, source, strict=strict)
    return load_binding(directory, obj, source_text, module, entries, profile_binding=profile_binding,
                        preparation_markers=preparation_markers, process_interval=process_interval,
                        worker_cpu=worker_cpu)


def compile_kernel(compiler: str, directory: FilePath, source: Path, *, strict: bool = False) -> tuple[Path, str]:
    """Keep the same native object and generated source across timing variants."""
    directory = Path(directory)
    obj, wrapper = directory / "kernel.o", directory / "binding.c"
    flags = ["-Wnever-leak=strict", "-O2"]
    if strict:
        flags.append("-fstrict-fp")
    for mode, output in (("obj", obj), ("pymodule-c", wrapper)):
        subprocess.run([compiler, *flags, "-emit", mode, "-o", output, source],
                       env=dict(os.environ, ELISA_STAGE1_PIC="1", PYTHON_BIN=sys.executable),
                       check=True, timeout=180)
    return obj, wrapper.read_text()


def load_binding(directory: FilePath, obj: Path, source_text: str, module: str, entries: Collection[str], *,
                 profile_binding: bool = False, preparation_markers: tuple[str, ...] = (),
                 process_interval: bool = False, worker_cpu: bool = False) -> tuple[ModuleType, ctypes.CDLL]:
    directory = Path(directory)
    wrapper = directory / "binding.c"
    wrapper.write_text(instrument(source_text, module, entries, profile_binding=profile_binding,
                                  preparation_markers=preparation_markers, process_interval=process_interval,
                                  worker_cpu=worker_cpu))
    binary = directory / (module + sysconfig.get_config_var("EXT_SUFFIX"))
    link = ["-shared"]
    if sys.platform == "darwin":
        link = ["-bundle", "-undefined", "dynamic_lookup"]
        if module == "_cpu":
            link += ["-framework", "Accelerate"]
    subprocess.run(["cc", "-O2", "-fPIC", *link, "-I", sysconfig.get_path("include"), wrapper, obj,
                    os.environ["ELISA_RUNTIME_OBJ"], "-lm", "-o", binary], check=True, timeout=35)
    spec = spec_from_file_location(module, binary)
    extension = module_from_spec(spec)
    spec.loader.exec_module(extension)
    if Path(extension.__file__).resolve() != binary.resolve():
        raise RuntimeError("expected the instrumented CPU backend")
    print(f"Instrumented CPU backend {binary}")
    return extension, ctypes.CDLL(str(binary))


# Process CPU advances in ticks (1 µs on macOS) while the thread clock counts nanoseconds,
# so a call that stays almost entirely in Elisa can read a little more native than process time.
PROCESS_RESOLUTION_NS = round(get_clock_info("process_time").resolution * 1e9)


def outside_percent(total: int, native: int, calls: int, *, expected: int = 1, resolution: int = 0) -> Fraction:
    """Upper bound on the share outside Elisa when `total` comes from a clock of `resolution` ns.

    The difference of two truncated readings is at most one tick short, so the bound charges
    that tick to the host and accepts native time up to it.
    """
    bound = total + resolution
    if expected < 1 or calls != expected or resolution < 0 or not 0 < native <= bound:
        raise RuntimeError(f"invalid CPU sample ({calls} calls, {native} native ns, {total} process ns)")
    return Fraction(100 * (bound - native), bound)


def thread_outside_percent(thread_total: int, native: int, process_total: int, workers: int = 0) -> Fraction:
    """Share outside Elisa, read on the calling thread's clock that also times native bodies.

    ``native`` is the calling thread's time inside native bodies and ``workers`` the native
    time of worker tasks. Process CPU beyond the calling thread and its workers is charged to
    the host as read; the process clock's tick bounds how much of it can go unseen.
    """
    if not 0 < native <= thread_total or workers < 0:
        raise RuntimeError(f"invalid CPU sample ({native} native ns, {thread_total} thread ns)")
    unattributed = max(0, process_total - thread_total - workers)
    cpu = thread_total + workers + unattributed
    return Fraction(100 * (thread_total - native + unattributed), cpu)


class Budget:
    def __init__(self, clock: ctypes.CDLL, limit: int, *, process_interval: bool = False, worker_cpu: bool = False,
                 resolution: int = PROCESS_RESOLUTION_NS) -> None:
        self.clock = clock
        self.resolution = resolution
        self.elapsed = clock.learn_elapsed
        self.calls = clock.learn_calls
        self.elapsed.restype = self.calls.restype = ctypes.c_uint64
        self.entry = clock.learn_entry
        self.entry.restype = ctypes.c_char_p
        self.process_elapsed = clock.learn_process_elapsed if process_interval else None
        if self.process_elapsed is not None:
            self.process_elapsed.restype = ctypes.c_uint64
        self.worker_elapsed = clock.learn_worker_elapsed if worker_cpu else None
        if worker_cpu:
            self.worker_tasks = clock.learn_worker_tasks
            self.worker_elapsed.restype = self.worker_tasks.restype = ctypes.c_uint64
        self.limit = limit
        self.passed = True
        # The peak of every native control by name; a name measured twice cannot be bound to.
        self.native_peaks: dict[str, Fraction] = {}
        self.native_counts: dict[str, int] = {}

    def check(self, name: str, entry: str, run: Callable[[], object], repeats: int, *, expected_calls: int | dict[str, int] = 1,
              form: tuple[str, str] | None = None) -> None:
        """Gate `run`, or, with `form=(kind, native)`, gate it through the native control `native`.

        The native control must already be measured under exactly that name.
        """
        self.bindable(name, form)
        schedule = expected_calls if isinstance(expected_calls, dict) else {}
        counters = {}
        if isinstance(expected_calls, dict):
            if entry not in schedule or any(type(n) is not int or n < 1 for n in schedule.values()):
                raise ValueError("expected positive crossing counts including the final entry")
            for kernel in schedule:
                counter = getattr(self.clock, f"learn_calls_{kernel}")
                counter.restype = ctypes.c_uint64
                counters[kernel] = counter
            expected_calls = sum(schedule.values())
        samples = []
        raw, intervals, workers = [], [], []
        # The first call of a control resolves lazily bound symbols and meets cold caches once.
        # Every run is printed and counted by the caller's own checks; the first is not gated.
        if repeats < 2:
            raise ValueError("a gated control needs a warm-up run and at least one sample")
        for _ in range(repeats):
            initial = {kernel: read() for kernel, read in counters.items()}
            previous, count = self.elapsed(), self.calls()
            if self.process_elapsed is not None:
                before = self.process_elapsed()
            if self.worker_elapsed is not None:
                prior_cpu, prior_tasks = self.worker_elapsed(), self.worker_tasks()
            # The thread interval encloses the process interval.
            thread_start = thread_time_ns()
            start = process_time_ns()
            run()
            total = process_time_ns() - start
            thread_total = thread_time_ns() - thread_start
            native = self.elapsed() - previous
            crossings = self.calls() - count
            caller = outside_percent(total, native, crossings, expected=expected_calls, resolution=self.resolution)
            if self.entry() != entry.encode("ascii"):
                raise RuntimeError(f"{name} expected {entry}")
            if counters:
                actual = {kernel: read() - initial[kernel] for kernel, read in counters.items()}
                if actual != schedule:
                    raise RuntimeError(f"{name} expected crossings {schedule}, observed {actual}")
            raw.append((total, thread_total, native))
            if self.process_elapsed is not None:
                interval = self.process_elapsed() - before
                intervals.append((interval, outside_percent(total, interval, crossings, expected=expected_calls, resolution=self.resolution)))
            extra = 0
            if self.worker_elapsed is not None:
                extra = self.worker_elapsed() - prior_cpu
                tasks = self.worker_tasks() - prior_tasks
                # The whole caller plus workers must fit the process sample.
                # Timed bodies also have to fit any narrower crossing interval.
                overclaimed = (thread_total + extra > total + self.resolution
                               or (self.process_elapsed is not None and native + extra > interval))
                if extra < 0 or tasks < 0 or (not tasks and extra) or (extra and overclaimed):
                    raise RuntimeError(f"inconsistent worker CPU accounting {tasks=} {native=} {extra=} {thread_total=} {total=}")
                workers.append((tasks, extra, float(caller)))
            samples.append(thread_outside_percent(thread_total, native, total, extra))
        if schedule:
            print(f"  {name} verified crossings per sample {schedule}")
        if workers:
            print(f"  {name} (worker tasks, extra native ns, calling-thread residual %) {workers}")
        if intervals:
            durations, outside = zip(*intervals)
            print(f"  {name} all-thread CPU during call ns {durations}, "
                  f"outside interval {float(min(outside)):.3f}–{float(max(outside)):.3f}% (diagnostic)")
        warm_up = samples.pop(0)
        print(f"  {name} {entry} (process ns, calling-thread ns, calling-thread native ns) {raw}, the first a warm-up "
              f"at {float(warm_up):.3f}%")
        peak = max(samples)
        crossings_label = "one crossing" if expected_calls == 1 else f"{expected_calls} crossings"
        print(f"  {name} outside Elisa {float(min(samples)):.3f}–{float(peak):.3f}%, {len(samples)} measured, {crossings_label} each, "
              f"10% {peak <= 10}, 5% {peak <= 5}, 1% {peak <= 1}, {self.record(name, peak, form)}")

    def bindable(self, name: str, form: tuple[str, str] | None) -> None:
        """Refuse a form of an unknown kind, or one whose native control was not measured exactly once."""
        if form is None:
            return
        kind, native = form
        if kind not in FORM_KINDS:
            raise ValueError(f"{name}: unknown form {kind!r}")
        if self.native_counts.get(native) != 1:
            raise ValueError(f"{name}: measure {native!r} once, as a native control, before its {kind}")

    def record(self, name: str, peak: Fraction, form: tuple[str, str] | None = None) -> str:
        """Count the control's highest sample against the limit, or its form against its native control's."""
        self.bindable(name, form)
        if form is None:
            self.native_peaks[name] = peak
            self.native_counts[name] = self.native_counts.get(name, 0) + 1
            within = peak <= self.limit
            verdict = f"selected {self.limit}% {within}"
        else:
            kind, native = form
            within = self.native_peaks[native] <= self.limit
            verdict = f"{kind} of {native}, selected {self.limit}% {within}"
        self.passed &= within
        return verdict
