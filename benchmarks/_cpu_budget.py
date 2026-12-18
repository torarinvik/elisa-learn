"""Measure synchronous CPU kernels inside the generated Python binding."""
import ctypes
import os
import subprocess
import sys
import sysconfig
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import process_time_ns

# Only the calling thread's native work is credited. Other threads and
# instrumentation stay in the conservative outside-Elisa residual.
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


_BINDING_CLOCK = """
static _Thread_local uint64_t preparation, cleanup;
uint64_t learn_preparation(void) { return preparation; }
uint64_t learn_cleanup(void) { return cleanup; }
"""


def _mark_preparation(lines, start, stop, markers):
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


def preparation_intervals(preparation, offsets):
    """Partition preparation exactly, rejecting missing or inconsistent timings."""
    points = [0, *offsets, preparation]
    if any(end < start for start, end in zip(points, points[1:])):
        raise RuntimeError("inconsistent preparation clocks")
    return tuple(end - start for start, end in zip(points, points[1:]))


def instrument(source, module, entries, *, profile_binding=False, preparation_markers=(), process_interval=False):
    """Require one complete generated call for every selected entry."""
    lines = source.splitlines(keepends=True)
    if preparation_markers and not profile_binding:
        raise ValueError("preparation markers require binding profiling")
    clocks = _BINDING_CLOCK if profile_binding else ""
    if process_interval:
        clocks += _PROCESS_CLOCK
    if profile_binding and len(entries) != 1:
        raise ValueError("binding profiling requires one entry")
    for entry in entries:
        marker = f"elisa_pymodule_{module}_{entry}("
        matches = [
            i for i, line in enumerate(lines)
            if (f" native_result = {marker}" in line or line.lstrip().startswith(marker))
            and line.rstrip().endswith(");")
        ]
        if len(matches) != 1:
            raise ValueError(f"cannot identify a unique native call for {entry}")
        i = matches[0]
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
                    + f'    elapsed += {finish} - started; ++calls; last_entry = "{entry}";\n'
                    + ("    preparation = started - preparation;\n" if profile_binding else ""))
        if process_interval:
            lines[i] = ("    uint64_t process_started = process_ns();\n" + lines[i]
                        + "    process_elapsed += process_ns() - process_started;\n")
    return "#include <stdlib.h>\n" + _CLOCK + clocks + "".join(lines)


def binding_breakdown(total, native, preparation, cleanup):
    """Return costs outside the kernel for one crossing, in nanoseconds."""
    residual = total - native - preparation - cleanup
    if native <= 0 or min(residual, preparation, cleanup) < 0:
        raise RuntimeError("inconsistent binding clocks")
    return preparation, cleanup, residual


def build(compiler, directory, source, module, entries, *, strict=False, profile_binding=False,
          preparation_markers=(), process_interval=False):
    """Use the shipping optimization level and load only this temporary build."""
    directory = Path(directory)
    obj, wrapper = directory / "kernel.o", directory / "binding.c"
    flags = ["-Wnever-leak=strict", "-O2"]
    if strict:
        flags.append("-fstrict-fp")
    for mode, output in (("obj", obj), ("pymodule-c", wrapper)):
        subprocess.run([compiler, *flags, "-emit", mode, "-o", output, source],
                       env=dict(os.environ, ELISA_STAGE1_PIC="1", PYTHON_BIN=sys.executable),
                       check=True, timeout=180)
    wrapper.write_text(instrument(wrapper.read_text(), module, entries, profile_binding=profile_binding,
                                  preparation_markers=preparation_markers, process_interval=process_interval))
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


def outside_percent(total, native, calls, *, expected=1):
    if expected < 1 or calls != expected or not 0 < native <= total:
        raise RuntimeError(f"invalid CPU sample ({calls} calls, {native} native ns, {total} process ns)")
    return 100 * (total - native) / total


class Budget:
    def __init__(self, clock, limit, *, process_interval=False):
        self.elapsed = clock.learn_elapsed
        self.calls = clock.learn_calls
        self.elapsed.restype = self.calls.restype = ctypes.c_uint64
        self.entry = clock.learn_entry
        self.entry.restype = ctypes.c_char_p
        self.process_elapsed = clock.learn_process_elapsed if process_interval else None
        if self.process_elapsed is not None:
            self.process_elapsed.restype = ctypes.c_uint64
        self.limit = limit
        self.passed = True

    def check(self, name, entry, run, repeats):
        samples = []
        raw, intervals = [], []
        for _ in range(repeats):
            previous, count = self.elapsed(), self.calls()
            if self.process_elapsed is not None:
                before = self.process_elapsed()
            start = process_time_ns()
            run()
            total = process_time_ns() - start
            native = self.elapsed() - previous
            crossings = self.calls() - count
            samples.append(outside_percent(total, native, crossings))
            if self.entry() != entry.encode("ascii"):
                raise RuntimeError(f"{name} expected {entry}")
            raw.append((total, native))
            if self.process_elapsed is not None:
                interval = self.process_elapsed() - before
                intervals.append((interval, outside_percent(total, interval, crossings)))
        if intervals:
            durations, outside = zip(*intervals)
            print(f"  {name} all-thread CPU during call ns {durations}, "
                  f"outside interval {min(outside):.3f}–{max(outside):.3f}% (diagnostic)")
        print(f"  {name} {entry} (process ns, native ns) {raw}")
        peak = max(samples)
        self.passed &= peak <= self.limit
        print(f"  {name} outside Elisa {min(samples):.3f}–{peak:.3f}%, {repeats} samples, one crossing each, "
              f"5% {peak <= 5}, 1% {peak <= 1}, selected {self.limit}% {peak <= self.limit}")
