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


def instrument(source, module, entries):
    """Require one complete generated call for every selected entry."""
    lines = source.splitlines(keepends=True)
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
        lines[i] = ("    uint64_t started = thread_ns();\n" + lines[i]
                    + f'    elapsed += thread_ns() - started; ++calls; last_entry = "{entry}";\n')
    return "#include <stdlib.h>\n" + _CLOCK + "".join(lines)


def build(compiler, directory, source, module, entries, *, strict=False):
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
    wrapper.write_text(instrument(wrapper.read_text(), module, entries))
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
    def __init__(self, clock, limit):
        self.elapsed = clock.learn_elapsed
        self.calls = clock.learn_calls
        self.elapsed.restype = self.calls.restype = ctypes.c_uint64
        self.entry = clock.learn_entry
        self.entry.restype = ctypes.c_char_p
        self.limit = limit
        self.passed = True

    def check(self, name, entry, run, repeats):
        samples = []
        raw = []
        for _ in range(repeats):
            previous, count = self.elapsed(), self.calls()
            start = process_time_ns()
            run()
            total = process_time_ns() - start
            native = self.elapsed() - previous
            samples.append(outside_percent(total, native, self.calls() - count))
            if self.entry() != entry.encode("ascii"):
                raise RuntimeError(f"{name} expected {entry}")
            raw.append((total, native))
        print(f"  {name} {entry} (process ns, native ns) {raw}")
        peak = max(samples)
        self.passed &= peak <= self.limit
        print(f"  {name} outside Elisa {min(samples):.3f}–{peak:.3f}%, {repeats} samples, one crossing each, "
              f"5% {peak <= 5}, 1% {peak <= 1}, selected {self.limit}% {peak <= self.limit}")
