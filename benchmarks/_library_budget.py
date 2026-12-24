"""Clocks inside Elisa Learn's C library, for controls of how much of the CPU time Python takes.

`build` compiles a library that has every function of the headers under its own name, reads the calling thread's
clock around the real one, and answers what `_cpu_budget.Budget` asks for. `timed` lets the package call it.

What a function that Python handed over does inside such a call counts as Elisa's time, unless it calls the library again:
then only those calls count, and the outer one's own work with them counts as time outside.
"""

from __future__ import annotations

import ctypes
import re
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Final
from unittest.mock import patch

from benchmarks._cpu_budget import _CLOCK
from elisa_learn import _library_binding

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

HEADERS: Final = Path(__file__).resolve().parents[1] / "build"
# A fit runs on a thread of its own, so what one thread adds has to show on the others.
_SHARED_CLOCK: Final = _CLOCK.replace("static _Thread_local uint64_t", "static _Atomic uint64_t").replace(
    "static _Thread_local const char *last_entry", "static const char *_Atomic last_entry")
_FUNCTION: Final = re.compile(r"^(\w[\w ]*?[ *]+)elisa_learn_(\w+)\((.*)\);$", re.MULTILINE)


def wrapper(answer: str, name: str, parameters: str) -> str:
    """C code for one function that times the real one of its name."""
    given = ", ".join(re.findall(r"(\w+)(?:,|$)", "" if parameters == "void" else parameters))
    real, ends = f"real_{name}", f"if (elapsed == before) elapsed += thread_ns() - start; ++calls; ++calls_{name}; last_entry = \"{name}\";"
    call = f"real({given}); {ends}" if answer.strip() == "void" else f"{answer}found = real({given}); {ends} return found;"
    return (f"static _Atomic uint64_t calls_{name};\nuint64_t learn_calls_{name}(void) {{ return calls_{name}; }}\n"
            f"{answer}elisa_learn_{name}({parameters}) {{\n"
            f"    static __typeof__(elisa_learn_{name}) *{real};\n"
            f"    if (!{real}) {real} = (__typeof__({real}))found_in_library(\"elisa_learn_{name}\");\n"
            f"    uint64_t before = elapsed, start = thread_ns();\n    {call.replace('real(', real + '(', 1)}\n}}\n")


def source(headers: Sequence[Path], library: Path) -> str:
    text = {name: (answer, parameters) for header in headers
            for answer, name, parameters in _FUNCTION.findall(header.read_text())}
    if not text:
        raise RuntimeError("the headers declare no functions: run `make library` first")
    return "\n".join(('#include <dlfcn.h>', '#include <stdio.h>', '#include <stdlib.h>',
                      *(f'#include "{header}"' for header in headers), _SHARED_CLOCK, f"""
static void *found_in_library(const char *name) {{
    static void *library;
    if (!library) library = dlopen("{library}", RTLD_NOW | RTLD_LOCAL);
    void *found = library ? dlsym(library, name) : 0;
    if (!found) {{ fprintf(stderr, "%s\\n", dlerror()); abort(); }}
    return found;
}}
""", *(wrapper(answer, name, parameters) for name, (answer, parameters) in text.items())))


def build(directory: str | Path) -> ctypes.CDLL:
    """The library with clocks, over the one that the package has built."""
    kind = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    code, compiled = Path(directory) / "clocks.c", Path(directory) / "clocks.so"
    real = Path(_library_binding.library()._name)
    code.write_text(source(sorted(HEADERS.glob("elisa_learn*.h")), real))
    subprocess.run(["cc", "-O2", kind, "-fPIC", "-o", str(compiled), str(code)], check=True)
    return ctypes.CDLL(str(compiled))


def _forget() -> None:
    """Let every module look its functions up again."""
    for name, module in list(sys.modules.items()):
        if name.startswith("elisa_learn"):
            for looked_up in list(vars(module).values()):
                clear = getattr(looked_up, "cache_clear", None)
                if clear is not None:
                    clear()


@contextmanager
def timed(clocks: ctypes.CDLL) -> Iterator[None]:
    """Objects made in here call the functions with clocks for as long as they live."""
    _forget()
    try:
        with patch.object(_library_binding.ctypes, "CDLL", return_value=clocks):
            _library_binding.library()
        yield
    finally:
        _forget()
