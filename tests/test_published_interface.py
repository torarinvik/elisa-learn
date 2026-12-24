"""A program built against a published header must keep working with every later library of the same version.

`published_interface.txt` lists the C functions and structs that were published, with the types of their parameters
and fields. The test fails when one of them is gone or has other types. New functions and structs are free. After
publishing them, run

    python tests/test_published_interface.py --publish

which adds them to the list, and never changes or drops a line. A change that callers cannot survive raises the
number that the library's `abi_version` function answers, and only then may lines be edited by hand.

The check reads the Elisa sources and builds nothing. It does not see what a function does or means, nor the names of
parameters and fields, which only matter when a caller is compiled anew. Effects are left out of the types, since C
does not know them. Functions without the prefix `elisa_`, and
those with `elisa_gpu_`, pass between a library and its own device files, and are not for callers. Elisa Agent, Elisa
Learn and Elisa Distributed keep the same copy of this file, each with its own list.
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path
from typing import Dict, Iterable, List

ROOT = Path(__file__).resolve().parent.parent
LIST = Path(__file__).with_name("published_interface.txt")
HEADER = "# the published C interface: see test_published_interface.py\n"
FUNCTION = re.compile(r"^export fn (elisa_(?!gpu_)\w+)\((.*)\)(?: -> (.+?))? = ", re.MULTILINE)
STRUCT = re.compile(r"^struct (Elisa\w+)[^\n]*:\n((?:    [^\n]*\n|\n)+)", re.MULTILINE)
FIELD = re.compile(r"^    \w+: ([^#\n]+)", re.MULTILINE)
EFFECTS = re.compile(r" can(?:\[[^\]]*\]| [\w.]+(?:\{[^}]*\})?)")


def types(parameters: str) -> str:
    """The types of a parameter list, whose commas may also stand inside brackets."""
    parts = re.split(r",\s*(?![^\[(]*[\])])", parameters)
    return ", ".join(part.split(":", 1)[1].strip() for part in parts if part.strip())


def interface(sources: Iterable[str]) -> Dict[str, str]:
    """What each exported function and struct looks like to a caller."""
    found: Dict[str, str] = {}
    for source in (EFFECTS.sub("", source) for source in sources):
        for name, parameters, answer in FUNCTION.findall(source):
            found[name] = f"({types(parameters)}) -> {answer or 'void'}"
        for name, body in STRUCT.findall(source):
            found[name] = "{" + ", ".join(kind.strip() for kind in FIELD.findall(body)) + "}"
    return found


def offered() -> Dict[str, str]:
    paths = sorted(path for path in (ROOT / "src").rglob("*.elisa*") if path.is_file())
    return interface(path.read_text(encoding="utf-8") for path in paths)


def published() -> Dict[str, str]:
    lines = [line for line in LIST.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]
    return {name: shape for name, _, shape in (line.partition(" ") for line in lines)}


def broken(now: Dict[str, str], before: Dict[str, str]) -> List[str]:
    """A line for each published name that a caller would no longer find as it was."""
    return [f"{name}: published {shape}, now {now.get(name, 'gone')}"
            for name, shape in sorted(before.items()) if now.get(name) != shape]


class PublishedInterfaceTest(unittest.TestCase):
    def test_what_was_published_is_still_there(self) -> None:
        self.assertTrue(published())
        self.assertFalse(broken(offered(), published()), "\nPrograms built against the published header would break. "
                         "Keep the old function beside the new one, and put new settings in a struct of their own.")

    def test_types_are_read_from_the_sources(self) -> None:
        source = ("export fn elisa_sum(values: mutable view[f64], pair: (u64, u64), stop: u32&?) -> i32 = Sums::sum\n"
                  "export fn elisa_end() = Sums::end\nexport fn elisa_gpu_end() = Sums::end\n\n"
                  "struct ElisaPlan layout(c):\n    # How often.\n    passes: u64  # at least one\n\n    rate: f64\n\n"
                  "other = 1\n")
        self.assertEqual(interface([source]), {"elisa_sum": "(mutable view[f64], (u64, u64), u32&?) -> i32",
                                               "elisa_end": "() -> void", "ElisaPlan": "{u64, f64}"})

    def test_effects_are_no_part_of_a_type(self) -> None:
        source = ("export fn elisa_run(step: fn(u64) -> i32 can[Global{Read,Write}, Abort.Panic]) -> i32 = Steps::run\n\n"
                  "struct ElisaStep layout(c):\n    call: fn(u64) -> i32 can Abort.Panic\n    rate: f64\n\nother = 1\n")
        self.assertEqual(interface([source]), {"elisa_run": "(fn(u64) -> i32) -> i32", "ElisaStep": "{fn(u64) -> i32, f64}"})

    def test_lost_and_changed_names_are_told(self) -> None:
        before = {"kept": "() -> i32", "lost": "() -> i32", "Plan": "{u64}"}
        self.assertEqual(broken({"kept": "() -> i32", "Plan": "{u64, u64}", "new": "() -> void"}, before),
                         ["Plan: published {u64}, now {u64, u64}", "lost: published () -> i32, now gone"])


if __name__ == "__main__":
    if sys.argv[1:] == ["--publish"]:
        entries = sorted({**offered(), **published()}.items())
        LIST.write_text(HEADER + "".join(f"{name} {shape}\n" for name, shape in entries), encoding="utf-8")
    else:
        unittest.main()
