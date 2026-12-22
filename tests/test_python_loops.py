"""Python may only bind the native code, so what loops remain in it may shrink but not grow.

`python_loops.txt` lists every file under `src` with a function that loops, and how much of it does: the loops
(`for`, `while` and each `for` of a comprehension) and the statements of the functions that hold them. The test
fails when a listed file exceeds either number, or when a file that is not listed has such a function. A file may be
below its numbers, so removing Python needs no edit here. To make the gain permanent, run

    python tests/test_python_loops.py --update

which lowers numbers and drops files, and never raises or adds any. That takes an edit by hand, which a reviewer sees.

The check reads the source and runs nothing. It cannot tell an algorithm from a loop that packs arguments, nor how
often a loop runs, and it does not see recursion, `map`, or arithmetic done by calling NumPy or PyTorch. Loops outside
functions run once, on import, and are not counted. Elisa Agent, Elisa Learn and Elisa Distributed keep the same copy
of this file, each with its own list, so that the check needs no other checkout.
"""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
LIST = Path(__file__).with_name("python_loops.txt")
HEADER = "# loops, statements of the functions that hold them, file: see test_python_loops.py\n"
LOOPS = (ast.For, ast.AsyncFor, ast.While, ast.comprehension)

Size = Tuple[int, int]


def outer_functions(node: ast.AST) -> Iterator[ast.AST]:
    """The functions and methods below `node` that are not inside another function."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield child
        else:
            yield from outer_functions(child)


def size(source: str) -> Size:
    """The loops in a file's functions, and the statements of the functions that loop, without docstrings."""
    loops = statements = 0
    for function in outer_functions(ast.parse(source)):
        nodes = list(ast.walk(function))
        found = sum(isinstance(node, LOOPS) for node in nodes)
        if found:
            loops += found
            statements += sum(isinstance(node, ast.stmt) and not (
                isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)) for node in nodes)
    return loops, statements


def measured() -> Dict[str, Size]:
    sizes = {path.relative_to(ROOT).as_posix(): size(path.read_text(encoding="utf-8"))
             for path in (ROOT / "src").rglob("*.py")}
    return {name: found for name, found in sizes.items() if found[0]}


def listed() -> Dict[str, Size]:
    rows = [line.split(maxsplit=2) for line in LIST.read_text(encoding="utf-8").splitlines()
            if line and not line.startswith("#")]
    return {name: (int(loops), int(statements)) for loops, statements, name in rows}


def excesses(found: Dict[str, Size], allowed: Dict[str, Size]) -> List[str]:
    """A line for each file that loops more than its entry allows, written as the entry that would allow it."""
    return [f"{loops} {statements} {name}  (listed: {' '.join(map(str, allowed[name])) if name in allowed else 'no'})"
            for name, (loops, statements) in sorted(found.items())
            if loops > allowed.get(name, (0, 0))[0] or statements > allowed.get(name, (0, 0))[1]]


def lowered(found: Dict[str, Size], allowed: Dict[str, Size]) -> Dict[str, Size]:
    """The entries still needed, each at the lower of its own numbers and the file's."""
    return {name: (min(limit[0], found[name][0]), min(limit[1], found[name][1]))
            for name, limit in allowed.items() if name in found}


class PythonLoopsTest(unittest.TestCase):
    def test_python_loops_do_not_grow(self) -> None:
        over = excesses(measured(), listed())
        self.assertFalse(over, "\nThese files loop more than python_loops.txt allows. Move the work into Elisa, or, "
                         "if the loop only packs arguments, edit the list by hand:\n" + "\n".join(over))

    def test_loops_in_functions_are_measured(self) -> None:
        self.assertEqual(size("for name in 'ab':\n    print(name)\n"), (0, 0))
        self.assertEqual(size("def thin(x):\n    'Docs.'\n    y = x\n    return y\n"), (0, 0))
        looping = "class A:\n    def f(self, xs):\n        'Docs.'\n        while xs:\n            xs.pop()\n"
        self.assertEqual(size(looping), (1, 3))
        self.assertEqual(size("def f(xs):\n    return sum(x * y for x in xs for y in xs)\n"), (2, 2))
        self.assertEqual(size("def f():\n    def g(xs):\n        for x in xs:\n            pass\n    return g\n"), (1, 5))

    def test_growth_and_new_loops_are_refused_and_shrinking_is_not(self) -> None:
        allowed = {"a.py": (2, 9), "b.py": (1, 4)}
        self.assertEqual(excesses({"a.py": (1, 9)}, allowed), [])
        self.assertEqual(excesses({"a.py": (3, 9), "b.py": (1, 5), "c.py": (1, 2)}, allowed),
                         ["3 9 a.py  (listed: 2 9)", "1 5 b.py  (listed: 1 4)", "1 2 c.py  (listed: no)"])
        self.assertEqual(lowered({"a.py": (1, 12), "c.py": (1, 2)}, allowed), {"a.py": (1, 9)})


if __name__ == "__main__":
    if sys.argv[1:] == ["--update"]:
        entries = sorted(lowered(measured(), listed()).items())
        LIST.write_text(HEADER + "".join(f"{loops} {statements} {name}\n" for name, (loops, statements) in entries),
                        encoding="utf-8")
    else:
        unittest.main()
