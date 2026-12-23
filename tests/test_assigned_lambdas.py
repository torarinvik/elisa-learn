"""A function that gets a name is written with `def`, which also gives it types.

ruff's E731 sees a lambda assigned to a plain name alone. This also sees one assigned to an attribute, to an item, by
`:=` or among several. A lambda that is passed on at once, or that is a parameter's default, is fine.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDERS = ("src", "tests", "examples", "benchmarks")


def assigned(source: str) -> list[int]:
    """The lines on which `source` assigns a lambda."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            several = isinstance(node, ast.Assign) and any(isinstance(target, (ast.Tuple, ast.List)) for target in node.targets)
            values = node.value.elts if several and isinstance(node.value, (ast.Tuple, ast.List)) else [node.value]
            found += [value.lineno for value in values if isinstance(value, ast.Lambda)]
    return sorted(found)


class AssignedLambdasTest(unittest.TestCase):
    def test_no_lambda_is_assigned(self) -> None:
        self.assertEqual([f"{path.relative_to(ROOT)}:{line}" for folder in FOLDERS
                          for path in sorted((ROOT / folder).rglob("*.py"))
                          for line in assigned(path.read_text(encoding="utf-8"))], [])

    def test_every_form_of_assignment_is_seen(self) -> None:
        for source in ("f = lambda: 1", "a.f = lambda: 1", "a['f'] = lambda: 1", "f: object = lambda: 1",
                       "print(f := lambda: 1)", "f, g = lambda: 1, 2"):
            with self.subTest(source=source):
                self.assertEqual(assigned(source), [1])
        for source in ("sorted(xs, key=lambda x: -x)", "def f(g=lambda: 1): pass", "best = max(xs, key=lambda x: -x)",
                       "makers = [lambda: 1, lambda: 2]"):
            with self.subTest(source=source):
                self.assertEqual(assigned(source), [])


if __name__ == "__main__":
    unittest.main()
