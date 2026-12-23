"""Learn must build and run independently of the agent runtime."""

from __future__ import annotations

import ast
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src"
TREES = (SOURCE, ROOT / "tests", ROOT / "benchmarks", ROOT / "examples")


def import_roots(source: str, filename: str = "<sample>") -> set[str]:
    names = set()
    loaders = {"import_module", "__import__"}
    calls: list[ast.Call] = []
    for node in ast.walk(ast.parse(source, filename)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module)
            if node.module in {"importlib", "builtins"}:
                loaders.update(alias.asname for alias in node.names
                               if alias.asname and alias.name in {"import_module", "__import__"})
        elif isinstance(node, ast.Call):
            calls.append(node)
    for call in calls:
        function = call.func
        if not ((isinstance(function, ast.Name) and function.id in loaders)
                or (isinstance(function, ast.Attribute) and function.attr in {"import_module", "__import__"})):
            continue
        module = call.args[0] if call.args else next((kw.value for kw in call.keywords if kw.arg == "name"), None)
        if isinstance(module, ast.Constant) and isinstance(module.value, str):
            names.add(module.value)
    return {name.split(".")[0] for name in names}


def native_includes(source: str) -> set[str]:
    """Recognize Elisa's ordinary, hash-prefixed and Pascal include directives."""
    names = set(re.findall(r'^\s*#?\s*include\s*"([^"\n]+)"', source, re.MULTILINE))
    for argument in re.findall(r"^\s*\{\$\s*(?:include|i)\s+([^}\n]+)\}", source, re.IGNORECASE | re.MULTILINE):
        name = argument.strip()
        if len(name) >= 2 and name[0] in ("'", '"') and name[-1] == name[0]:
            name = name[1:-1]
        names.add(name)
    return names


class Dependencies(unittest.TestCase):
    def test_native_include_spellings(self) -> None:
        source = """
    include "plain.elisa"
        #include "hash.elisa"
    # include "spaced.elisa"
    {$I bare.elisa}
    {$ include 'with spaces.elisa'}
    {$INCLUDE "quoted.elisa"}
    """
        expected = {"plain.elisa", "hash.elisa", "spaced.elisa", "bare.elisa", "with spaces.elisa", "quoted.elisa"}
        self.assertEqual(native_includes(source), expected)

    def test_native_includes_are_local_or_standard(self) -> None:
        pending = {p for tree in TREES for p in tree.rglob("*.elisa*") if p.name.endswith((".elisa", ".elisa.inc"))}
        seen = set()
        while pending:
            path = pending.pop()
            if path in seen:
                continue
            seen.add(path)
            tree = next(folder for folder in TREES if path.is_relative_to(folder))
            for name in native_includes(path.read_text()):
                if name.startswith(("std:", "@std/")):
                    relative = Path(name[4:] if name.startswith("std:") else name[5:])
                    self.assertTrue(relative.parts and not relative.is_absolute() and ".." not in relative.parts,
                                    (path, name))
                    continue
                self.assertFalse(Path(name).is_absolute(), (path, name))
                target = (path.parent / name).resolve()
                self.assertTrue(target.is_file() and (target.is_relative_to(SOURCE) or target.is_relative_to(tree)),
                                (path, name))
                pending.add(target)

    @unittest.skipUnless(sys.version_info >= (3, 11), "reading project metadata requires tomllib")
    def test_package_does_not_require_agent(self) -> None:
        import tomllib

        config = tomllib.loads((ROOT / "pyproject.toml").read_text())
        project = config["project"]
        requirements = [
            *config["build-system"]["requires"],
            *project.get("dependencies", []),
            *(item for group in project.get("optional-dependencies", {}).values() for item in group),
            *(item for group in config.get("dependency-groups", {}).values() for item in group),
        ]
        for requirement in requirements:
            if isinstance(requirement, str):
                name = re.split(r"[<>=!~\[;@\s]", requirement.strip(), maxsplit=1)[0]
                self.assertNotIn(re.sub(r"[-_.]+", "-", name.lower()), {"nca", "elisa-agent"}, requirement)

    def test_python_does_not_depend_on_agent(self) -> None:
        for path in [ROOT / "setup.py", *(p for tree in TREES for p in tree.rglob("*.py"))]:
            self.assertNotIn("nca", import_roots(path.read_text(), str(path)), path)

    def test_literal_imports_inside_functions(self) -> None:
        source = """
def example():
    import first.submodule as item
    from second import member
    importlib.import_module("third.submodule")
    import_module("fourth")
    __import__("fifth")
    from importlib import import_module as load
    load(name="sixth.submodule")
    builtins.__import__("seventh")
    from .local import value
"""
        self.assertEqual(import_roots(source), {"first", "second", "third", "fourth", "fifth",
                                                "importlib", "sixth", "seventh"})
