"""Learn must build and run independently of the agent runtime."""

import ast
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src"


def import_roots(source: str, filename: str = "<sample>") -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(source, filename)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module)
        elif isinstance(node, ast.Call) and node.args:
            function = node.func
            if ((isinstance(function, ast.Attribute) and function.attr == "import_module")
                    or (isinstance(function, ast.Name) and function.id in {"import_module", "__import__"})):
                module = node.args[0]
                if isinstance(module, ast.Constant) and isinstance(module.value, str):
                    names.add(module.value)
    return {name.split(".")[0] for name in names}


class Dependencies(unittest.TestCase):
    def test_native_includes_are_local_or_standard(self) -> None:
        for path in SOURCE.rglob("*.elisa*"):
            if not path.name.endswith((".elisa", ".elisa.inc")):
                continue
            for name in re.findall(r'^\s*include\s+"([^"]+)"', path.read_text(), re.MULTILINE):
                if name.startswith("std:"):
                    continue
                target = (path.parent / name).resolve()
                self.assertTrue(target.is_relative_to(SOURCE) and target.is_file(), (path, name))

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
        for path in [ROOT / "setup.py", *SOURCE.rglob("*.py"), *(ROOT / "tests").rglob("*.py")]:
            self.assertNotIn("nca", import_roots(path.read_text(), str(path)), path)

    def test_literal_imports_inside_functions(self) -> None:
        source = """
def example():
    import first.submodule as item
    from second import member
    importlib.import_module("third.submodule")
    import_module("fourth")
    __import__("fifth")
    from .local import value
"""
        self.assertEqual(import_roots(source), {"first", "second", "third", "fourth", "fifth"})
