"""Learn must build and run independently of the agent runtime."""

import ast
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src"


class Dependencies(unittest.TestCase):
    def test_native_includes_are_local_or_standard(self):
        for path in SOURCE.rglob("*.elisa*"):
            if not path.name.endswith((".elisa", ".elisa.inc")):
                continue
            for name in re.findall(r'^\s*include\s+"([^"]+)"', path.read_text(), re.MULTILINE):
                if name.startswith("std:"):
                    continue
                target = (path.parent / name).resolve()
                self.assertTrue(target.is_relative_to(SOURCE) and target.is_file(), (path, name))

    def test_python_does_not_depend_on_agent(self):
        for path in [ROOT / "setup.py", *SOURCE.rglob("*.py"), *(ROOT / "tests").rglob("*.py")]:
            for node in ast.walk(ast.parse(path.read_text(), str(path))):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotEqual(alias.name.split(".")[0], "nca", path)
                elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                    self.assertNotEqual(node.module.split(".")[0], "nca", path)
