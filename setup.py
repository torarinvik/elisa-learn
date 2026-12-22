"""Build the native CPU extension and the C library with the selected Elisa compiler."""

import os
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

LIBRARY = "elisa_learn._library"
LIBRARY_SUFFIXES = {"darwin": ".dylib", "win32": ".dll"}


class BuildElisaExtension(build_ext):
    def get_ext_filename(self, name: str) -> str:
        # The library is no Python module, so its name does not depend on the interpreter.
        if name.endswith(LIBRARY.rpartition(".")[2]):
            return os.path.join(*name.split(".")) + LIBRARY_SUFFIXES.get(sys.platform, ".so")
        return super().get_ext_filename(name)

    def build_extension(self, extension: Extension) -> None:
        output = Path(self.get_ext_fullpath(extension.name)).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        compiler = os.environ.get("ELISAC", "elisac-stage1")
        if extension.name == LIBRARY:
            built = Path("src/elisa_learn") / output.name
            command = ["make", f"ELISAC={compiler}", str(built)]
        else:
            # A Mac's own library takes the large matrix products.
            libraries = ["-link", "-framework Accelerate"] if sys.platform == "darwin" else []
            command = [compiler, "-Wnever-leak=strict", "-O2", "-emit", "pymodule-so", *libraries,
                       "-o", str(output), *extension.sources]
        try:
            subprocess.run(command, env={**os.environ, "PYTHON_BIN": sys.executable}, check=True, timeout=180)
        except FileNotFoundError as error:
            raise RuntimeError("Building from source needs make, a C compiler and elisac-stage1 on PATH or "
                               "ELISAC=/path/to/elisac-stage1. "
                               "Use a matching prebuilt wheel to install without a compiler.") from error
        if extension.name == LIBRARY and built.resolve() != output:
            self.copy_file(str(built), str(output))


setup(ext_modules=[Extension("elisa_learn._cpu", sources=["src/cpu.elisa"]), Extension(LIBRARY, sources=[])],
      cmdclass={"build_ext": BuildElisaExtension})
