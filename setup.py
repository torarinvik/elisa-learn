"""Build the native CPU extension with the selected Elisa compiler."""

import os
from pathlib import Path
import subprocess
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class BuildElisaExtension(build_ext):
    def build_extension(self, extension):
        output = Path(self.get_ext_fullpath(extension.name)).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        compiler = os.environ.get("ELISAC", "elisac-stage1")
        # A Mac's own library takes the large matrix products.
        libraries = ["-link", "-framework Accelerate"] if sys.platform == "darwin" else []
        try:
            subprocess.run([compiler, "-Wnever-leak=strict", "-O2", "-emit", "pymodule-so", *libraries,
                            "-o", str(output), *extension.sources],
                           env={**os.environ, "PYTHON_BIN": sys.executable}, check=True, timeout=180)
        except FileNotFoundError as error:
            raise RuntimeError("Building from source needs elisac-stage1 on PATH or ELISAC=/path/to/elisac-stage1. "
                               "Use a matching prebuilt wheel to install without a compiler.") from error


setup(ext_modules=[Extension("elisa_latent_equilibrium._cpu", sources=["src/cpu.elisa"])],
      cmdclass={"build_ext": BuildElisaExtension})
