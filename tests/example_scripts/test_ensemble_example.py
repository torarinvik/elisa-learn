"""The ensemble example learns the moons, and the devices agree on the result."""

from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples import ensemble  # noqa: E402  (needs the repository root on the path)

if TYPE_CHECKING:
    from elisa_learn._types import Device

DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")


class EnsembleExampleTests(unittest.TestCase):
    def accuracy(self, device: Device) -> float:
        with contextlib.redirect_stdout(io.StringIO()):
            return ensemble.main(device)

    def test_the_ensemble_learns_and_the_devices_agree(self) -> None:
        on_cpu = self.accuracy("cpu")
        self.assertGreater(on_cpu, .8)
        if DEVICE != "cpu":
            self.assertAlmostEqual(self.accuracy(DEVICE), on_cpu, delta=.02)


if __name__ == "__main__":
    unittest.main()
