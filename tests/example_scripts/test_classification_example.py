"""The classification example learns its clusters, and the devices agree on the result."""

from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples import classification  # noqa: E402  (needs the repository root on the path)

if TYPE_CHECKING:
    from elisa_learn._types import Device

DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")


class ClassificationExampleTests(unittest.TestCase):
    def accuracy(self, device: Device) -> float:
        with contextlib.redirect_stdout(io.StringIO()):
            return classification.main(device)

    def test_the_example_learns_and_the_devices_agree(self) -> None:
        on_cpu = self.accuracy("cpu")
        self.assertGreater(on_cpu, .7)
        if DEVICE != "cpu":
            self.assertAlmostEqual(self.accuracy(DEVICE), on_cpu, delta=.02)


if __name__ == "__main__":
    unittest.main()
