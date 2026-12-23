"""The hold-cue example: learned time constants hold the cue where kept ones forget it, and the devices agree."""

from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples import hold_cue  # noqa: E402  (needs the repository root on the path)

if TYPE_CHECKING:
    from elisa_learn._types import Device

DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")


class HoldCueExampleTests(unittest.TestCase):
    def accuracies(self, device: Device) -> dict[bool, float]:
        with contextlib.redirect_stdout(io.StringIO()):
            return hold_cue.main(device, delay=30, trials=150, seeds=(0,))

    def test_learned_time_constants_hold_the_cue_and_the_devices_agree(self) -> None:
        on_cpu = self.accuracies("cpu")
        self.assertLess(on_cpu[False], .5)
        self.assertGreater(on_cpu[True], .9)
        if DEVICE != "cpu":
            self.assertAlmostEqual(self.accuracies(DEVICE)[True], on_cpu[True], delta=.05)


if __name__ == "__main__":
    unittest.main()
