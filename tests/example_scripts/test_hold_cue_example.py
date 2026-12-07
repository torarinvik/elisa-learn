"""The hold-cue example: learned time constants hold the cue where kept ones forget it, and the devices agree."""
import contextlib
import io
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples import hold_cue  # noqa: E402  (needs the repository root on the path)

DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")


class HoldCueExampleTests(unittest.TestCase):
    def accuracies(self, device):
        with contextlib.redirect_stdout(io.StringIO()):
            return hold_cue.main(device, delay=30, trials=150, seeds=(0,))

    def test_learned_time_constants_hold_the_cue_and_the_devices_agree(self):
        on_cpu = self.accuracies("cpu")
        self.assertLess(on_cpu[False], .5)
        self.assertGreater(on_cpu[True], .9)
        if DEVICE != "cpu":
            self.assertAlmostEqual(self.accuracies(DEVICE)[True], on_cpu[True], delta=.05)


if __name__ == "__main__":
    unittest.main()
