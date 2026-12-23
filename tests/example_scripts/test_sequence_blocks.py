"""The sequence example learns its synthetic shapes from exact credit over blocks, on a GPU that trains in blocks."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples import sequence_classification  # noqa: E402  (needs the repository root on the path)
from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT  # noqa: E402

# Ten classes, so a network that has learned nothing is right one time in ten.
CHANCE = .1


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class SequenceBlocksTests(unittest.TestCase):
    def test_the_example_learns_in_blocks(self) -> None:
        """The bound was set for steps damped by 0.01: three short epochs at the default damping of 0.1 can end on
        the bound itself."""
        arguments = sequence_classification.parser().parse_args(
            ["--blocks", "30", "--device", BLOCK_DEVICE, "--epochs", "3", "--samples", "800", "--damping", ".01"])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertGreater(sequence_classification.main(arguments), CHANCE + .5)


if __name__ == "__main__":
    unittest.main()
