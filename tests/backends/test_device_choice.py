"""A GPU backend's devices are chosen by number, such as "cuda:1", and a number the machine lacks is refused."""

from __future__ import annotations

import unittest
from typing import Any

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT
from elisa_learn import MultilayerGLE, device_count

SETTINGS: dict[str, Any] = dict(dt=.1, tau_m=.4, tau_r=.3, eta=.05)
INPUTS = [[[.5, -.25, 1.]] * 2] * 3
TARGETS = [[[.25, -.5]] * 2] * 3


class DeviceNames(unittest.TestCase):
    def test_a_name_is_a_backend_or_a_gpu_backend_and_a_number(self) -> None:
        for name in ("gpu", "metal:", "metal:x", "cuda:-1", "cpu:0", "rocm:1.5", "cuda:١", 7):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "unknown device"):
                MultilayerGLE.from_widths(2, (3, 2), device=name)

    def test_the_cpu_is_one_device_and_a_missing_backend_none(self) -> None:
        self.assertEqual(device_count("cpu"), 1)
        with self.assertRaises(ValueError):
            device_count("gpu")


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class NumberedDevices(unittest.TestCase):
    def test_the_backend_counts_its_devices(self) -> None:
        self.assertGreaterEqual(device_count(BLOCK_DEVICE), 1)

    def test_a_numbered_device_trains(self) -> None:
        model = MultilayerGLE.from_widths(2, (3, 4, 2), seed=1, device=f"{BLOCK_DEVICE}:0")
        self.assertEqual(model.device, f"{BLOCK_DEVICE}:0")
        loss = model.train(INPUTS, TARGETS, **SETTINGS)
        if device_count(BLOCK_DEVICE) == 1:
            # The machine's only device is its default, so naming it changes nothing.
            alone = MultilayerGLE.from_widths(2, (3, 4, 2), seed=1, device=BLOCK_DEVICE)
            self.assertEqual(loss, alone.train(INPUTS, TARGETS, **SETTINGS))
            self.assertEqual(model.state_dict(), alone.state_dict())
        self.assertEqual(model.copy().device, f"{BLOCK_DEVICE}:0")

    def test_a_number_the_machine_lacks_is_refused(self) -> None:
        count = device_count(BLOCK_DEVICE)
        with self.assertRaisesRegex(RuntimeError, rf"{BLOCK_DEVICE}:{count}: this machine has no device of that number"):
            MultilayerGLE.from_widths(2, (3, 2), device=f"{BLOCK_DEVICE}:{count}")


if __name__ == "__main__":
    unittest.main()
