"""Update scheduling across dense and nested expert routes."""
from array import array
import unittest

from elisa_latent_equilibrium import _cpu


class ScheduleTests(unittest.TestCase):
    def test_prefix_and_mask_schedules_agree_across_routes_and_reset(self):
        depths = array("I", [1, 0, 2, 1, 0])
        mask, prefix = array("I", [0]) * 5, array("I", [0]) * 6
        active, nested = array("I", [0]) * 5, array("I", [0]) * 5
        for reset, rows, expected in (
            (True, [0, 0, 2, 2, 2, 3], [1, 4]),
            (False, [0, 1, 1, 1, 3, 3], [0, 1, 3, 4]),
            (False, [0, 1, 2, 2, 2, 2], [0, 1, 3, 4]),
            (True, [0, 0, 0, 3, 3, 3], [2]),
        ):
            for update, storage in ((_cpu.schedule_team, prefix), (_cpu.remember_team, mask)):
                counts = update(depths, array("I", rows), reset, storage, active, nested)
                self.assertEqual(list(active[:counts["active"]]), expected)
                self.assertEqual(list(nested[:counts["nested"]]), [i for i in expected if not depths[i]])
            self.assertEqual(list(mask), [b - a for a, b in zip(prefix, prefix[1:])])

    def test_reward_preserves_prior_gradients_and_only_adds_routers(self):
        depths = array("I", [1, 0, 2, 0])
        prefix = array("I", [0]) * 5
        active, nested = array("I", [0]) * 4, array("I", [0]) * 4
        for schedule, reset, rows, expected in (
            (_cpu.schedule_team, True, [0, 1, 1, 1, 1], [0]),
            (_cpu.schedule_routers, False, [0, 0, 2, 3, 3], [0, 1]),
            (_cpu.schedule_routers, False, [0, 0, 1, 2, 3], [0, 1, 3]),
            (_cpu.schedule_team, False, [0, 0, 1, 2, 2], [0, 1, 2, 3]),
            (_cpu.schedule_routers, True, [0, 2, 2, 3, 4], [3]),
            (_cpu.schedule_routers, True, [0, 2, 2, 3, 3], []),
        ):
            counts = schedule(depths, array("I", rows), reset, prefix, active, nested)
            self.assertEqual(list(active[:counts["active"]]), expected)
            self.assertEqual(list(nested[:counts["nested"]]), [i for i in expected if not depths[i]])
            self.assertEqual(list(prefix), [sum(i < end for i in expected) for end in range(5)])

    def test_short_buffers_leave_the_previous_schedule_intact(self):
        for index in (1, 3, 4, 5):
            args = [array("I", [0, 1]), array("I", [0, 2, 3]), True,
                    array("I", [0, 0, 1]), array("I", [1, 1]), array("I", [1, 1])]
            args[index] = args[index][:-1]
            before = [buffer[:] for buffer in args[3:]]
            self.assertEqual(_cpu.schedule_routers(*args), dict(active=0, nested=0))
            self.assertEqual(args[3:], before)
