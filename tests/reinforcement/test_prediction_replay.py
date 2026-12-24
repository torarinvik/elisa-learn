"""GPU replay keeps compact targets while preserving masked predictive updates."""

from __future__ import annotations

import unittest
from array import array
from math import sin
from typing import TYPE_CHECKING, Any

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT

from elisa_learn import SuccessorPredictor

if TYPE_CHECKING:
    from collections.abc import Iterator

    from elisa_learn import SuccessorReplay
    from elisa_learn._types import Dynamics

TIMING: Dynamics = {"dt": 0.125, "tau_m": 0.625, "tau_r": 0.375}
BATCH, EXAMPLES, WIDTH, ACTIONS, FEATURES = 3, 7, 4, 5, 3
BATCHES = ((0, 1, 1), (3, 2, 5), (6, 4, 2), (0, 4, 2), (3, 3, 5))


def data(steps: int) -> tuple[list[list[list[float]]], list[list[int | None]], list[list[list[float]]]]:
    frames = [[[sin(example + time / 4 + feature) for feature in range(WIDTH)] for time in range(steps)]
              for example in range(EXAMPLES)]
    actions = [[(example + time) % ACTIONS if time == steps - 1 or (time + example) % 7 == 0 else None
                for time in range(steps)] for example in range(EXAMPLES)]
    outcomes = [[[sin(time + feature + example / 2) if actions[example][time] is not None else float("nan")
                  for feature in range(FEATURES)] for time in range(steps)] for example in range(EXAMPLES)]
    return frames, actions, outcomes


def sampled(values: list[list[Any]], numbers: tuple[int, ...], steps: int) -> list[list[Any]]:
    return [[values[example][time] for example in numbers] for time in range(steps)]


def predictor(batch: int = BATCH) -> SuccessorPredictor:
    return SuccessorPredictor(batch, WIDTH, (8, 5), ACTIONS, FEATURES, seed=29, device=BLOCK_DEVICE, **TIMING)
OBSERVED = array("I", [2, 1, 0, 4, 0, 5, 3])


def learned(replay: SuccessorReplay, batches: Any, **options: Any) -> tuple[tuple[float, ...], dict[str, Any]]:  # noqa: ANN401
    """What a new predictor loses on these batches, and what it is afterwards."""
    model = predictor()
    losses = model.train_replay(replay, batches, eta=0.02, **options)
    return losses, model.network.state_dict()


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class ReplaySchedules(unittest.TestCase):
    def setUp(self) -> None:
        self.model = predictor()
        self.replay = self.model.keep_replay(*data(5))
        self.expected = learned(self.replay, BATCHES)

    def test_every_way_to_name_the_examples_teaches_the_same(self) -> None:
        def rows() -> Iterator[list[int]]:
            scratch: list[int] = []
            for row in BATCHES:
                scratch[:] = row
                yield scratch

        numbers = [n for row in BATCHES for n in row]
        ways: list[Any] = [rows(), (array(code, row) for code, row in zip("IhQiB", BATCHES))]
        for code in "IihqQ":
            packed = memoryview(array(code, numbers)).cast("B").cast(code, (len(BATCHES), BATCH))
            ways += [packed, memoryview(packed.tobytes()).cast(code, (len(BATCHES), BATCH))]
        for way in ways:
            checked = self.model.replay_batches(self.replay, way)
            self.assertEqual(len(checked), len(BATCHES))
            self.assertEqual(learned(self.replay, checked), self.expected)

    def test_a_checked_schedule_keeps_the_numbers_that_it_was_made_of(self) -> None:
        packed = array("I", (n for row in BATCHES for n in row))
        rows = memoryview(packed).cast("B").cast("I", (len(BATCHES), BATCH))
        checked = self.model.replay_batches(self.replay, rows)
        packed[0] = 6
        self.assertEqual(learned(self.replay, checked), self.expected)
        self.assertNotEqual(learned(self.replay, rows), self.expected)

    def test_how_many_batches_a_submission_takes_changes_nothing(self) -> None:
        for most in (1, 2, 100):
            losses, state = learned(self.replay, BATCHES, max_batches=most)
            for found, wanted in zip(losses, self.expected[0]):
                self.assertAlmostEqual(found, wanted, places=6)
            self.assertEqual(state["steps"], self.expected[1]["steps"])
        with self.assertRaisesRegex(ValueError, "positive"):
            learned(self.replay, BATCHES, max_batches=0)

    def test_batches_that_cannot_be_learned_are_refused_before_any_update(self) -> None:
        unseen = data(5)
        unseen[1][4] = [None] * 5
        replay, before = self.model.keep_replay(*unseen), self.model.network.state_dict()
        for wrong, reason in (([(4, 4, 4)], "observed successor"), ([(0, 1, EXAMPLES)], "name examples"), ([(0, 1, -1)], "name examples"),
                              ([(0, 1)], "expects shape"), ([], "at least one"), (memoryview(array("I", [0, 1, 2])), "expects shape"),
                              (memoryview(array("q", [0, 1, 2**32])).cast("B").cast("q", (1, 3)), "name examples")):
            for call in (self.model.replay_batches, lambda *given: self.model.train_replay(*given, eta=0.1)):
                with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, reason):
                    call(replay, wrong)  # type: ignore[operator]  # both take these two
        self.assertEqual(self.model.network.state_dict(), before)

    def test_a_schedule_belongs_to_its_history_and_batch(self) -> None:
        checked = self.model.replay_batches(self.replay, BATCHES)
        other = self.model.keep_replay(*data(5))
        for model, replay in ((self.model, other), (predictor(1), self.replay)):
            with self.assertRaisesRegex(ValueError, "checked against this replay"):
                model.train_replay(replay, checked, eta=0.02)
        with self.assertRaisesRegex(TypeError, "SuccessorReplay"):
            self.model.train_replay(BATCHES, BATCHES, eta=0.02)  # type: ignore[arg-type]  # on purpose


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class KeptHistories(unittest.TestCase):
    def setUp(self) -> None:
        frames, self.actions, _ = data(5)
        self.frames = array("f", (value for example in frames for step in example for value in step))
        self.features = array("f", (sin(place) for place in range(EXAMPLES * 5 * FEATURES)))

    def kept(self, frames: array[float], actions: Any, features: array[float], **options: Any) -> SuccessorReplay:  # noqa: ANN401
        return predictor().keep_replay(memoryview(frames).cast("B").cast("f", (EXAMPLES, 5, WIDTH)), actions,
                                       memoryview(features).cast("B").cast("f", (EXAMPLES, 5, FEATURES)), **options)

    def test_encoded_and_immutable_and_strided_histories_are_the_same(self) -> None:
        expected = learned(self.kept(self.frames, self.actions, self.features), BATCHES)
        codes = memoryview(array("I", (0 if a is None else a + 1 for row in self.actions for a in row))).cast("B").cast("I", (EXAMPLES, 5))
        self.assertEqual(learned(self.kept(self.frames, codes, self.features, encoded_actions=True), BATCHES), expected)
        shapes = ((self.frames, WIDTH), (self.features, FEATURES))
        frozen = [memoryview(values.tobytes()).cast("f", (EXAMPLES, 5, width)) for values, width in shapes]
        self.assertEqual(learned(predictor().keep_replay(frozen[0], self.actions, frozen[1]), BATCHES), expected)
        turned = [memoryview(b"".join(memoryview(values).cast("B")[place * 20 * width:(place + 1) * 20 * width]
                                      for place in reversed(range(EXAMPLES)))).cast("f", (EXAMPLES, 5, width))[::-1] for values, width in shapes]
        self.assertEqual(learned(predictor().keep_replay(turned[0], self.actions, turned[1]), BATCHES), expected)
        with self.assertRaises(TypeError):
            self.kept(self.frames, self.features, self.features, encoded_actions=True)
        with self.assertRaisesRegex(ValueError, "contiguous with shape"):
            self.kept(self.frames, codes[1:], self.features, encoded_actions=True)

    def test_histories_are_read_before_the_actions_can_change_them(self) -> None:
        frames, features, model = self.frames, self.features, predictor()
        expected = learned(self.kept(frames, self.actions, features), BATCHES)

        class Changing:
            def __index__(self) -> int:
                frames[0] = features[0] = -99.0
                model.keep_replay(*data(3))
                return 0

        actions: list[list[Any]] = [list(row) for row in self.actions]
        self.assertEqual(actions[0][0], 0)
        actions[0][0] = Changing()
        self.assertEqual(learned(self.kept(frames, actions, features), BATCHES), expected)
        self.assertEqual((frames[0], features[0]), (-99.0, -99.0))

    def test_what_is_no_history_is_refused(self) -> None:
        def cut(last: tuple[int | None, ...]) -> Iterator[Iterator[int | None]]:
            yield iter(self.actions[0])
            yield iter(last)
            self.fail("consumed another row after an invalid width")

        for last in ((), (0,), (1, None, None, None, None, None)):
            with self.assertRaisesRegex(ValueError, "one executed action"):
                self.kept(self.frames, cut(last), self.features)
        for change, reason in ((ACTIONS, "outside the predictor"), (-1, "outside the predictor")):
            actions = [list(row) for row in self.actions]
            actions[-1][0] = change
            with self.assertRaisesRegex(ValueError, reason):
                self.kept(self.frames, actions, self.features)
        with self.assertRaisesRegex(ValueError, "must contain an observed"):
            self.kept(self.frames, [[None] * 5] * EXAMPLES, self.features)
        self.features[0] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite"):
            self.kept(self.frames, self.actions, self.features)


class NativeReplay(unittest.TestCase):
    def test_native_target_validation_precedes_all_writes(self) -> None:
        from elisa_learn import _cpu

        for catalog in (array("f"), array("f", [1, 2, 3, 4])):
            size = 6 if catalog else 5
            for codes, values, reason in (([1, 3], [1, 2], "Action"), ([1, 2], [1, float("inf")], "Feature"),
                                          ([1, 2], [1, float("nan")], "Feature"), ([0, 0], [1, 2], "Empty"),
                                          ([1, 1], [1], "Shape")):
                output = array("f", [-1]) * size
                counts = array("I", [7])
                with self.assertRaises(_cpu.ReplayTargetError) as caught:
                    _cpu.replay_targets(array("I", codes), array("f", values), 2, catalog, output, counts)
                self.assertEqual(caught.exception.variant, reason)
                self.assertEqual(list(output), [-1] * size)
                self.assertEqual(list(counts), [7])
                published = []
                with self.assertRaises(_cpu.ReplayTargetError) as caught:
                    _cpu.fresh_replay_targets(array("I", codes), array("f", values), 2, catalog, counts, size, published)
                self.assertEqual(caught.exception.variant, reason)
                self.assertEqual(published, [])
                self.assertEqual(list(counts), [7])

    def test_fresh_replay_initializes_every_byte_before_publication(self) -> None:
        from elisa_learn import _cpu

        for catalog in (array("f"), array("f", [1, 2, 3, 4])):
            args = array("I", [1, 0, 2, 1]), array("f", [1, float("nan"), 3, 4]), 2, catalog
            size = 12 if catalog else 9
            expected = array("f", [-1]) * size
            counts = array("I", [0, 0])
            _cpu.replay_targets(*args, expected, counts)
            observed = array("I", [7, 7])
            published = []
            for length in (0, size - 1, size + 1):
                with self.assertRaises(_cpu.ReplayTargetError):
                    _cpu.fresh_replay_targets(*args, observed, length, published)
                self.assertEqual(published, [])
                self.assertEqual(list(observed), [7, 7])
            self.assertEqual(_cpu.fresh_replay_targets(*args, observed, size, published), 2)
            self.assertEqual(published, [expected.tobytes()])
            self.assertEqual(observed, counts)

    def test_replay_shape_guards_stop_before_zero_divisors(self) -> None:
        from elisa_learn import _cpu

        for actions, choices, counts in (([], 1, [7]), ([1], 0, [7]), ([1], 1, [])):
            observed = array("I", counts)
            packed = array("f", [-1]) * 3
            with self.assertRaises(_cpu.ReplayTargetError) as caught:
                _cpu.replay_targets(array("I", actions), array("f", [2]), choices, array("f"), packed, observed)
            self.assertEqual(caught.exception.variant, "Shape")
            self.assertEqual(list(observed), counts)
            self.assertEqual(list(packed), [-1] * 3)

    def test_native_replay_input_copy_rejects_aliasing_and_wrong_length(self) -> None:
        from elisa_learn import _cpu

        values = bytearray(range(8))
        view = memoryview(values)
        with self.assertRaisesRegex(ValueError, "shares memory"):
            _cpu.copy_replay_input(view[:-1], view[1:])
        target = bytearray(8)
        self.assertFalse(_cpu.copy_replay_input(view[:-1], target))
        self.assertEqual(target, bytearray(8))
        self.assertTrue(_cpu.copy_replay_input(view, target))
        self.assertEqual(target, values)

    def test_native_slab_snapshot_releases_the_buffer_and_rejects_other_shapes(self) -> None:
        from elisa_learn import _cpu

        values = array("f", range(48))
        frames = memoryview(values).cast("B").cast("f", (6, 2, 4))
        for view in (frames, frames[::2], frames[::-1], frames[4:1:-2]):
            published = []
            self.assertEqual(_cpu.snapshot_fp32_slabs(view, published), 1)
            self.assertEqual(published, [view.tobytes()])
        del view, frames
        published = []
        self.assertEqual(_cpu.snapshot_fp32_slabs(values, published), 0)
        self.assertEqual(published, [])
        values.append(48.)

    def test_replay_loss_normalization_widens_before_multiplication(self) -> None:
        from elisa_learn import _cpu

        raw = array("f", [0.125, 1.1, 3e38, 0.0])
        scales = array("d", [1 / 3, 17 / 5, 16.0, 1.0])
        output = array("d", [-1.0]) * len(raw)
        for values, factors in ((raw[:-1], scales), (raw, scales[:-1])):
            self.assertFalse(_cpu.replay_losses(values, factors, output))
            self.assertEqual(list(output), [-1.0] * len(raw))
        self.assertTrue(_cpu.replay_losses(raw, scales, output))
        self.assertEqual(list(output), [loss * scale for loss, scale in zip(raw, scales)])

    def test_native_snapshot_rejects_invalid_schedules_without_publishing_scales(self) -> None:
        from elisa_learn import _cpu

        scales = array("d", [-1, -1])
        output = array("I", [0]) * 6
        for invalid in (2**32 - 1, 2):
            numbers = array("I", [0, 1, 2, 2, 4, invalid])
            self.assertFalse(_cpu.snapshot_replay(OBSERVED, numbers, BATCH, 20, 2, output, scales))
            self.assertEqual(list(scales), [-1, -1])
        numbers = array("I", [0, 1, 2, 2, 4, 3])
        self.assertFalse(_cpu.snapshot_replay(OBSERVED, numbers, BATCH, 20, 2, output[:-1], scales))
        self.assertEqual(list(scales), [-1, -1])
        self.assertTrue(_cpu.snapshot_replay(OBSERVED, numbers, BATCH, 20, 2, output, scales))
        self.assertEqual(output, numbers)
        self.assertEqual(list(scales), [20 / 6, 20 / 8])

    def test_native_invalid_late_entries_do_not_write_a_prefix(self) -> None:
        from elisa_learn import _cpu

        scales = array("d", [-1, -1])
        for numbers in ([0, 1, 2, 3, 4, 2**32 - 1], [1, 2, 3, 4, 5], [0, 1, 2, 2, 4, 2]):
            self.assertFalse(_cpu.replay_scales(OBSERVED, array("I", numbers), BATCH, 20, 2, scales))
            self.assertEqual(list(scales), [-1, -1])
        numbers = array("I", [0]) * 6
        for args in ((0, 20, 2), (BATCH, 0, 2), (BATCH, 20, 0), (BATCH + 1, 20, 2)):
            self.assertFalse(_cpu.replay_scales(OBSERVED, numbers, *args, scales))
            self.assertEqual(list(scales), [-1, -1])
        self.assertTrue(_cpu.replay_scales(array("I", [2**32 - 1]), numbers, BATCH, 20, 2, scales))
        self.assertEqual(list(scales), [20 / (BATCH * (2**32 - 1) * 2)] * 2)


if __name__ == "__main__":
    unittest.main()
