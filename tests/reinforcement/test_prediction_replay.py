"""GPU replay keeps compact targets while preserving masked predictive updates."""

from __future__ import annotations

import unittest
from array import array
from copy import copy
from gc import collect
from math import sin
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import patch
from weakref import ref

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT

from elisa_learn import SuccessorPredictor, SuccessorReplay
from elisa_learn._gpu_training import _prediction_replay

if TYPE_CHECKING:
    from collections.abc import Iterator

    from elisa_learn import ReplayBatches
    from elisa_learn._types import Dynamics, Floats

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


class ReplaySchedule(unittest.TestCase):
    def setUp(self) -> None:
        self.model = SuccessorPredictor(BATCH, WIDTH, (8, 5), ACTIONS, FEATURES, seed=29, device="cpu", **TIMING)
        self.observed = array("I", [2, 1, 0, 4, 0, 5, 3])
        self.replay = SuccessorReplay("cpu", (EXAMPLES, 5, WIDTH, FEATURES), ACTIONS, None, (), self.observed)

    def test_repeated_examples_masks_and_submission_storage(self) -> None:
        packed = array("I", (n for row in BATCHES for n in row))
        rows = memoryview(packed).cast("B").cast("I", (len(BATCHES), BATCH))
        checked = self.model.replay_batches(self.replay, rows)
        packed[0] = 6
        self.assertIs(self.model.replay_batches(self.replay, BATCHES), checked)
        counts = [sum(self.observed[i] for i in row) for row in BATCHES]
        self.assertEqual(len(checked), len(counts))
        coordinates = 5 * BATCH * ACTIONS * FEATURES
        self.assertEqual(list(checked._scales), [coordinates / (n * FEATURES) for n in counts])
        for limit in (1, 2, 5):
            submissions = checked._chunks(limit)
            self.assertIs(checked._chunks(limit), submissions)
            actual = [n for _, source, _, _ in submissions for n in source.numbers]
            self.assertEqual(actual, [n for row in BATCHES for n in row])
        self.assertIsNot(self.model.replay_batches(self.replay, rows), checked)

    def test_partitions_lend_one_owned_index_buffer_at_the_correct_offsets(self) -> None:
        self.replay._kept = SimpleNamespace(address=1), SimpleNamespace(address=2)
        for immutable in (False, True):
            packed = array("I", (n for row in BATCHES for n in row))
            data = packed.tobytes() if immutable else packed
            rows = memoryview(data).cast("B").cast("I", (len(BATCHES), BATCH))
            self.replay._checked = None
            checked = self.model.replay_batches(self.replay, rows)
            packed[0] = 6
            owner = checked._numbers.obj
            for limit in (2, 1, len(BATCHES)):
                for start, source, _, _ in checked._chunks(limit):
                    self.assertIs(source.numbers.obj, checked._numbers.obj)
                    _, kept = source.given()
                    self.assertEqual(list(kept[3]), [n for row in BATCHES[start:start + limit] for n in row])
            if not immutable:
                self.assertIs(checked._numbers.obj, owner)
            self.assertIs(checked._chunks(len(BATCHES)), checked._chunks(len(BATCHES) + 1))
            self.assertIs(self.model.replay_batches(self.replay, BATCHES), checked)

    def test_iterator_can_reuse_its_row_and_immutable_storage_can_be_shared(self) -> None:
        def rows() -> Iterator[list[int]]:
            scratch = []
            for row in BATCHES:
                scratch[:] = row
                yield scratch

        checked = self.model.replay_batches(self.replay, rows())
        self.assertIs(self.model.replay_batches(self.replay, BATCHES), checked)
        raw = array("I", BATCHES[0]).tobytes()
        packed = memoryview(raw).cast("I", (1, BATCH))
        single = self.model.replay_batches(self.replay, packed)
        self.assertIs(single._numbers.obj, raw)
        mutable = memoryview(bytearray(raw)).cast("I", (1, BATCH))
        self.assertIs(self.model.replay_batches(self.replay, mutable), single)
        mutable[0, BATCH - 1] = 3
        changed = self.model.replay_batches(self.replay, mutable)
        self.assertIsNot(changed, single)
        self.assertIs(self.model.replay_batches(self.replay, mutable), changed)
        mutable[0, BATCH - 1] = 1
        self.assertEqual(changed._numbers[-1], 3)
        self.assertIsNot(self.model.replay_batches(self.replay, mutable), changed)
        self.assertEqual(len(single), 1)

    def test_immutable_cache_requires_exact_length_for_borrowed_schedules(self) -> None:
        packed = array("I", (n for row in BATCHES for n in row))
        raw = packed.tobytes()
        mutable = memoryview(packed).cast("B").cast("I", (len(BATCHES), BATCH))
        for stored, incoming in ((2, 1), (2, 3)):
            key = memoryview(raw[:stored * BATCH * 4]).cast("I", (stored, BATCH))
            cached = self.model.replay_batches(self.replay, key)
            self.assertIs(cached._numbers.obj, key.obj)
            self.assertIs(self.model.replay_batches(self.replay, mutable[:stored]), cached)
            checked = self.model.replay_batches(self.replay, mutable[:incoming])
            self.assertIsNot(checked, cached)
            self.assertEqual(len(checked), incoming)

    def _schedule(self, row: list[int], blocks: int = 1,
                  owner: type[bytearray] | type[bytes] = bytearray) -> ReplayBatches:
        rows = memoryview(owner(array("I", row) * blocks)).cast("I", (blocks, BATCH))
        return self.model.replay_batches(self.replay, rows)

    def test_retained_submission_keeps_its_schedule_indices(self) -> None:
        self.replay._kept = SimpleNamespace(address=1), SimpleNamespace(address=2)
        source = self._schedule([0] * BATCH, 2)._chunks(2)[0][1].rest(1)
        self._schedule([1] * BATCH, 2)
        self._schedule([3] * BATCH, 2)
        self.assertEqual(list(source.numbers), [0] * BATCH)
        indices = source.given()[1][3]
        del source
        self._schedule([5] * BATCH, 2)
        self.assertEqual(list(indices), [0] * BATCH)

    def test_only_released_schedules_lend_their_storage(self) -> None:
        retained = copy(self._schedule([0] * BATCH))
        first_scales = list(retained._scales)
        second = self._schedule([1] * BATCH)
        indices, scales = second._numbers, second._scales
        del second
        third = self._schedule([3] * BATCH)
        self.assertIsNot(third._numbers.obj, retained._numbers.obj)
        self.assertIsNot(third._scales, retained._scales)
        collect()
        fourth = self._schedule([5] * BATCH)
        self.assertIs(fourth._numbers, indices)
        self.assertIs(fourth._scales, scales)
        self.assertEqual(list(fourth._numbers), [5] * BATCH)
        self.assertEqual(list(retained._numbers), [0] * BATCH)
        self.assertEqual(list(retained._scales), first_scales)
        with self.assertRaises(ValueError):
            self._schedule([EXAMPLES] * BATCH)
        self.assertIs(self._schedule([5] * BATCH), fourth)

    @patch.object(_prediction_replay, "_SCRATCH_VALUES", 2)  # Only one double fits.
    def test_spare_limit_counts_only_buffers_returned_to_the_pool(self) -> None:
        for owner in (bytes, bytearray):
            first = self._schedule([0] * BATCH, owner=owner)
            scales, indices = first._scales, first._numbers
            del first
            self._schedule([1] * BATCH, owner=owner)
            third = self._schedule([3] * BATCH, owner=owner)
            self.assertIs(third._scales, scales)
            self.assertIsNot(third._numbers.obj, indices.obj)

    def test_spare_snapshot_requires_the_same_number_of_indices(self) -> None:
        for blocks in (4, 2, 1, 3, 5):
            checked = self._schedule([0, 1, 3], blocks)
            self.assertEqual(list(checked._numbers), [0, 1, 3] * blocks)
            self.assertEqual(len(checked._scales), blocks)
            del checked

    def test_stream_snapshots_indices_before_advancing(self) -> None:
        class Selection:
            def __index__(self) -> int:
                return self.number

        def rows() -> Iterator[list[Any]]:
            item = Selection()
            for item.number in (0, 1, 3):
                yield [item] * BATCH

        checked = self.model.replay_batches(self.replay, rows())
        self.assertEqual(list(checked._numbers), [0] * BATCH + [1] * BATCH + [3] * BATCH)

    def test_stream_can_release_and_resize_between_rows(self) -> None:
        def rows() -> Iterator[memoryview[int]]:
            scratch = array("I")
            for row in BATCHES:
                scratch.extend(row)
                yield memoryview(scratch)
                del scratch[:]

        checked = self.model.replay_batches(self.replay, rows())
        for code in ("I", "h", "Q"):
            self.assertIs(self.model.replay_batches(self.replay, (array(code, row) for row in BATCHES)), checked)
        with self.assertRaisesRegex(ValueError, "name examples"):
            self.model.replay_batches(self.replay, [array("i", [0, 1, -1])])
        self.assertIs(self.model.replay_batches(self.replay, BATCHES), checked)

    def test_stream_checks_actual_row_width_before_requesting_another(self) -> None:
        def rows() -> Iterator[Iterator[int]]:
            yield iter(BATCHES[0])
            yield iter(BATCHES[1][:-1])
            self.fail("consumed a row after a shape error")

        with self.assertRaisesRegex(ValueError, "expects shape"):
            self.model.replay_batches(self.replay, rows())

    def test_snapshot_cache_distinguishes_batch_boundaries_and_mutable_owners(self) -> None:
        packed = array("I", [0, 1, 2, 3, 4, 5])
        data = memoryview(packed).cast("B").toreadonly()
        rows = data.cast("I", (2, 3))
        checked = self.model.replay_batches(self.replay, rows)
        self.assertIs(self.model.replay_batches(self.replay, rows), checked)
        other = SuccessorPredictor(2, WIDTH, (8, 5), ACTIONS, FEATURES, seed=29, device="cpu", **TIMING)
        pairs = other.replay_batches(self.replay, data.cast("I", (3, 2)))
        self.assertEqual(len(pairs), 3)
        self.assertIsNot(pairs, checked)
        packed[0] = 6
        self.assertEqual(pairs._numbers[0], 0)
        self.assertEqual(checked._numbers[0], 0)
        self.assertIsNot(other.replay_batches(self.replay, data.cast("I", (3, 2))), pairs)

    def test_invalid_schedule_leaves_cached_batches_usable(self) -> None:
        checked = self.model.replay_batches(self.replay, BATCHES)
        for row, error in (((4, 2, 2), "each replay batch"), ((1, 2, EXAMPLES), "from 0")):
            with self.assertRaisesRegex(ValueError, error):
                self.model.replay_batches(self.replay, BATCHES + (row,))
            self.assertIs(self.model.replay_batches(self.replay, BATCHES), checked)

    def test_composed_width_and_immutable_slice(self) -> None:
        catalog = ((1., 0.),) * ACTIONS
        replay = SuccessorReplay("cpu", self.replay.shape, ACTIONS, catalog, (), self.observed)
        data = array("I", [6, 6, 6, 0, 1, 1]).tobytes()
        rows = memoryview(data)[12:].cast("I", (1, BATCH))
        checked = self.model.replay_batches(replay, rows)
        self.assertEqual(list(checked._scales), [5 * BATCH * (FEATURES + 2) / (4 * FEATURES)])

    def test_wide_contiguous_schedules_use_native_index_staging(self) -> None:
        from elisa_learn import _cpu
        from elisa_learn._gpu_training._examples import _numbers

        reference = self.model.replay_batches(self.replay, BATCHES)
        for kind in ("q", "Q", "l", "L"):
            storage = array(kind, [99, *(n for row in BATCHES for n in row), 99])
            if storage.itemsize != 8:
                continue
            rows = memoryview(storage)[1:-1].cast("B").cast(kind, (len(BATCHES), BATCH)).toreadonly()
            with patch.object(_cpu, "snapshot_wide_replay", wraps=_cpu.snapshot_wide_replay) as prepare:
                self.assertIs(self.model.replay_batches(self.replay, rows), reference)
                self.assertEqual(prepare.call_count, 1)
            self.assertEqual(list(_numbers(rows, EXAMPLES, BATCH)), [n for row in BATCHES for n in row])
            for value in ((-1, EXAMPLES, 2**32) if kind.islower() else (EXAMPLES, 2**32, 2**64 - 1)):
                storage[-2] = value
                with self.assertRaisesRegex(ValueError, "batches must name examples"):
                    self.model.replay_batches(self.replay, rows)
                with self.assertRaisesRegex(ValueError, "batches must name examples"):
                    _numbers(rows, EXAMPLES, BATCH)
                self.assertIs(self.replay._checked, reference)
            self.assertEqual(list(reference._numbers), [n for row in BATCHES for n in row])

    def test_wide_schedule_cache_requires_the_same_number_of_examples(self) -> None:
        short = self.model.replay_batches(self.replay, [[0] * BATCH])
        values = array("q", [0]) * (4 * BATCH)
        rows = memoryview(values).cast("B").cast("q", (4, BATCH))
        checked = self.model.replay_batches(self.replay, rows)
        self.assertIsNot(checked, short)
        self.assertEqual(len(checked), 4)
        self.assertIs(self.model.replay_batches(self.replay, rows), checked)
        rows[3, 0] = rows[3, 1] = rows[3, 2] = 2
        with self.assertRaisesRegex(ValueError, "observed successor"):
            self.model.replay_batches(self.replay, rows)
        self.assertIs(self.replay._checked, checked)
        self.assertEqual(list(checked._numbers), [0] * (4 * BATCH))

    def test_direct_schedule_checks_supplied_counts(self) -> None:
        numbers = array("I", BATCHES[0])
        checked = _prediction_replay.ReplayBatches(self.replay, BATCH, numbers, array("Q", [4]))
        self.assertEqual(list(checked._scales), [5 * BATCH * ACTIONS / 4])
        with self.assertRaisesRegex(ValueError, "observation counts"):
            _prediction_replay.ReplayBatches(self.replay, BATCH, numbers, array("Q", [3]))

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

    def test_action_rows_stop_at_the_first_wrong_width(self) -> None:
        args = array("f", [1, 2, 3, 4]), 2, 2, 1, 2, array("f")

        def rows(last: tuple[int | None, ...]) -> Iterator[Iterator[int | None]]:
            yield iter((None, 1))
            yield iter(last)
            self.fail("consumed another row after invalid action width")

        for last in ((), (0,), (1, None, None)):
            with self.assertRaisesRegex(ValueError, "one executed action"):
                _prediction_replay._compact_targets(rows(last), *args)

    def test_keep_replay_borrows_immutable_float_histories(self) -> None:
        from ctypes import string_at

        from elisa_learn._gpu_training._native import _view

        # Exercise the unsigned-byte owner through the real upload binding.
        observations = array("f", range(2 * WIDTH)).tobytes()
        features = array("f", range(2 * FEATURES)).tobytes()
        frames = memoryview(observations).cast("f", (1, 2, WIDTH))
        targets = memoryview(features).cast("f", (1, 2, FEATURES))
        uploaded = []

        def keep(values: Floats) -> object:
            view, owner = _view(values)
            uploaded.append((values, string_at(view.data, 4 * view.len)))
            return owner

        with (patch.object(_prediction_replay, "_trainer", return_value=SimpleNamespace(keep_frames=keep)),
              patch.object(_prediction_replay, "_compact_targets",
                           wraps=_prediction_replay._compact_targets) as prepare):
            replay = self.model.keep_replay(frames, [[0, 1]], targets)
        self.assertIs(uploaded[0][0].obj, observations)
        self.assertEqual(uploaded[0][1], observations)
        self.assertIs(prepare.call_args.args[1].obj, features)
        self.assertEqual(list(replay._observed), [2])

    def test_keep_replay_snapshots_mutable_owners_before_action_callbacks(self) -> None:
        observations = array("f", range(2 * WIDTH))
        features = array("f", range(2 * FEATURES))
        original = observations.tobytes()
        frames = memoryview(observations).cast("B").cast("f", (1, 2, WIDTH)).toreadonly()
        targets = memoryview(features).cast("B").cast("f", (1, 2, FEATURES)).toreadonly()

        class ChangingIndex:
            def __index__(self) -> int:
                observations[0] = -99.
                features[0] = -99.
                return 0

        trainer = SimpleNamespace(keep_frames=lambda values: values.tobytes())
        with patch.object(_prediction_replay, "_trainer", return_value=trainer):
            expected = self.model.keep_replay(frames, [[0, 1]], targets)
            replay = self.model.keep_replay(frames, [[ChangingIndex(), 1]], targets)
        self.assertEqual((observations[0], features[0]), (-99., -99.))
        self.assertEqual(replay._kept, expected._kept)
        self.assertEqual(replay._kept[0], original)

    def test_reentrant_replay_uses_independent_mutable_snapshots(self) -> None:
        observations = array("f", range(2 * WIDTH))
        features = array("f", range(2 * FEATURES))
        frames = memoryview(observations).cast("B").cast("f", (1, 2, WIDTH))
        targets = memoryview(features).cast("B").cast("f", (1, 2, FEATURES))
        observed = []

        def keep(values: memoryview[float]) -> bytes:
            observed.append(values.obj)
            return values.tobytes()

        model = self.model

        class ReentrantIndex:
            def __index__(self) -> int:
                observations[0] = -9.
                features[0] = -8.
                model.keep_replay(frames, [[0, 1]], targets)
                return 0

        with patch.object(_prediction_replay, "_trainer", return_value=SimpleNamespace(keep_frames=keep)):
            first = model.keep_replay(frames, [[0, 1]], targets)
            scratch, target_scratch = model._replay_input_staging
            observed.clear()
            second = model.keep_replay(frames, [[ReentrantIndex(), 1]], targets)
        self.assertEqual(second._kept, first._kept)
        self.assertIsNot(observed[0], scratch)
        self.assertIs(observed[2], scratch)
        self.assertIs(model._replay_input_staging[1], target_scratch)
        with (patch.object(_prediction_replay, "_trainer", return_value=SimpleNamespace(keep_frames=keep)),
              patch.object(_prediction_replay, "_SCRATCH_VALUES", 1)):
            model.keep_replay(frames, [[0, 1]], targets)
        self.assertFalse(hasattr(model, "_replay_input_staging"))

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

    def test_strided_replay_snapshots_keep_logical_order(self) -> None:
        from elisa_learn import _cpu

        physical = array("f", range(3 * 2 * WIDTH))
        frames = memoryview(physical).cast("B").cast("f", (3, 2, WIDTH))[::-1]
        targets = memoryview(array("f", range(3 * 2 * FEATURES))).cast("B").cast("f", (3, 2, FEATURES))[::-1]
        original = frames.tobytes()
        uploaded = []

        def keep(values: memoryview[float]) -> bytes:
            uploaded.append(values)
            return values.tobytes()

        with (patch.object(_prediction_replay, "_trainer", return_value=SimpleNamespace(keep_frames=keep)),
              patch.object(_cpu, "snapshot_fp32_slabs", wraps=_cpu.snapshot_fp32_slabs) as snapshot,
              patch.object(_prediction_replay, "_compact_targets",
                           wraps=_prediction_replay._compact_targets) as prepare):
            replay = self.model.keep_replay(frames, [[0, 1]] * 3, targets)
        self.assertEqual(snapshot.call_count, 2)
        self.assertEqual(replay._kept[0], original)
        self.assertEqual(list(replay._observed), [2, 2, 2])
        self.assertIs(type(uploaded[0]), memoryview)
        self.assertIs(type(uploaded[0].obj), bytes)
        feature_snapshot = prepare.call_args.args[1]
        self.assertEqual(feature_snapshot.tobytes(), targets.tobytes())
        self.assertIs(type(feature_snapshot.obj), bytes)
        physical[-1] = -99.
        self.assertEqual(uploaded[0].tobytes(), original)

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

    def test_replay_rejects_partial_coefficient_rows(self) -> None:
        with self.assertRaisesRegex(ValueError, "one row per action"):
            _prediction_replay._compact_targets([[0]], array("f", [1]), 1, 1, 1, 2, array("f", [1, 2, 3]))

    def test_replay_staging_reuses_a_typed_prefix_without_truncating_capacity(self) -> None:
        features = array("f", [1, 2, 3, 4])
        for catalog in (array("f"), array("f", [1, 2, 3, 4])):
            args = features, 2, 2, 1, 2, catalog
            staging, _ = _prediction_replay._compact_targets([[0, 1], [1, 0]], *args)
            original = staging.tobytes()
            short, _ = _prediction_replay._compact_targets(
                [[1, 0]], features[:2], 1, 2, 1, 2, catalog, scratch=staging)
            self.assertEqual(short.format, "f")
            self.assertIs(short.obj, staging.obj)
            self.assertNotEqual(short.tobytes(), original[:short.nbytes])
            self.assertEqual(staging[len(short):].tobytes(), original[short.nbytes:])
            full, _ = _prediction_replay._compact_targets([[0, 1], [1, 0]], *args, scratch=staging)
            self.assertIs(full, staging)
            self.assertEqual(full.tobytes(), original)

    def test_encoded_action_layouts_and_masked_features(self) -> None:
        features = array("f", [1, float("nan"), 3, 4])
        codes = memoryview(array("I", [2, 0, 1, 2])).cast("B").cast("I", (2, 2))
        for catalog in (array("f"), array("f", [1, 2, 3, 4])):
            args = features, 2, 2, 1, 2, catalog
            expected, counts = _prediction_replay._compact_targets([[1, None], [0, 1]], *args)
            actual, found = _prediction_replay._compact_targets(codes, *args, encoded_actions=True)
            self.assertEqual(actual.tobytes(), expected.tobytes())
            scratch = array("f", [-1]) * (len(expected) + 3)
            prefix, _ = _prediction_replay._compact_targets(codes, *args, encoded_actions=True, scratch=scratch)
            self.assertIs(prefix.obj, scratch)
            self.assertEqual(prefix.tobytes(), expected.tobytes())
            self.assertEqual(list(scratch[-3:]), [-1] * 3)
            self.assertEqual(list(found), [1, 2])
            self.assertEqual(found, counts)
            if not catalog:
                self.assertEqual(list(actual[1:]), [2, 1, 0, 0, 1, 3, 2, 4])
            else:
                self.assertEqual(list(actual[:3]), [1, 3, 4])
                self.assertEqual(list(actual[4:]), [0, 0, 3, 1, 2, 4, 3, 4])
        with self.assertRaises(TypeError):
            _prediction_replay._compact_targets(features, *args, encoded_actions=True)
        with self.assertRaises(ValueError):
            _prediction_replay._compact_targets(codes[0:1], *args, encoded_actions=True)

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
            self.assertFalse(_cpu.snapshot_replay(self.observed, numbers, BATCH, 20, 2, output, scales))
            self.assertEqual(list(scales), [-1, -1])
        numbers = array("I", [0, 1, 2, 2, 4, 3])
        self.assertFalse(_cpu.snapshot_replay(self.observed, numbers, BATCH, 20, 2, output[:-1], scales))
        self.assertEqual(list(scales), [-1, -1])
        self.assertTrue(_cpu.snapshot_replay(self.observed, numbers, BATCH, 20, 2, output, scales))
        self.assertEqual(output, numbers)
        self.assertEqual(list(scales), [20 / 6, 20 / 8])

    def test_rejected_mutable_schedule_preserves_the_cached_snapshot(self) -> None:
        source = array("I", [0, 1, 2, 2, 4, 3])
        rows = memoryview(source).cast("B").cast("I", (2, BATCH))
        checked = self.model.replay_batches(self.replay, rows)
        for invalid, reason in ((EXAMPLES, "name examples"), (2, "observed successor")):
            source[-1] = invalid
            with self.assertRaisesRegex(ValueError, reason):
                self.model.replay_batches(self.replay, rows)
            self.assertEqual(checked._numbers[-1], 3)
        source[-1] = 3
        self.assertIs(self.model.replay_batches(self.replay, rows), checked)

    def test_native_invalid_late_entries_do_not_write_a_prefix(self) -> None:
        from elisa_learn import _cpu

        scales = array("d", [-1, -1])
        for numbers in ([0, 1, 2, 3, 4, 2**32 - 1], [1, 2, 3, 4, 5], [0, 1, 2, 2, 4, 2]):
            self.assertFalse(_cpu.replay_scales(self.observed, array("I", numbers), BATCH, 20, 2, scales))
            self.assertEqual(list(scales), [-1, -1])
        numbers = array("I", [0]) * 6
        for args in ((0, 20, 2), (BATCH, 0, 2), (BATCH, 20, 0), (BATCH + 1, 20, 2)):
            self.assertFalse(_cpu.replay_scales(self.observed, numbers, *args, scales))
            self.assertEqual(list(scales), [-1, -1])
        self.assertTrue(_cpu.replay_scales(array("I", [2**32 - 1]), numbers, BATCH, 20, 2, scales))
        self.assertEqual(list(scales), [20 / (BATCH * (2**32 - 1) * 2)] * 2)


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class PredictiveReplay(unittest.TestCase):
    def test_upload_reuses_only_host_storage(self) -> None:
        model, reference = predictor(), predictor()
        frames, actions, targets = data(5)
        codes = array("I", (0 if a is None else a + 1 for row in actions for a in row))
        view = memoryview(codes).cast("B").cast("I", (EXAMPLES, 5))
        first = model.keep_replay(frames, view, targets, encoded_actions=True)
        scratch = model._replay_staging
        shorter = model.keep_replay(*data(3))
        self.assertIs(model._replay_staging, scratch)
        self.assertEqual(shorter.device_bytes, reference.keep_replay(*data(3)).device_bytes)
        other = reference.keep_replay(frames, actions, targets)
        codes[:] = array("I", (code % ACTIONS + 1 if code else 0 for code in codes))
        second = model.keep_replay(frames, view, targets, encoded_actions=True)
        self.assertIs(model._replay_staging, scratch)
        self.assertIsNot(first._observed, second._observed)
        self.assertEqual(first._observed, other._observed)
        self.assertEqual(model.train_replay(first, BATCHES, eta=0.02),
                         reference.train_replay(other, BATCHES, eta=0.02))

    def test_replay_matches_fresh_batches_and_reuses_kept_storage(self) -> None:
        for steps in (5, 65):
            for optimizer in ("sgd", "adam"):
                with self.subTest(steps=steps, optimizer=optimizer):
                    direct, kept = predictor(), predictor()
                    frames, actions, targets = data(steps)
                    # The kept examples can outlive their original trainer and use another batch size.
                    replay = predictor(1).keep_replay(frames, actions, targets)
                    self.assertIsInstance(replay, SuccessorReplay)
                    self.assertEqual(replay.shape, (EXAMPLES, steps, WIDTH, FEATURES))
                    self.assertEqual(replay.device_bytes, 4 * (1 + EXAMPLES * steps * (WIDTH + FEATURES + 1)))
                    self.assertLess(replay.device_bytes, EXAMPLES * steps * 4 * (WIDTH + ACTIONS * FEATURES))
                    for _ in range(2):
                        expected = [direct.train_blocks(*(sampled(values, numbers, steps)
                                                          for values in (frames, actions, targets)),
                                                        block=steps, eta=0.02, optimizer=optimizer, start=True)
                                    for numbers in BATCHES]
                        with patch.object(_prediction_replay, "_device_call", wraps=_prediction_replay._device_call) as run:
                            actual = kept.train_replay(replay, BATCHES, eta=0.02, optimizer=optimizer, max_batches=2)
                        self.assertEqual(run.call_count, 3)
                        for call in run.call_args_list:
                            source = call.args[1][0]
                            self.assertEqual(source.given()[0], (None, None))
                            self.assertIs(source.examples._kept, replay._kept)
                        self.assertEqual(len(actual), len(expected))
                        for found, wanted in zip(actual, expected):
                            self.assertAlmostEqual(found, wanted, places=6)
                        obtained, wanted = kept.network.state_dict(), direct.network.state_dict()
                        self.assertEqual(obtained["steps"], wanted["steps"])
                        self.assertEqual(obtained.get("adam_steps"), wanted.get("adam_steps"))
                        for current, reference in zip(obtained["layers"], wanted["layers"]):
                            for field in ("weights", "bias", "soma", "rates", "error_state", "errors",
                                          "velocity", "second_moment"):
                                for value, expected_value in zip(current.get(field, ()), reference.get(field, ())):
                                    self.assertAlmostEqual(value, expected_value, places=6, msg=field)

    def test_a_repeated_schedule_is_checked_once_and_holds_nothing_alive(self) -> None:
        model = predictor()
        replay = model.keep_replay(*data(5))
        checked = model.replay_batches(replay, BATCHES)
        self.assertIs(model.replay_batches(replay, [list(row) for row in BATCHES]), checked)
        self.assertIsNot(model.replay_batches(replay, BATCHES[:2]), checked)
        model.train_replay(replay, checked, eta=0.02)
        model.train_replay(replay, BATCHES[:2], eta=0.02)
        history, network = ref(replay), ref(model.network)
        del replay, model
        self.assertIsNone(history())
        collect()  # the network and its block learner name each other
        self.assertIsNone(network())
        self.assertEqual(len(checked), len(BATCHES))

    def test_empty_batch_rejected_before_any_gpu_update(self) -> None:
        model = predictor()
        frames, actions, targets = data(3)
        actions[-1] = [None] * 3
        replay = model.keep_replay(frames, actions, targets)
        before = model.network.state_dict()
        with self.assertRaisesRegex(ValueError, "each replay batch"):
            model.train_replay(replay, ((0, 1, 2), (6, 6, 6)), eta=0.01)
        self.assertEqual(model.network.state_dict(), before)
        with self.assertRaisesRegex(ValueError, "one executed action"):
            model.keep_replay(frames, [*actions, ()], targets)
        with self.assertRaisesRegex(ValueError, "finite"):
            actions[-1][0] = 0
            targets[-1][0][0] = float("nan")
            model.keep_replay(frames, actions, targets)


if __name__ == "__main__":
    unittest.main()
