"""Streaming posterior parity, portable context isolation, and imagined adaptation."""

from __future__ import annotations

from array import array
from base64 import b85decode
from collections.abc import Iterable
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from random import Random
from struct import Struct
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
import unittest
from zlib import decompress

from elisa_learn import _cpu
from elisa_learn import SuccessorAdapter, SuccessorPlanner, SuccessorPredictor

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from elisa_learn import AdaptiveForecast, SuccessorSnapshot
    from elisa_learn._types import Dynamics

TIMING: Dynamics = {"dt": 0.125, "tau_m": 0.125, "tau_r": 0.125}
# A checkpoint that the library wrote before the heads of a correction had low parts, compressed. The test that reads it
# says what the correction had learned.
OLDER_CHECKPOINT = (
    "c-nLIarO@iay4XTfB+^2RDdpyPK)5s$B085JNRH<Ewax2VO5Jgj1MFp1dDG4(GA7(kM74MzGzRhUDaZHhb`w`r7~Y-ad`4(8e4g^=m8UfNcp"
    "?GAMABKwZ-2i^z7H4_sV0M<p+CttCn3NoZ1fRpFaQiBpQ6+OVNg9X5SXtmsZrCvW_{q-{oUTg{0)B{pW9eu&eF8Y0p3+Ak{s&ySHl}yszi*;"
    "lSCnr7yw`IHfYRh%_&;ue;`QWnIC!{Y<HW(XUr++0W<FCva}{J(At?&@epv!TY7h4Hi6`-+BD|IqjWXzB)%!_dm}Om)QPrx*Y)H%Y$$"
)


def dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(first * second for first, second in zip(left, right))


def solve(matrix: list[list[float]], right: Sequence[float]) -> tuple[float, ...]:
    """Independent dense elimination for the small information systems in these tests."""
    rows = [list(row) + [value] for row, value in zip(matrix, right)]
    for pivot in range(len(rows)):
        divisor = rows[pivot][pivot]
        rows[pivot] = [value / divisor for value in rows[pivot]]
        for row in range(len(rows)):
            if row != pivot:
                rows[row] = [left - rows[row][pivot] * right for left, right in zip(rows[row], rows[pivot])]
    return tuple(row[-1] for row in rows)


class Ridge:
    """The square root ridge kernel on arrays of its own."""

    def __init__(self, width: int, outputs: int, precision: float) -> None:
        self.width, self.targets = width, array("d", bytes(8 * width * outputs))
        self.upper = array("d", (sqrt(precision) * (row == column) for row in range(width) for column in range(row, width)))

    def update(self, features: Iterable[float], responses: Iterable[float]) -> None:
        _cpu.ridge_update(self.upper, self.targets, self.width, array("d", features), array("d", responses))

    def weights(self) -> "array[float]":
        weights = array("d", bytes(8 * len(self.targets)))
        _cpu.ridge_coefficients(self.upper, self.targets, self.width, weights)
        return weights


class NativeRidge(unittest.TestCase):
    def test_paired_rotations_match_streaming_at_extreme_scales(self) -> None:
        for width in (1, 3, 16):
            batched = Ridge(width, 2, 1.0)
            stepped = Ridge(width, 2, 1.0)
            scales = (1e200, -1e200, 0.0, 1e-150, 3.0)
            rows = [[scale / (column + 1) for column in range(width)] for scale in scales]
            batched.update([x for row in rows for x in row], [1.0, -2.0] * len(rows))
            for row in rows:
                stepped.update(row, [1.0, -2.0])
            self.assertEqual(batched.upper, stepped.upper)
            self.assertEqual(batched.targets, stepped.targets)

    def test_tiled_update_matches_streaming_across_partial_tiles(self) -> None:
        random = Random(43)
        batched = Ridge(7, 3, 0.25)
        stepped = Ridge(7, 3, 0.25)
        for count in (1, 15, 16, 17, 35):
            features = [random.uniform(-1, 1) if i % 5 else 0 for i in range(count * 7)]
            responses = [random.uniform(-1, 1) for _ in range(count * 3)]
            batched.update(features, responses)
            for row in range(count):
                stepped.update(features[7 * row:7 * (row + 1)], responses[3 * row:3 * (row + 1)])
            self.assertEqual(batched.upper, stepped.upper)
            self.assertEqual(batched.targets, stepped.targets)

    def test_batched_factor_and_predictions(self) -> None:
        batched = Ridge(2, 2, 1.0)
        stepped = Ridge(2, 2, 1.0)
        features = array("d", [1, 0, 0, 1])
        batched.update(features, [4, 6, 8, 10])
        stepped.update([1, 0], [4, 6])
        stepped.update([0, 1], [8, 10])
        self.assertEqual(batched.upper, stepped.upper)
        self.assertEqual(batched.targets, stepped.targets)
        for actual, expected in zip(batched.weights(), (2, 3, 4, 5)):
            self.assertAlmostEqual(actual, expected)


class SuccessorAdaptation(unittest.TestCase):
    def test_composed_menu_matches_scalar_before_and_after_learning(self) -> None:
        predictor = SuccessorPredictor(1, 2, (3,), 2, 2, seed=38, action_descriptors=((1,), (-1,)), **TIMING)
        predictor.observe([(.25, -.5)])
        for indices in (None, (), (1,), (2, 0)):
            adapter = SuccessorAdapter(predictor, hidden_indices=indices, prior_precision=.7,
                                       action_descriptors=((0,), (1,), (-1,)))
            snapshot = adapter.capture()
            for step in range(3):
                for actions in ((), (2, 0, 2, 1), (0, 1, 2)):
                    scalar = tuple(adapter.predict(snapshot, actions=(i,))[0] for i in actions)
                    batch = adapter.predict(snapshot, actions=iter(actions))
                    self.assertEqual(adapter.uncertainty(snapshot, actions=actions),
                                     tuple(row.variance for row in batch))
                    means = adapter.predict(snapshot, actions=actions, uncertainty=False)
                    self.assertEqual(len(batch), len(scalar))
                    for actual, expected, mean in zip(batch, scalar, means):
                        self.assertIsNone(mean.variance)
                        self.assertEqual(mean.features, actual.features)
                        self.assertAlmostEqual(actual.variance, expected.variance, places=12)
                        for left, right in zip(actual.features, expected.features):
                            self.assertAlmostEqual(left, right, places=12)
                adapter.update(snapshot, step, (1.25, -.5))

    def test_scratch_is_overwritten_after_a_failed_menu(self) -> None:
        predictor = SuccessorPredictor(1, 2, (3,), 2, 2, seed=38, action_descriptors=((1.,), (-1.,)), **TIMING)
        adapter = SuccessorAdapter(predictor, hidden_indices=(2, 0))
        snapshot = adapter.capture()._replace(hidden=(.5, float("nan"), -.25))
        adapter.update(snapshot, 1, (1., -1.))
        expected = adapter.predict(snapshot)
        with self.assertRaises(FloatingPointError):
            adapter.uncertainty(snapshot._replace(hidden=(.5, 0., float("inf"))))
        self.assertEqual(adapter.predict(snapshot), expected)
        self.assertEqual(adapter.uncertainty(snapshot), tuple(row.variance for row in expected))

    def test_packed_forecasts_own_their_results(self) -> None:
        for descriptors in (None, ((1.,), (-1.,))):
            predictor = SuccessorPredictor(1, 2, (3,), 2, 2, seed=38, action_descriptors=descriptors, **TIMING)
            adapter = SuccessorAdapter(predictor)
            snapshot = adapter.capture()
            adapter.update(snapshot, 0, (.5, -.25))
            for actions in ((), (1,), (1, 0, 1)):
                expected = adapter.predict(snapshot, actions=actions)
                means, variances = adapter.predict_packed(snapshot, actions=iter(actions))
                self.assertTrue(means.readonly and variances.readonly)
                self.assertEqual((means.format, variances.format), ("d", "d"))
                self.assertEqual(tuple(means), tuple(value for row in expected for value in row.features))
                self.assertEqual(tuple(variances), tuple(row.variance for row in expected))
                self.assertEqual(adapter.predict_packed(snapshot, actions=actions, uncertainty=False), (means, None))
            saved = means.tobytes(), variances.tobytes()
            adapter.update(snapshot, 1, (3., 4.))
            adapter.predict_packed(snapshot)
            self.assertEqual((means.tobytes(), variances.tobytes()), saved)
            with self.assertRaises(ValueError):
                adapter.predict_packed(snapshot, actions=[2])

    def test_independent_menus_track_sparse_updates_and_restore(self) -> None:
        predictor = SuccessorPredictor(1, 2, (3,), 5, 2, seed=38, **TIMING)
        predictor.observe([(.25, -.5)])
        adapter = SuccessorAdapter(predictor, hidden_indices=(2, 0))
        snapshot = adapter.capture()
        actions = (4, 1, 0, 4, 3)

        def check() -> tuple[AdaptiveForecast, ...]:
            expected = tuple(adapter.predict(snapshot, actions=(i,))[0] for i in actions)
            self.assertEqual(adapter.uncertainty(snapshot, actions=actions), tuple(x.variance for x in expected))
            self.assertEqual(adapter.predict(snapshot, actions=actions), expected)
            packed, variances = adapter.predict_packed(snapshot, actions=iter(actions))
            self.assertEqual(tuple(packed), tuple(v for x in expected for v in x.features))
            self.assertEqual(tuple(variances), tuple(x.variance for x in expected))
            self.assertEqual(adapter.predict_packed(snapshot, actions=actions, uncertainty=False), (packed, None))
            return expected

        initial = adapter.state_dict()
        prior = check()
        adapter.update(snapshot, 4, (1., -1.))
        first = check()
        saved = adapter.state_dict()
        self.assertNotEqual(prior[0], first[0])
        for action in (1, 4, 3):
            adapter.update(snapshot, action, (2., 3.))
            check()
        adapter.load_state_dict(saved)
        self.assertEqual(check(), first)
        adapter.load_state_dict(initial)
        self.assertEqual(check(), prior)

    def test_repeated_default_menus_follow_learning_and_restored_state(self) -> None:
        predictor = SuccessorPredictor(1, 2, (3,), 5, 2, seed=38, **TIMING)
        predictor.observe([(.25, -.5)])
        adapter = SuccessorAdapter(predictor)
        snapshot = adapter.capture()
        initial = adapter.state_dict()
        before = adapter.predict_packed(snapshot)
        # Each change comes straight after a default-menu forecast, which reuses its packed arguments.
        adapter.update(snapshot, 3, (1., -1.))
        learned = adapter.predict_packed(snapshot)
        self.assertNotEqual(learned, before)
        adapter.load_state_dict(initial)
        self.assertEqual(adapter.predict_packed(snapshot), before)
        adapter.update(snapshot, 3, (1., -1.))
        self.assertEqual(adapter.predict_packed(snapshot), learned)
        means, variances = array("d", [0.]) * 10, array("d", [0.]) * 5
        adapter.predict_into(means, variances, snapshot=snapshot)
        self.assertEqual((means, variances), learned)
        self.assertEqual(learned, adapter.predict_packed(snapshot, actions=range(5)))

    def test_direct_prediction_freezes_activity_before_iterating_actions(self) -> None:
        for descriptors in (None, ((1.,), (-1.,))):
            predictor = SuccessorPredictor(1, 2, (3,), 2, 2, seed=38, action_descriptors=descriptors, **TIMING)
            predictor.observe([(.25, -.5)])
            adapter = SuccessorAdapter(predictor)
            snapshot = adapter.capture()
            adapter.update(snapshot, 0, (1., -1.))
            expected = adapter.predict_packed(snapshot, actions=(1, 0, 1))

            def choices() -> Iterator[int]:
                yield 1
                for layer in predictor.network.layers[-2:]:
                    layer.rates[0] += 2.
                yield 0
                yield 1

            actual = adapter.predict_packed(actions=choices())
            self.assertEqual(actual, expected)
            self.assertTrue(all(buffer.readonly for buffer in actual))
            self.assertEqual(adapter.predict_packed(uncertainty=False),
                             adapter.predict_packed(adapter.capture(), uncertainty=False))
            self.assertEqual(adapter.predict_packed(snapshot, actions=(1, 0, 1)), expected)
            self.assertEqual(adapter.predict_packed(actions=()), adapter.predict_packed(snapshot, actions=()))

    def test_reusable_outputs_match_selected_forecasts_before_and_after_updates(self) -> None:
        for descriptors in (None, ((1.,), (-1.,))):
            predictor = SuccessorPredictor(1, 2, (3,), 2, 2, seed=38, action_descriptors=descriptors, **TIMING)
            predictor.observe([(.25, -.5)])
            adapter = SuccessorAdapter(predictor)
            snapshot = adapter.capture()
            for menu in ((), (0,), (1, 0, 1)):
                means = array("d", [float("nan")]) * (2 * len(menu))
                variances = array("d", [float("nan")]) * len(menu)
                for source in (snapshot, None):
                    expected = adapter.predict_packed(source, actions=menu)
                    adapter.predict_into(means, None, snapshot=source, actions=iter(menu))
                    adapter.predict_into(None, variances, snapshot=source, actions=iter(menu))
                    self.assertEqual((means, variances), expected)
                    adapter.update(snapshot, 0, (1., -1.))
                    adapter.predict_into(means, variances, snapshot=source, actions=menu)
                    self.assertEqual((means, variances), adapter.predict_packed(source, actions=menu))

    def test_reusable_output_validation_precedes_writes(self) -> None:
        predictor = SuccessorPredictor(1, 2, (3,), 2, 1, seed=38, **TIMING)
        adapter = SuccessorAdapter(predictor)
        output = array("d", [23., 42.])
        for pair in ((None, None), (output, output), (array("d"), output), (output, array("d", [0.]))):
            with self.assertRaises(ValueError):
                adapter.predict_into(*pair)
        for pair in ((output, array("f", [1., 2.])), (memoryview(output), None)):
            with self.assertRaises(TypeError):
                adapter.predict_into(*pair)
        with self.assertRaises(ValueError):
            adapter.predict_into(output, actions=(0, 2))
        self.assertEqual(list(output), [23., 42.])

    def test_external_readout_retains_double_precision(self) -> None:
        predictor = SuccessorPredictor(1, 2, (3,), 2, 1, seed=38, **TIMING)
        adapter = SuccessorAdapter(predictor)
        snapshot = adapter.capture()._replace(rates=(1. + 2. ** -45, 1.e100))
        self.assertEqual(tuple(adapter.predict_packed(snapshot)[0]), snapshot.rates)

    def test_readout_cache_is_specific_to_the_captured_snapshot(self) -> None:
        predictor = SuccessorPredictor(1, 2, (3,), 2, 1, seed=38, **TIMING)
        adapter = SuccessorAdapter(predictor)
        first = adapter.capture()
        saved, _ = adapter.predict_packed(first)
        predictor.network.layers[-1].rates[0] = 7.
        second = adapter.capture()
        self.assertEqual(adapter.predict_packed(second)[0][0], 7.)
        self.assertEqual(adapter.predict_packed(first)[0], saved)
        self.assertEqual(tuple(saved), first.rates)
        external = second._replace(rates=(2., 3.))
        self.assertEqual(tuple(adapter.predict_packed(external)[0]), (2., 3.))
        self.assertEqual(tuple(adapter.predict_packed(second)[0]), second.rates)

    def test_independent_solve_failure_preserves_targets_and_other_heads(self) -> None:
        predictor = SuccessorPredictor(1, 2, (3,), 2, 1, seed=38, **TIMING)
        adapter = SuccessorAdapter(predictor, hidden_indices=())
        snapshot = adapter.capture()
        state = adapter.state_dict()
        state["factors"] = ((0, (.5, 0.), (1.7e308, 0.)), (1, (1., 0.), (.5, 0.)))
        adapter.load_state_dict(state)
        expected = adapter.predict(snapshot, actions=(1, 1))
        for _ in range(2):
            with self.assertRaises(FloatingPointError):
                adapter.predict_packed(snapshot)
            self.assertEqual(adapter.state_dict(), state)
            self.assertEqual(adapter.predict(snapshot, actions=(1, 1)), expected)
            self.assertEqual(adapter.uncertainty(snapshot), (4., 1.))

    def test_refused_evidence_and_factors_change_nothing(self) -> None:
        predictor = SuccessorPredictor(1, 2, (3,), 2, 1, seed=38, **TIMING)
        adapter = SuccessorAdapter(predictor, hidden_indices=(), observation_variance=1.0)
        snapshot = adapter.capture()._replace(rates=(0.0, 0.0))
        state = adapter.state_dict()
        state["factors"] = ((0, (1.0, 0.0), (1.7e308, 0.0)),)
        adapter.load_state_dict(state)
        expected, revision = adapter.predict(snapshot), adapter.revision
        with self.assertRaises(FloatingPointError):
            adapter.update(snapshot, 0, (1.7e308,))
        for action, target in ((2, (0.0,)), (-1, (0.0,)), (0, (float("inf"),)), (0, (0.0, 0.0))):
            with self.assertRaises(ValueError):
                adapter.update(snapshot, action, target)
        self.assertEqual((adapter.state_dict(), adapter.predict(snapshot), adapter.revision), (state, expected, revision))
        for factor in ((0.0,), (-1.0,), (1.0, 2.0), (float("inf"),)):
            with self.subTest(factor=factor), self.assertRaises(ValueError):
                adapter.load_state_dict({**state, "factors": ((0, factor, (0.0,)),)})

    def test_a_stretch_teaches_what_its_steps_do(self) -> None:
        random = Random(5)
        for descriptors in (None, ((1.,), (-1.,), (.5,), (0.,), (2.,))):
            predictor = SuccessorPredictor(1, 2, (3,), 5, 2, seed=38, action_descriptors=descriptors, **TIMING)
            stepped, whole = (SuccessorAdapter(predictor, hidden_indices=(2, 0)) for _ in range(2))
            start = stepped.capture()
            hidden, rates, features = ([[random.uniform(-1, 1) for _ in range(width)] for _ in range(20)]
                                       for width in (len(start.hidden), len(start.rates), 2))
            actions = [random.randrange(5) for _ in range(20)]
            for activity, read, action, row in zip(hidden, rates, actions, features):
                stepped.update(start._replace(hidden=tuple(activity), rates=tuple(read)), action, row)
            flat = [[value for row in rows for value in row] for rows in (hidden, rates, features)]
            whole.follow(flat[0], flat[1], actions, flat[2])
            self.assertEqual((whole.state_dict(), whole.revision), (stepped.state_dict(), 20))
            with self.assertRaises(ValueError):
                whole.follow(flat[0][1:], flat[1], actions, flat[2])
            self.assertEqual(whole.state_dict(), stepped.state_dict())
            features[7][0] = float("nan")
            stopped, short = (SuccessorAdapter(predictor, hidden_indices=(2, 0)) for _ in range(2))
            with self.assertRaises(FloatingPointError):
                stopped.follow(flat[0], flat[1], actions, [value for row in features for value in row])
            short.follow(flat[0][:7 * len(hidden[0])], flat[1][:7 * len(rates[0])], actions[:7], flat[2][:14])
            self.assertEqual((stopped.state_dict(), stopped.revision), (short.state_dict(), 7))
            short.follow((), (), (), ())
            self.assertEqual(short.revision, 7)

    def test_checkpoint_carries_on_and_refuses_another_shape_or_prior(self) -> None:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "correction"
            for descriptors in (None, ((1.,), (-1.,), (.5,))):
                predictor = SuccessorPredictor(1, 2, (3,), 3, 2, seed=38, action_descriptors=descriptors, **TIMING)
                predictor.observe([(.25, -.5)])
                adapter, other = (SuccessorAdapter(predictor, hidden_indices=(2, 0)) for _ in range(2))
                snapshot = adapter.capture()
                adapter.update(snapshot, 1, (1., -1.))
                adapter.update(snapshot, 2, (2., 1.))
                adapter.save(path)
                other.load(path)
                for each in (adapter, other):
                    each.update(snapshot, 0, (.5, .25))
                self.assertEqual(other.state_dict(), adapter.state_dict())
                self.assertEqual(other.predict(snapshot), adapter.predict(snapshot))
                settings: dict[str, Any]
                for settings in ({"hidden_indices": (0, 2)}, {"hidden_indices": (2,)},
                                 {"hidden_indices": (2, 0), "prior_precision": 2.0}):
                    with self.assertRaises(ValueError):
                        SuccessorAdapter(predictor, **settings).load(path)

    def test_what_was_kept_without_low_parts_still_loads(self) -> None:
        for descriptors in (None, ((1.,), (-1.,), (.5,))):
            predictor = SuccessorPredictor(1, 2, (3,), 3, 2, seed=38, action_descriptors=descriptors, **TIMING)
            predictor.observe([(.25, -.5)])
            adapter, stated, filed = (SuccessorAdapter(predictor, hidden_indices=(2, 0)) for _ in range(3))
            snapshot = adapter.capture()
            for step in range(20):
                adapter.update(snapshot, step % 2, (1. / (step + 1), -.3 * step))
            adapter.predict(snapshot)
            state = adapter.state_dict()
            halves = tuple((group, upper[:len(upper) // 2], targets[:len(targets) // 2])
                           for group, upper, targets in state["factors"])
            stated.load_state_dict({**state, "version": 1, "factors": halves})
            with TemporaryDirectory() as folder:
                path = Path(folder) / "correction"
                adapter.save(path)
                path.write_bytes(self.without_low_parts(path.read_bytes()))
                filed.load(path)
            for each in (stated, filed):
                self.assertEqual(each.predict(snapshot), adapter.predict(snapshot))
                nought = tuple((group, (*upper, *bytes(len(upper))), (*targets, *bytes(len(targets))))
                               for group, upper, targets in halves)
                self.assertEqual(each.state_dict()["factors"], nought)

    def test_a_file_from_before_low_parts_goes_on(self) -> None:
        predictor = SuccessorPredictor(1, 2, (3,), 3, 2, seed=38, **TIMING)
        predictor.observe([(.25, -.5)])
        adapter, older = (SuccessorAdapter(predictor, hidden_indices=(2, 0)) for _ in range(2))
        # What the file learned from, as machines may round a network's activity differently.
        snapshot = adapter.capture()._replace(
            hidden=(-0.16892856359481812, -0.3285926878452301, 0.08238720148801804),
            rates=(-0.21435648202896118, -0.28461700677871704, -0.34195706248283386, -0.10079533606767654,
                   -0.029326599091291428, 0.22356462478637695))
        for step in range(20):
            adapter.update(snapshot, step % 2, (1. / (step + 1), -.3 * step))
        contents = decompress(b85decode(OLDER_CHECKPOINT))
        self.assertEqual(contents[:8], b"ELCORRE1")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "correction"
            path.write_bytes(contents)
            older.load(path)
            for _ in range(2):
                for one, other in zip(older.predict(snapshot), adapter.predict(snapshot)):
                    for found, expected in zip(one.features, other.features):
                        self.assertAlmostEqual(found, expected, places=12)
                for each in (older, adapter):
                    each.update(snapshot, 2, (.5, .25))
            older.save(path)
            self.assertEqual(path.read_bytes()[:8], b"ELCORRE2")

    def test_a_state_that_is_taken_over_goes_its_own_way(self) -> None:
        predictor = SuccessorPredictor(1, 2, (3,), 5, 2, seed=38, **TIMING)
        predictor.observe([(.25, -.5)])
        adapter, other = SuccessorAdapter(predictor), SuccessorAdapter(predictor)
        snapshot = adapter.capture()
        for action in range(5):
            adapter.update(snapshot, action, (action, -action))
        state, revision = adapter.state_dict(), other.revision
        other.load_state_dict(state)
        self.assertGreater(other.revision, revision)
        other.update(snapshot, 4, (9., 9.))
        self.assertEqual(adapter.state_dict(), state)
        self.assertNotEqual(other.state_dict(), state)
        with TemporaryDirectory() as folder, self.assertRaises(OSError):
            adapter.save(Path(folder) / "nowhere" / "correction")

    def test_what_is_learned_during_a_search_waits_for_the_next(self) -> None:
        predictor = SuccessorPredictor(1, 2, (3,), 40, 2, seed=38, **TIMING)
        predictor.observe([(.25, -.5)])
        still, taught = SuccessorAdapter(predictor), SuccessorAdapter(predictor)
        snapshot = still.capture()
        for adapter in (still, taught):
            adapter.update(snapshot, 1, (.5, .25))
        lessons = iter(range(40))

        def score(features: tuple[float, ...], path: tuple[int, ...]) -> float:
            return features[0] - features[1]

        def teaching(features: tuple[float, ...], path: tuple[int, ...]) -> float:
            # Every lesson is about another action, so the adapter needs more room again and again.
            for action in lessons:
                taught.update(snapshot, action, (9., -9.))
                break
            return score(features, path)

        quiet, busy = (SuccessorPlanner(predictor, adapter=adapter) for adapter in (still, taught))
        first = quiet.plan((.25, -.5), range(40), score, horizon=3)
        self.assertEqual(busy.plan((.25, -.5), range(40), teaching, horizon=3), first)
        self.assertEqual(len(taught.state_dict()["factors"]), 40)
        self.assertNotEqual(busy.plan((.25, -.5), range(40), score, horizon=3), first)

    @staticmethod
    def without_low_parts(whole: bytes) -> bytes:
        """A correction's checkpoint as files were before its heads had low parts."""
        fixed = Struct("<8Q").unpack_from(whole, 8)
        _, selected, groups, actions, features, room, _, _ = fixed
        counts = 8 + selected + (1 if groups else actions) + room
        design = (selected + 1) * max(groups, 1)
        ahead = 2 + actions * groups + selected + 1 + groups * features + design
        factor, block = design * (design + 1) // 2, design * features
        first = 8 + 8 * (counts + ahead)
        kept = [whole[8:first]]
        for head in range(first, len(whole) - 32, 8 * (2 * factor + 3 * block)):
            kept += (whole[head + 8 * begin:head + 8 * end] for begin, end in (
                (0, factor), (2 * factor, 2 * factor + block), (2 * factor + 2 * block, 2 * factor + 3 * block)))
        body = b"ELCORRE1" + b"".join(kept)
        return body + sha256(body).digest()

    def test_composed_readout_cancellation_and_bounds(self) -> None:
        predictor = SuccessorPredictor(1, 1, (1,), 2, 1, action_descriptors=((1, 1), (1, 1)), **TIMING)
        adapter = SuccessorAdapter(predictor)
        snapshot = adapter.capture()._replace(rates=(1e20, 1., -1e20))
        self.assertEqual(tuple(row.features for row in adapter.predict(snapshot)), ((1.,), (1.,)))
        for actions in ([2], [2**64 - 1], [-1]):
            with self.assertRaises(ValueError):
                adapter.predict(snapshot, actions=actions)

    def test_streaming_mean_and_variance_match_dense_ridge(self) -> None:
        predictor = SuccessorPredictor(1, 2, (2,), 3, 2, seed=38, action_descriptors=((0,), (1,), (-1,)), **TIMING)
        adapter = SuccessorAdapter(predictor, prior_precision=0.7, observation_variance=0.2, hidden_indices=(1,))
        generator = Random(92)
        width, samples = 4, []

        def design(snapshot: SuccessorSnapshot, action: int) -> tuple[float, ...]:
            point = (1.0, snapshot.hidden[1])
            return (*point, *((0, 1, -1)[action] * value for value in point))

        for step in range(21):
            action = step % 3
            predictor.observe([(generator.uniform(-1, 1), generator.uniform(-1, 1))])
            snapshot = adapter.capture()
            first, = predictor.predict(snapshot.hidden, actions=(action,))
            target = (generator.uniform(-1, 1), generator.uniform(-1, 1))
            adapter.update(snapshot, action, target)
            samples.append((design(snapshot, action), tuple(actual - expected for actual, expected in zip(target, first))))

        information = [[0.7 * (row == column) + sum(point[row] * point[column] / 0.2 for point, _ in samples)
                        for column in range(width)] for row in range(width)]
        for action in range(3):
            point = design(snapshot, action)
            prior, = predictor.predict(snapshot.hidden, actions=(action,))
            forecast, = adapter.predict(snapshot, actions=(action,))
            self.assertAlmostEqual(forecast.variance, dot(point, solve(information, point)), places=10)
            for feature, actual in enumerate(forecast.features):
                right = [sum(sample[row] * residual[feature] / 0.2 for sample, residual in samples)
                         for row in range(width)]
                self.assertAlmostEqual(actual, prior[feature] + dot(point, solve(information, right)), places=6)

    def test_context_round_trip_and_action_groups_leave_base_untouched(self) -> None:
        predictor = SuccessorPredictor(1, 1, (3,), 2, 1, **TIMING)
        adapter = SuccessorAdapter(predictor, hidden_indices=())
        predictor.observe([(0.25,)])
        snapshot = adapter.capture()
        base = predictor.network.state_dict()
        before = adapter.predict(snapshot)
        adapter.update(snapshot, 0, (4.0,))
        saved = json.loads(json.dumps(adapter.state_dict()))
        learned = adapter.predict(snapshot)
        self.assertEqual(adapter.uncertainty(snapshot), tuple(forecast.variance for forecast in learned))
        self.assertLess(learned[0].variance, before[0].variance)
        self.assertEqual(learned[1], before[1])
        self.assertEqual(predictor.network.state_dict(), base)

        copy = SuccessorAdapter(predictor.with_batch(1), hidden_indices=())
        copy.load_state_dict(saved)
        self.assertEqual(copy.predict(snapshot), learned)
        copy.update(snapshot, 1, (-2.0,))
        self.assertEqual(adapter.predict(snapshot), learned)

        before_restore = copy.predict(snapshot)
        invalid = copy.state_dict()
        invalid["factors"] += ((0, (0.0,), (0.0,)),)
        with self.assertRaises(ValueError):
            copy.load_state_dict(invalid)
        self.assertEqual(copy.predict(snapshot), before_restore)
        with self.assertRaises(ValueError):
            SuccessorAdapter(predictor, hidden_indices=(), prior_precision=2).load_state_dict(saved)
        another = SuccessorPredictor(1, 1, (3,), 2, 1, seed=42, **TIMING)
        with self.assertRaises(ValueError):
            SuccessorAdapter(another, hidden_indices=()).load_state_dict(saved)

    def test_planner_consumes_a_stable_composed_menu_in_request_order(self) -> None:
        predictor = SuccessorPredictor(1, 2, (3,), 3, 2, seed=38, action_descriptors=((1.,), (-1.,), (0.,)), **TIMING)
        predictor.observe([(.25, -.5)])
        adapter = SuccessorAdapter(predictor)
        snapshot = adapter.capture()
        adapter.update(snapshot, 0, (1., -1.))
        planner = SuccessorPlanner(predictor, adapter=adapter)
        actions = (2, 0, 1)
        expected = adapter.predict(snapshot, actions=actions, uncertainty=False)
        seen = []

        def score(features: tuple[float, ...], path: tuple[int, ...]) -> float:
            seen.append((path[0], features))
            adapter.predict_packed(snapshot, actions=(1, 2))
            return float(path[0])

        plan = planner.plan((.25, -.5), actions, score, horizon=1)
        self.assertEqual(seen, [(action, row.features) for action, row in zip(actions, expected)])
        self.assertEqual(plan.predictions, (expected[0].features,))

    def test_planning_uses_imagined_hidden_activity_for_its_adapted_forecasts(self) -> None:
        predictor = SuccessorPredictor(1, 1, (1,), 1, 1, **TIMING)
        hidden, output = predictor.network.layers
        hidden.weights[0], hidden.bias[0] = 1.0, 0.0
        output.weights[0], output.bias[0] = 0.0, 0.0
        adapter = SuccessorAdapter(predictor, prior_precision=0.01)
        for value in (-1.0, 1.0):
            predictor.observe([(value,)])
            snapshot = adapter.capture()
            adapter.update(snapshot, 0, (1.0 + snapshot.hidden[0],))
        predictor.observe([(0.0,)])
        seen = predictor.network.state_dict()
        planner = SuccessorPlanner(predictor, adapter=adapter)
        for search in ("beam", "graph"):
            options = {} if search == "beam" else {"state_key": lambda observation: round(observation[0], 2)}
            tested = planner if search == "beam" else SuccessorPlanner(predictor, adapter=adapter, **options)
            plan = tested.plan((0.0,), (0,), lambda features, path: features[0], horizon=2,
                               terminal=lambda features, path: len(path) == 2, search=search)
            self.assertAlmostEqual(plan.predictions[0][0], 1.0, places=3)
            self.assertGreater(plan.predictions[1][0], 1.7)
            self.assertEqual(predictor.network.state_dict(), seen)


if __name__ == "__main__":
    unittest.main()
