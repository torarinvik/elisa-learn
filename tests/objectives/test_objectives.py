"""Objectives and the signals they send."""

from __future__ import annotations

from array import array
from copy import deepcopy
from math import exp, isnan, log
from pickle import dumps, loads
from random import Random
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import DenseGLE, MultilayerGLE
from elisa_learn.objectives import (
    ChoiceLikelihood, Consequences, CosineContrast, Decorrelation, DistanceContrast, Invariance, LocalObjective,
    MixtureLikelihood, NormalLikelihood, Objectives, QuantileError, Recognition, Sparsity, SquaredError, TripletContrast, VarianceFloor,
    YesNoLikelihood, teach)

if TYPE_CHECKING:
    from collections.abc import Callable

    from elisa_learn._types import Dynamics

TIMING: Dynamics = {"dt": 0.1, "tau_m": 0.1, "tau_r": 0.1}


def noise(count: int, seed: int = 1, scale: float = 1.0) -> array[float]:
    generator = Random(seed)
    return array("f", (generator.gauss(0, scale) for _ in range(count)))


def shaped(values: array[float], *shape: int) -> memoryview[float]:
    return memoryview(values).cast("B").cast("f", shape)


class SlopeTests(unittest.TestCase):
    STEPS, BATCH = 2, 6

    def check(self, objective: Callable[..., Any], width: int, *, per: float = 1, nudge: float = 1e-2, places: int = 2,
              seed: int = 1, **inputs: Any) -> None:
        """The signals against how the loss changes as each rate moves. `per` rates make one row of the mean."""
        rates = noise(self.STEPS * self.BATCH * width, seed)
        signals = array("f", bytes(4 * len(rates)))

        def loss(values: array[float], into: array[float] | None = None) -> float:
            into = array("f", bytes(4 * len(values))) if into is None else into
            return objective().add(shaped(values, self.STEPS, self.BATCH, width), into, **inputs)

        loss(rates, signals)
        rows = self.STEPS * self.BATCH / per
        found = False
        for position in range(len(rates)):
            before = rates[position]
            rates[position] = before + nudge
            up = loss(rates)
            rates[position] = before - nudge
            down = loss(rates)
            rates[position] = before
            slope = -(up - down) / (2 * nudge) * rows
            self.assertAlmostEqual(signals[position], slope, places=places, msg=f"rate {position}")
            found = found or abs(slope) > 0.05
        self.assertTrue(found, "every slope was flat")

    def rows(self, width: int, seed: int = 7, **options: Any) -> array[float]:
        return noise(self.STEPS * self.BATCH * width, seed, **options)

    def test_squared_error_weighs_features_and_skips_missing_targets(self) -> None:
        targets = self.rows(3)
        targets[4] = float("nan")
        self.check(lambda: SquaredError(), 3, targets=targets)
        self.check(lambda: SquaredError(precision=[2.0, 0.5, 0.0]), 3, targets=targets)
        self.check(lambda: SquaredError(), 3, targets=targets, precision=array("f", map(abs, self.rows(3, 5))))

    def test_quantiles_aim_at_how_targets_are_spread_out(self) -> None:
        targets = self.rows(2)
        targets[1] = float("nan")
        self.check(lambda: QuantileError(3, knee=0.4), 6, targets=targets)
        with self.assertRaisesRegex(ValueError, "sizes"):
            QuantileError(4).add(shaped(noise(6), 1, 6), noise(6), targets=noise(2))

    def test_normal_likelihood_knows_its_uncertainty(self) -> None:
        targets = self.rows(2)
        targets[1] = float("nan")
        self.check(lambda: NormalLikelihood(floor=0.05), 4, targets=targets)
        rates = array("f", [0.5, 0.2])
        loss = NormalLikelihood(floor=0.1).add(shaped(rates, 1, 2), array("f", [0, 0]), targets=array("f", [1.0]))
        variance = 0.1 + log(1 + exp(0.2))
        self.assertAlmostEqual(loss, 0.5 * (0.25 / variance + log(variance) + log(2 * 3.141592653589793)), places=5)

    def test_even_weights_undo_the_pull_of_large_variances(self) -> None:
        for even in (0.0, 1.0):
            signals = []
            for spread in (-3.0, 3.0):
                row = array("f", [0.0, 0.0])
                NormalLikelihood(floor=0.01, even=even).add(shaped(array("f", [0.0, spread]), 1, 2), row,
                                                            targets=array("f", [1.0]))
                signals.append(row[0])
            self.assertAlmostEqual(signals[0] / signals[1], 1.0 if even else signals[0] / signals[1], places=4)

    def test_mixture_likelihood_allows_several_outcomes(self) -> None:
        self.check(lambda: MixtureLikelihood(3, floor=0.05), 3 * 5, targets=self.rows(2))
        guess = MixtureLikelihood(2, floor=0.1)
        self.assertEqual(guess.outputs(2), 10)
        best, other = guess.read(array("f", [0.0, 2.0, 1, 2, 3, 4, 0, 0, 0, 0]))
        self.assertEqual(best[1], (3.0, 4.0))
        self.assertAlmostEqual(best[0] + other[0], 1.0, places=6)

    def test_choices_may_have_several_right_answers(self) -> None:
        answers = array("f", [float(value > 0.3) for value in self.rows(4)])
        self.check(lambda: ChoiceLikelihood(any_right=True), 4, answers=answers,
                   per=self.STEPS * self.BATCH / sum(any(answers[r * 4:r * 4 + 4]) for r in range(12)) )
        shares = array("f", map(abs, self.rows(4)))
        self.check(lambda: ChoiceLikelihood(), 4, answers=shares)

    def test_any_right_answer_is_enough(self) -> None:
        """Half sure of each of two right answers is as good as certain of one."""
        for scores in ([9.0, 9.0, -9.0], [9.0, -9.0, -9.0]):
            loss = ChoiceLikelihood(any_right=True).add(shaped(array("f", scores), 1, 3), array("f", [0] * 3),
                                                        answers=array("f", [1.0, 1.0, 0.0]))
            self.assertAlmostEqual(loss, 0.0, places=5)

    def test_yes_or_no(self) -> None:
        self.check(lambda: YesNoLikelihood(), 3, targets=array("f", [float(v > 0) for v in self.rows(3)]))

    def test_representation_objectives(self) -> None:
        self.check(lambda: VarianceFloor(floor=1.5), 3)
        self.check(lambda: Decorrelation(), 4)
        self.check(lambda: Decorrelation(group=2, seed=3), 5)
        # A partial last group still has a nonzero covariance after reusing the larger workspace.
        self.check(lambda: Decorrelation(group=4, seed=19), 11)
        self.check(lambda: Sparsity(), 3, nudge=1e-3)

    def test_paired_objectives(self) -> None:
        alike = array("f", [1.0, 0.0, 1.0])
        self.check(lambda: Invariance(), 3, per=2)
        self.check(lambda: DistanceContrast(margin=3.0), 3, per=2, alike=alike)
        self.check(lambda: CosineContrast(margin=-0.9), 3, per=2, alike=alike)
        self.check(lambda: TripletContrast(margin=2.0), 3, per=3)
        self.check(lambda: Recognition(temperature=0.5), 3, per=2)

    def test_consequences_decide_how_far_apart_things_are(self) -> None:
        self.check(lambda: Consequences(gamma=0.8, seed=2), 3, nudge=1e-3, following=self.rows(3),
                   rewards=noise(self.STEPS * self.BATCH, 4))

    def test_buffers_that_do_not_fit_are_refused(self) -> None:
        rates, signals = shaped(noise(12), 2, 2, 3), array("f", bytes(48))
        inputs: dict[str, Any]
        for objective, inputs, message in ((SquaredError(), dict(targets=noise(4)), "sizes"),
                                           (SquaredError(), {}, "targets"),
                                           (TripletContrast(), {}, "3 equal parts"),
                                           (NormalLikelihood(), dict(targets=noise(6)), "sizes")):
            with self.assertRaisesRegex(ValueError, message):
                objective.add(rates, signals, **inputs)
        with self.assertRaises(ValueError):
            VarianceFloor(floor=0.0)
        with self.assertRaises(TypeError):
            Objectives(variance="floor")


class CollectionTests(unittest.TestCase):
    def test_one_call_matches_individual_contributions_in_order(self) -> None:
        from unittest.mock import patch
        from elisa_learn import _cpu

        def members() -> dict[str, Any]:
            return dict(paired=Invariance(25), quiet=Sparsity(0.5), error=SquaredError(0),
                        spread=VarianceFloor(0.4), independent=Decorrelation(0.7, group=2, seed=9),
                        again=Invariance(0.2), quieter=Sparsity(0.1),
                        near=TripletContrast(0.3), match=Recognition(0.5, temperature=0.25),
                        closer=TripletContrast(0.7, margin=0.25), sharp=Recognition(0.1))

        rates = shaped(noise(192), 2, 6, 16)
        batch = Objectives(**members())
        reference = members()
        for weight in (0.0, 1.2, 0.0):
            batch["error"].weight = reference["error"].weight = weight
            inputs = {"targets": noise(192, 7)} if weight else {}
            actual = noise(192, 3)
            expected = actual[:]
            losses, sizes = {}, {}
            total = 0.0
            for name, member in reference.items():
                contribution = array("f", [0.0]) * len(actual)
                loss = member.add(rates, contribution, **inputs) if member.weight else 0.0
                losses[name] = loss
                sizes[name] = _cpu.add_signals(expected, contribution)
                total += member.weight * loss
            with patch.object(_cpu, "add_objectives", wraps=_cpu.add_objectives) as native:
                self.assertEqual(batch.add(rates, actual, **inputs), total)
                native.assert_called_once()
            self.assertEqual(actual, expected)
            self.assertEqual(list(batch.losses.items()), list(losses.items()))
            self.assertEqual(batch.sizes, sizes)

    def test_marked_contrast_shares_marks_or_reads_one_row_per_step(self) -> None:
        from unittest.mock import patch
        from elisa_learn import _cpu

        rates = shaped(noise(72), 3, 6, 4)
        members: dict[str, Any] = dict(distance=DistanceContrast(0.4), angle=CosineContrast(0.8, margin=0.2),
                       another=DistanceContrast(0.3, margin=0.5), quiet=Sparsity())
        batch = Objectives(**members)
        for marks in (array("f", [1, 0, 1]), array("f", [1, 0, 1, 0, 1, 0, 1, 1, 0])):
            actual = noise(72, 2)
            expected = actual[:]
            losses, sizes = {}, {}
            total = 0.0
            for name, member in members.items():
                part = array("f", [0.0]) * 72
                losses[name] = member.add(rates, part, alike=marks)
                sizes[name] = _cpu.add_signals(expected, part)
                total += member.weight * losses[name]
            with patch.object(_cpu, "add_objectives", wraps=_cpu.add_objectives) as native:
                self.assertEqual(batch.add(rates, actual, alike=marks), total)
                native.assert_called_once()
            self.assertEqual(actual, expected)
            self.assertEqual(batch.losses, losses)
            self.assertEqual(batch.sizes, sizes)
        with self.assertRaisesRegex(ValueError, "needs alike"):
            batch.add(rates, noise(72))
        with self.assertRaisesRegex(ValueError, "cannot read buffers"):
            batch.add(rates, noise(72), alike=array("f", [1, 0]))
        for name in ("angle", "distance", "another"):
            batch[name].weight = 0
        batch.add(rates, noise(72))

    def test_contrast_partition_depends_on_active_members(self) -> None:
        batch = Objectives(match=Recognition(), near=TripletContrast(0))
        batch.add(shaped(noise(24), 2, 4, 3), noise(24))
        batch["near"].weight = 0.5
        with self.assertRaisesRegex(ValueError, "TripletContrast.*3 equal parts"):
            batch.add(shaped(noise(24), 2, 4, 3), noise(24))
        batch["match"].weight = 0
        batch.add(shaped(noise(24), 2, 3, 4), noise(24))
        self.assertEqual(batch.losses["match"], 0.0)

    def test_repeated_pairs_validate_only_active_members(self) -> None:
        batch = Objectives(first=Invariance(), second=Invariance(0), quiet=Sparsity())
        rates = shaped(noise(12), 3, 4)
        signals = array("f", [0.0]) * 12
        with self.assertRaisesRegex(ValueError, "2 equal parts"):
            batch.add(rates, signals)
        batch["first"].weight = 0
        batch.add(rates, signals)
        self.assertEqual(batch.losses["first"], 0.0)
        self.assertEqual(batch.sizes["second"], 0.0)

    def test_independent_configurations_keep_their_own_parameters(self) -> None:
        batch = Objectives(low=VarianceFloor(floor=0.1), high=VarianceFloor(floor=2))
        batch.add(shaped(noise(12), 3, 4), noise(12))
        self.assertLess(batch.losses["low"], batch.losses["high"])

    def test_invalid_last_option_preserves_quantile_outputs(self) -> None:
        from elisa_learn import _cpu

        values = array("f", [1, 2, 3, 4])
        taken = array("I", [0, 1])
        rewards = array("f", [5, 6])
        gains = dict(rewards=rewards, ended=array("I"), elapsed=array("f"), gamma=0.5)
        outputs = array("f", [7, 8, 9, 10])
        before = outputs[:]
        self.assertFalse(_cpu.look_ahead(values, taken, gains, outputs))
        self.assertEqual(outputs, before)
        self.assertTrue(isnan(_cpu.teach_quantiles(values, taken, 2, rewards, 1.0, 1.0, outputs)))
        self.assertEqual(outputs, before)
        self.assertTrue(isnan(_cpu.teach_quantiles(values, array("I", [0, 0]), 2, array("f"), 1.0, 1.0, outputs)))
        self.assertEqual(outputs, before)

    def test_quantiles_match_single_option_lessons(self) -> None:
        from elisa_learn import _cpu

        rates = noise(144)
        targets = noise(36, 7)
        targets[5] = float("nan")
        expected = noise(144, 2)
        actual = expected[:]
        batch = Objectives(a=QuantileError(4, knee=0.2), b=QuantileError(4, 0.7, knee=1.2))
        losses, sizes = {}, {}
        total = 0.0
        for name in batch:
            member = batch[name]
            signals = array("f", [0.0]) * len(actual)
            losses[name] = 3 * _cpu.teach_quantiles(rates, array("I", [0]) * len(targets), 4, targets,
                                                    member.knee, member.weight, signals)
            sizes[name] = _cpu.add_signals(expected, signals)
            total += member.weight * losses[name]
        self.assertEqual(batch.add(shaped(rates, 3, 4, 12), actual, targets=targets), total)
        self.assertEqual(actual, expected)
        self.assertEqual(batch.losses, losses)
        self.assertEqual(batch.sizes, sizes)

    def test_likelihood_batches_match_individual_kernels(self) -> None:
        from elisa_learn import _cpu

        answers = array("f", [1, 0, 0, 1, 0, 0]) * 4
        cases = [
            (dict(a=NormalLikelihood(0.7), b=NormalLikelihood(0.4, floor=0.5, even=0.8)),
             dict(targets=noise(12, 7))),
            (dict(a=MixtureLikelihood(2), b=MixtureLikelihood(2, 0.3, floor=0.2)),
             dict(targets=noise(4, 7))),
            (dict(a=ChoiceLikelihood(), b=YesNoLikelihood(0.3), c=ChoiceLikelihood(0.6, any_right=True)),
             dict(answers=answers, targets=answers)),
        ]
        rates = shaped(noise(24), 4, 6)
        inputs: dict[str, Any]
        members: dict[str, Any]
        for members, inputs in cases:
            with self.subTest(members=members):
                batch = Objectives(**members)
                expected = noise(24, 3)
                actual = expected[:]
                total = 0.0
                losses, sizes = {}, {}
                for name, member in members.items():
                    contribution = array("f", [0.0]) * 24
                    losses[name] = member.add(rates, contribution, **inputs)
                    sizes[name] = _cpu.add_signals(expected, contribution)
                    total += member.weight * losses[name]
                self.assertEqual(batch.add(rates, actual, **inputs), total)
                self.assertEqual(actual, expected)
                self.assertEqual(batch.losses, losses)
                self.assertEqual(batch.sizes, sizes)

    def test_a_disabled_member_of_the_callers_own_is_not_asked(self) -> None:
        from unittest.mock import patch
        from elisa_learn import _cpu

        class Custom(SquaredError):
            def add(self, rates: memoryview[float], signals: array[float], **inputs: object) -> float:
                signals[0] += self.weight
                return 3.0

        batch = Objectives(first=Sparsity(), custom=Custom(0), last=Sparsity(0.5))
        rates = shaped(noise(12), 3, 4)
        with patch.object(_cpu, "add_objectives", wraps=_cpu.add_objectives) as native:
            expected = noise(12)
            total = batch.add(rates, expected)
            native.assert_called_once()
            self.assertEqual(tuple(batch.losses), tuple(batch))
            self.assertEqual(tuple(batch.sizes), tuple(batch))
            batch["custom"].weight = 2.0
            self.assertAlmostEqual(batch.add(rates, noise(12)), total + 6.0)
            self.assertEqual(batch.losses["custom"], 3.0)
            batch["custom"].weight = 0
            actual = noise(12)
            self.assertEqual(batch.add(rates, actual), total)
            self.assertEqual(native.call_count, 3)
            self.assertEqual(actual, expected)
            self.assertEqual(batch.losses["custom"], 0.0)
            self.assertEqual(batch.sizes["custom"], 0.0)

    def test_partial_custom_signals_start_clean_across_members_and_calls(self) -> None:
        class Partial(SquaredError):
            def add(self, rates: memoryview[float], signals: array[float], *, offset: int) -> float:
                signals[offset] += self.weight
                return 1.0

        batch = Objectives(first=Partial(), second=Partial(0.5), disabled=SquaredError(0))
        for width in (4, 4, 8):
            signals = array("f", [1.0]) * width
            rates = shaped(noise(width), 1, width)
            self.assertEqual(batch.add(rates, signals, offset=width - 1), 1.5)
            self.assertEqual(list(signals), [1.0] * (width - 1) + [2.5])
            self.assertEqual(batch.losses, dict(first=1.0, second=1.0, disabled=0.0))

    def test_batch_refreshes_parameters_and_skips_missing_inputs(self) -> None:
        batch = Objectives(a=NormalLikelihood(0), b=ChoiceLikelihood(0), c=VarianceFloor(floor=0.1))
        rates = shaped(noise(24), 4, 6)
        first = batch.add(rates, noise(24))
        batch["c"].floor = 2.0
        self.assertGreater(batch.add(rates, noise(24)), first)
        batch["a"].weight = 1
        with self.assertRaisesRegex(ValueError, "needs targets"):
            batch.add(rates, noise(24))
        with self.assertRaisesRegex(ValueError, "NormalLikelihood"):
            batch.add(rates, noise(24), targets=noise(3))

    def test_groups_are_drawn_anew_alone_and_together(self) -> None:
        for seed in (0, -19, 2**97 + 3, "stream"):
            alone, member = Decorrelation(group=3, seed=seed), Decorrelation(group=3, seed=seed)
            batch = Objectives(member=member)
            losses = []
            for width in (8, 3, 17, 1025, 16, 16):
                rates = shaped(noise(4 * width), 4, width)
                actual, expected = array("f", bytes(16 * width)), array("f", bytes(16 * width))
                losses.append(alone.add(rates, expected))
                self.assertEqual(batch.add(rates, actual), losses[-1])
                self.assertEqual(actual, expected)
            # The same rates in other groups.
            self.assertNotEqual(losses[-1], losses[-2])

    def test_random_groups_compare_every_pair_as_often(self) -> None:
        """On average a group of g out of n neurons shares (g - 1) of the n - 1 that each one has to differ from."""
        rates, signals = shaped(noise(48), 8, 6), array("f", bytes(192))
        whole = Decorrelation().add(rates, signals)
        for group in (2, 3):
            member = Decorrelation(group=group, seed=11)
            mean = sum(member.add(rates, signals) for _ in range(6000)) / 6000
            self.assertAlmostEqual(mean / whole, (group - 1) / 5, delta=0.02)

    def test_random_pairs_of_consequences_are_as_likely_as_each_other(self) -> None:
        """Two of four rows are alike, so that pairs a distance of 1, 2 or 3 apart tell which one was drawn."""
        rates, following = shaped(array("f", [0, 1, 3, 7]), 4, 1), array("f", bytes(16))
        rewards, member = array("f", [0, 0, 0, 0]), Consequences(gamma=0.0, seed=4)
        found: dict[float, int] = {}
        for _ in range(6000):
            loss = member.add(rates, array("f", bytes(16)), following=following, rewards=rewards)
            found[loss] = found.get(loss, 0) + 1
        # Rows 1 and 3 apart make the same pairs.
        self.assertEqual(len(found), 2)
        self.assertAlmostEqual(min(found.values()) / 6000, 1 / 3, delta=0.03)

    def test_draws_follow_active_terms(self) -> None:
        first, second = Decorrelation(0, group=2, seed=13), Decorrelation(group=8, seed=17)
        batch = Objectives(first=first, second=second)
        rates = shaped(noise(32), 4, 8)
        for weight, group, turns in ((0, 8, (0, 0)), (1, 8, (1, 0)), (0, 4, (1, 1))):
            first.weight, second.group = weight, group
            batch.add(rates, noise(32))
            self.assertEqual((first._draw[1], second._draw[1]), turns)

    def test_copies_go_on_by_themselves(self) -> None:
        batch = Objectives(apart=Decorrelation(group=2, seed=3), near=LocalObjective(8, spread=1.0, decorrelate=0.5))
        rates = shaped(noise(32), 4, 8)
        batch.add(rates, noise(32))
        for other in (deepcopy(batch), loads(dumps(batch))):
            again = deepcopy(batch)
            self.assertEqual(other.add(rates, noise(32)), again.add(rates, noise(32)))
            self.assertEqual(other["near"]._local, again["near"]._local)
        # What the copies learned stays with them.
        self.assertNotEqual(batch["near"]._local, other["near"]._local)
        self.assertEqual(batch["apart"]._draw[1], 1)

    def test_own_objectives_raise_through_the_library(self) -> None:
        class Broken(Sparsity):
            def add(self, rates: memoryview[float], signals: array[float], **inputs: object) -> float:
                raise KeyError("mine")

        batch = Objectives(quiet=Sparsity(), broken=Broken())
        with self.assertRaisesRegex(KeyError, "mine"):
            batch.add(shaped(noise(12), 3, 4), noise(12))
        batch["broken"].weight = 0
        batch.add(shaped(noise(12), 3, 4), noise(12))

    def test_refused_blocks_change_nothing(self) -> None:
        batch = Objectives(quiet=Sparsity(), error=SquaredError(), apart=Decorrelation(group=2))
        signals = noise(24)
        with self.assertRaisesRegex(ValueError, "SquaredError"):
            batch.add(shaped(noise(24), 4, 6), signals, targets=noise(5))
        self.assertEqual(signals, noise(24))
        self.assertEqual(batch["apart"]._draw[1], 0)

    def test_repeated_buffers_and_shuffles_match_individual_objectives(self) -> None:
        from unittest.mock import patch
        from elisa_learn import _cpu

        def members() -> dict[str, Any]:
            return dict(a=SquaredError(0.25, precision=noise(8, 6)), b=Decorrelation(group=3, seed=3),
                        c=Sparsity(0.3), d=SquaredError(0.75), e=Decorrelation(0.4, group=2, seed=4))

        batch = Objectives(**members())
        reference = members()
        for step, enabled in enumerate((True, False, True, True)):
            rates = shaped(noise(64, step), 2, 4, 8)
            inputs: dict[str, Any] = dict(targets=noise(64, 12))
            if step == 2:
                inputs["precision"] = noise(64, 9)
            for group in (reference, batch):
                group["a"].weight = 0.25 if enabled else 0
                group["a"].precision = noise(8 if enabled else 3, step)
                group["b"].weight = 1.0 if enabled else 0
            actual = noise(64, 13)
            expected = actual[:]
            losses, sizes, total = {}, {}, 0.0
            for name, member in reference.items():
                part = array("f", [0.0]) * 64
                loss = member.add(rates, part, **inputs) if member.weight else 0.0
                total += member.weight * loss
                losses[name] = loss
                sizes[name] = _cpu.add_signals(expected, part)
            with patch.object(_cpu, "add_objectives", wraps=_cpu.add_objectives) as native:
                self.assertEqual(batch.add(rates, actual, **inputs), total)
                native.assert_called_once()
            self.assertEqual(actual, expected)
            self.assertEqual(list(batch.losses.items()), list(losses.items()))
            self.assertEqual(batch.sizes, sizes)

    def test_reused_descriptors_release_precision_even_if_binding_fails(self) -> None:
        batch = Objectives(first=SquaredError(), second=SquaredError())
        rates = shaped(noise(16), 4, 4)
        for failing in (False, True, False):
            precision = array("f", [1.0]) * 4
            # Flattening creates another view. Releasing the original only lets
            # the owner resize if the descriptor released the flattened one too.
            with memoryview(precision).cast("B").cast("f", (2, 2)) as matrix:
                batch["first"].precision = matrix
                batch["second"].precision = array("d", [1.0]) if failing else None
                if failing:
                    with self.assertRaisesRegex(TypeError, "precision expects FP32"):
                        batch.add(rates, noise(16), targets=noise(16))
                else:
                    batch.add(rates, noise(16), targets=noise(16))
            precision.append(1.0)

    def test_repeated_precision_rejects_wrong_size_only_when_enabled(self) -> None:
        batch = Objectives(first=SquaredError(0), second=SquaredError(0, precision=noise(3)), active=Sparsity())
        rates = shaped(noise(16), 4, 4)
        batch.add(rates, noise(16))
        batch["second"].weight = 1
        with self.assertRaisesRegex(ValueError, "SquaredError"):
            batch.add(rates, noise(16), targets=noise(16))

    def test_objectives_add_up_and_are_measured_alone(self) -> None:
        rates, targets = noise(24), noise(24, 5)
        both = Objectives(error=SquaredError(2.0), quiet=Sparsity(0.5))
        total = array("f", bytes(96))
        loss = both.add(shaped(rates, 2, 4, 3), total, targets=targets)
        self.assertAlmostEqual(loss, 2.0 * both.losses["error"] + 0.5 * both.losses["quiet"], places=6)
        both["quiet"].weight = 0.0
        alone = array("f", bytes(96))
        both.add(shaped(rates, 2, 4, 3), alone, targets=targets)
        expected = array("f", bytes(96))
        SquaredError(2.0).add(shaped(rates, 2, 4, 3), expected, targets=targets)
        self.assertEqual(alone, expected)
        self.assertEqual(both.sizes["quiet"], 0.0)
        self.assertAlmostEqual(both.sizes["error"], (sum(v * v for v in alone) / 24) ** 0.5, places=5)
        self.assertNotEqual(total, alone)

    def test_every_way_of_learning_follows_the_objectives(self) -> None:
        for method in ("reverse", "traces", "forward", "dynamics"):
            with self.subTest(method=method):
                model = MultilayerGLE([DenseGLE.initialized(4, 3, 8, activation="tanh", seed=1),
                                       DenseGLE.initialized(4, 8, 2, seed=2)])
                inputs, targets = shaped(noise(5 * 4 * 3), 5, 4, 3), noise(5 * 4 * 2, 3)
                objectives = Objectives(error=SquaredError())
                losses = [teach(model, inputs, objectives, eta=0.02, method=method, targets=targets, **TIMING)
                          for _ in range(120)]
                self.assertLess(losses[-1], 0.7 * losses[0])
                self.assertEqual(model._steps, 120 * 5)
        with self.assertRaisesRegex(ValueError, "method"):
            teach(model, inputs, objectives, eta=0.1, method="backward", targets=targets, **TIMING)


if __name__ == "__main__":
    unittest.main()
