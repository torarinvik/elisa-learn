"""Networks of experts: what runs, what learns, and what it costs."""

from __future__ import annotations

from array import array
from math import isnan
from random import Random
from typing import TYPE_CHECKING, Any
import unittest
from unittest.mock import patch

from elisa_learn import MultilayerGLE, RowTrainer, _cpu
from elisa_learn.experts import ExpertNetwork

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from elisa_learn._types import Floats

ROWS, INPUTS, OUTPUTS = 12, 3, 2


def network(*widths: int, batch: int = 4, seed: int = 0, **options: Any) -> MultilayerGLE:
    return MultilayerGLE.from_widths(batch, widths, seed=seed, **options)


def noise(count: int, seed: int = 1) -> array[float]:
    generator = Random(seed)
    return array("f", (generator.gauss(0, 1) for _ in range(count)))


def team(keep: int = 2, count: int = 3, seed: int = 5, **options: Any) -> ExpertNetwork:
    return ExpertNetwork([network(INPUTS, 4, OUTPUTS, seed=seed + place) for place in range(count)],
                         network(INPUTS, 5, count, seed=seed + 50), keep=keep, **options)


def every_network(experts: ExpertNetwork) -> Iterator[MultilayerGLE]:
    """The networks in an ExpertNetwork and those in it."""
    for expert in (*experts.experts, experts.router):
        yield from every_network(expert) if isinstance(expert, ExpertNetwork) else (expert.network,)


def parameters(experts: ExpertNetwork) -> list[Floats]:
    return [buffer for model in every_network(experts) for layer in model.layers
            for buffer in (layer.weights, layer.bias)]


class NativeRejectionTests(unittest.TestCase):
    def nested(self) -> ExpertNetwork:
        return ExpertNetwork([team(), network(INPUTS, OUTPUTS)], network(INPUTS, 2), keep=2)

    def test_rejected_route_cannot_reuse_an_earlier_forward(self) -> None:
        inputs, nothing = noise(ROWS * INPUTS), {"active": 0, "nested": 0, "rates": 0}
        for experts, operation, answer in ((team(), "route_experts", nothing), (team(), "answer_experts", False),
                                           (self.nested(), "mix_answers", False)):
            with self.subTest(operation=operation):
                experts.rows(inputs)
                with patch.object(_cpu, operation, return_value=answer), self.assertRaises(ValueError):
                    experts.rows(inputs)
                with self.assertRaisesRegex(RuntimeError, "forward"):
                    experts.backward()

    def test_backward_reports_rejected_native_credit(self) -> None:
        for experts, operation in ((team(), "teach_experts"), (team(), "add_scaled"), (self.nested(), "credit_answers"),
                                   (self.nested(), "reverse_experts"), (self.nested(), "settle_experts")):
            with self.subTest(operation=operation):
                experts.rows(noise(ROWS * INPUTS))
                with patch.object(_cpu, operation, return_value=False), self.assertRaises(ValueError):
                    experts.backward(noise(ROWS * OUTPUTS), input_signals=True)

    def test_failed_reward_gather_does_not_teach_the_child(self) -> None:
        child = team()
        parent = ExpertNetwork([child, network(INPUTS, OUTPUTS)], network(INPUTS, 2))
        parent.sleep(1)
        parent.rows(noise(ROWS * INPUTS), explore=True)
        parent.backward(noise(ROWS * OUTPUTS))
        with patch.object(_cpu, "gather_rows", return_value=False), patch.object(child, "_reward") as reward:
            with self.assertRaisesRegex(ValueError, "nested rewards"):
                parent.reward(noise(ROWS))
            reward.assert_not_called()


class NestedForwardTests(unittest.TestCase):
    def test_only_gradient_steps_advance_adam_and_consume_the_forward_pass(self) -> None:
        experts = team(optimizer="adam")
        inputs, signals = noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, seed=2)
        experts.rows(inputs)
        models = list(every_network(experts))
        experts.step(.01)
        self.assertTrue(all(model._adam_steps == 0 for model in models))
        experts.backward(signals)
        experts.backward(signals)
        experts.step(.01)
        steps = [model._adam_steps for model in models]
        self.assertEqual(steps, [int(i in experts._ran) for i in range(len(experts.experts))] + [1])
        after = [values[:] for values in parameters(experts)]
        experts.step(.01)
        self.assertEqual(steps, [model._adam_steps for model in models])
        self.assertEqual(after, parameters(experts))
        with self.assertRaisesRegex(RuntimeError, "forward"):
            experts.backward(signals)
        with self.assertRaisesRegex(RuntimeError, "forward"):
            experts.reward(noise(ROWS))

    def test_nested_routes_skip_dense_work_until_a_leaf_receives_credit(self) -> None:
        child = team(optimizer="adam")
        parent = ExpertNetwork([child, network(INPUTS, OUTPUTS)], network(INPUTS, 2), optimizer="adam")
        inputs, signals = noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, 2)
        parent.sleep(1)
        with patch.object(parent, "_selected_bindings", side_effect=AssertionError), \
                patch.object(parent, "_step_experts", side_effect=AssertionError):
            for batches in (1, 2):
                for _ in range(batches):
                    parent.rows(inputs)
                    below = parent.backward(signals, input_signals=True)
                    self.assertTrue(any(below))
                parent.step(.01)
        self.assertEqual(child.router.network._adam_steps, 2)
        self.assertEqual(parent.experts[1].network._adam_steps, 0)

        # The last route has no dense tape, but the accumulated schedule does.
        parent.wake(1)
        parent.sleep(0)
        parent.rows(inputs)
        parent.backward(signals)
        parent.wake(0)
        parent.sleep(1)
        parent.rows(inputs)
        parent.backward(signals)
        parent.step(.01)
        self.assertEqual(parent.experts[1].network._adam_steps, 1)
        self.assertEqual(child.router.network._adam_steps, 3)

    def test_reward_only_steps_follow_the_original_router_across_inference(self) -> None:
        child, idle = team(optimizer="adam"), team(optimizer="adam")
        parent = ExpertNetwork([child, idle], network(INPUTS, 2), optimizer="adam")
        parent.sleep(1)
        parent.rows(noise(ROWS * INPUTS), explore=True)
        parent.reward(noise(ROWS))
        parent.wake(1)
        parent.sleep(0)
        parent.rows(noise(ROWS * INPUTS))
        parent.step(.01)
        self.assertEqual(parent.router.network._adam_steps, 1)
        self.assertEqual(child.router.network._adam_steps, 1)
        self.assertTrue(all(member.network._adam_steps == 0 for member in child.experts))
        self.assertTrue(all(model._adam_steps == 0 for model in every_network(idle)))

    def test_router_and_leaf_credit_on_the_same_child_step_once(self) -> None:
        child = team(optimizer="adam")
        parent = ExpertNetwork([child], network(INPUTS, 1), optimizer="adam")
        inputs = noise(ROWS * INPUTS)
        parent.rows(inputs, explore=True)
        parent.reward(noise(ROWS))
        parent.rows(inputs)
        parent.backward(noise(ROWS * OUTPUTS))
        parent.step(.01)
        self.assertEqual(child.router.network._adam_steps, 1)
        self.assertEqual([member.network._adam_steps for member in child.experts],
                         [int(i in child._ran) for i in range(len(child.experts))])

    def test_independent_child_step_invalidates_parent_tape(self) -> None:
        child = team(optimizer="adam")
        parent = ExpertNetwork([child], network(INPUTS, 1))
        parent.rows(noise(ROWS * INPUTS))
        child.backward(noise(ROWS * OUTPUTS))
        child.step(.01)
        with self.assertRaisesRegex(RuntimeError, "forward"):
            parent.backward()

    def test_reused_grandchild_rejects_training_before_touching_siblings(self) -> None:
        child, sibling = team(), team()
        inner = ExpertNetwork([child], network(INPUTS, 1))
        parent = ExpertNetwork([sibling, inner], network(INPUTS, 2), keep=2)
        inputs = noise(ROWS * INPUTS)
        parent.rows(inputs, explore=True)
        child.rows(noise(len(inputs), seed=9), explore=True)
        with self.assertRaisesRegex(RuntimeError, "forward"):
            parent.backward(noise(ROWS * OUTPUTS))
        with self.assertRaisesRegex(RuntimeError, "forward"):
            parent.reward(noise(ROWS))
        self.assertFalse(sibling._taught)
        self.assertEqual(parent._earned, 0)
        parent.rows(inputs, explore=True)
        parent.backward(noise(ROWS * OUTPUTS))
        parent.backward(noise(ROWS * OUTPUTS))
        parent.reward(noise(ROWS))

    def test_failed_or_replaced_child_invalidates_forward(self) -> None:
        child = team()
        parent = ExpertNetwork([child], network(INPUTS, 1))
        inputs = noise(ROWS * INPUTS)
        parent.rows(inputs)
        with self.assertRaises(ValueError):
            child.rows(noise(INPUTS + 1))
        with self.assertRaisesRegex(RuntimeError, "forward"):
            parent.backward()
        parent.rows(inputs)
        replacement = team()
        replacement.rows(inputs)
        parent.experts[0] = replacement
        with self.assertRaisesRegex(RuntimeError, "forward"):
            parent.backward()

    def test_replacement_never_consumes_another_childs_update(self) -> None:
        inputs = noise(ROWS * INPUTS)
        signals = noise(ROWS * OUTPUTS, seed=3)
        for mode in ("direct", "accumulated", "reward"):
            with self.subTest(mode=mode):
                owner = team(optimizer="adam")
                replacement = team(optimizer="adam")
                parent = ExpertNetwork([owner], network(INPUTS, 1))
                parent.rows(inputs, explore=mode == "reward")
                if mode == "reward":
                    parent.reward(noise(ROWS))
                else:
                    parent.backward(signals)
                if mode == "accumulated":
                    parent.rows(inputs)
                    parent.backward(signals)
                replacement.rows(inputs)
                replacement.backward(signals)
                saved = [buffer[:] for buffer in parameters(replacement)]
                parent.experts[0] = replacement
                if mode != "direct":
                    with self.assertRaisesRegex(RuntimeError, "pending"):
                        parent.rows(inputs)
                parent.step(0.01)
                self.assertEqual(owner.router.network._adam_steps, 1)
                self.assertEqual(saved, parameters(replacement))
                self.assertTrue(all(model._adam_steps == 0 for model in every_network(replacement)))
                replacement.step(0.01)
                self.assertEqual(replacement.router.network._adam_steps, 1)
                parent.rows(inputs)
                parent.backward(signals)
                parent.step(0.01)
                self.assertEqual(replacement.router.network._adam_steps, 2)

    def test_idle_child_can_run_independently(self) -> None:
        idle = team()
        parent = ExpertNetwork([team(), idle], network(INPUTS, 2))
        parent.sleep(1)
        parent.rows(noise(ROWS * INPUTS))
        idle.rows(noise(ROWS * INPUTS))
        parent.backward()
        self.assertFalse(idle._taught)


class SparseBindingTests(unittest.TestCase):
    def test_public_credit_validates_all_rows_before_writing(self) -> None:
        scores = array("f", [1, 2, 3, 4])
        rewards = array("f", [1, 2])
        lesson = dict(awake=array("I", [1, 1]), costs=array("f", [0, 0]), baseline=0.0, entropy=0.0)
        for kept, indices in ((2, [0, 1, 0, 2]), (1, [2, 0]), (0, [])):
            with self.subTest(kept=kept, indices=indices):
                shares = array("f", [0.5]) * len(indices)
                choice = dict(chosen=array("I", indices), kept=kept, shares=shares,
                              starts=array("I"), places=array("I"))
                signals = scores[:]
                self.assertFalse(_cpu.credit_shares(choice, scores[:len(indices)], signals, 2))
                self.assertEqual(signals, scores)
                self.assertTrue(isnan(_cpu.credit_rewards(scores, choice, rewards, lesson, signals)))
                self.assertEqual(signals, scores)

    def test_share_credit_requires_one_share_per_choice(self) -> None:
        choice = dict(chosen=array("I", [0, 1]), kept=2, shares=array("f", [0.5]),
                      starts=array("I"), places=array("I"))
        signals = array("f", [1, 2])
        self.assertFalse(_cpu.credit_shares(choice, array("f", [3]), signals, 2))
        self.assertEqual(list(signals), [1, 2])

    def test_partial_final_row_rejected_even_when_only_first_row_is_selected(self) -> None:
        places = array("I", [0])
        shares = array("f", [1])
        values = array("f", [1, 2, 3])
        rows = array("f", [8, 9])
        own = array("f", [5, 6])
        worth = array("f", [7])
        self.assertFalse(_cpu.gather_rows(values, places, 1, rows))
        self.assertEqual(list(rows), [8, 9])
        self.assertFalse(_cpu.put_back_rows(rows, places, 1, shares, values))
        self.assertEqual(list(values), [1, 2, 3])
        self.assertFalse(_cpu.credit_expert(values, rows, places, shares, 1, own, worth))
        self.assertEqual(list(own), [5, 6])
        self.assertEqual(list(worth), [7])

    def test_share_indices_checked_before_any_write(self) -> None:
        places = array("I", [0, 3])
        rows = array("f", [2, 4])
        total = array("f", [5, 6])
        shares = array("f", [0.5, 0.5])
        self.assertFalse(_cpu.put_back_rows(rows, places, 2, shares, total))
        self.assertEqual(list(total), [5, 6])
        for weights in (shares, array("f")):
            worth = weights[:]
            self.assertFalse(_cpu.credit_expert(rows, rows[:], places, weights, 2, total, worth))
            self.assertEqual(list(total), [5, 6])
            self.assertEqual(worth, weights)
        self.assertTrue(_cpu.put_back_rows(rows, places, 2, array("f"), total))
        self.assertEqual(list(total), [7, 10])

    def test_nearly_full_schedule_preserves_idle_adam_state(self) -> None:
        experts = team(count=5, keep=4, optimizer="adam")
        experts.sleep(4)
        idle = experts.experts[4].network
        before = idle.layers[0].weights[:]
        for seed in (3, 7):
            experts.rows(noise(ROWS * INPUTS, seed))
            experts.backward(noise(ROWS * OUTPUTS))
        experts.wake(4)
        experts.sleep(0)
        experts.rows(noise(ROWS * INPUTS))
        experts.step(0.01)
        self.assertEqual([child.network._adam_steps for child in experts.experts], [1, 1, 1, 1, 0])
        self.assertEqual(idle.layers[0].weights, before)
        self.assertFalse(any(experts._gradients))

    def test_pending_records_exclude_idle_and_inference_only_layers(self) -> None:
        experts = team(count=8, keep=1)
        for chosen in (2, 6, 2, 4):
            experts.wake(chosen)
            for place in range(8):
                if place != chosen:
                    experts.sleep(place)
            experts.rows(noise(ROWS * INPUTS))
            if chosen != 4:
                experts.backward(noise(ROWS * OUTPUTS))
        experts.step(0.01)
        self.assertEqual(len(experts._pending.records), 4)
        self.assertEqual(list(experts._pending.layout["depths"]), [0, 0, 2, 0, 0, 0, 2, 0])
        self.assertFalse(any(experts._gradients))


    def test_split_passes_reject_incomplete_rows_before_writing(self) -> None:
        experts = team(keep=2)
        experts.sleep(1)
        experts.rows(noise(ROWS * INPUTS))
        inputs, answers = experts._own_inputs, experts._own_answers
        rates = noise(len(experts._rates), 7)
        initial = rates[:]
        bindings = experts._selected_bindings()
        for size in (len(answers) - 1, len(answers) // OUTPUTS):
            output = array("f", [11]) * size
            self.assertFalse(_cpu.run_team(*bindings, inputs, rates, output))
            self.assertEqual(rates, initial)
            self.assertEqual(output, array("f", [11]) * size)
        self.assertFalse(_cpu.run_team(*bindings, inputs[:-1], rates, answers))
        self.assertEqual(rates, initial)

        for reverse, records, extra in ((_cpu.reverse_team, experts._bound(), ()),
                                        (_cpu.reverse_sparse_team, bindings, (experts._offsets,))):
            for missing, share, capacity in (
                (1, 1.0, 0), (0, 0.0, 0), (0, 1.0, len(inputs) - 1),
                (0, float("nan"), 0), (0, float("inf"), 0), (0, -float("inf"), 0),
            ):
                signals = noise(len(answers) - missing, 29)
                original = signals[:]
                below = array("f", [11]) * capacity
                gradients = noise(len(experts._gradients), 24)
                before = gradients[:]
                self.assertFalse(reverse(*records, inputs, experts._rates, signals, share, gradients, below, *extra))
                self.assertEqual(gradients, before)
                self.assertEqual(signals, original)
                self.assertEqual(below, array("f", [11]) * capacity)

    def test_selected_layers_keep_their_original_gradient_slots(self) -> None:
        models = [network(INPUTS, 4, OUTPUTS), network(INPUTS, OUTPUTS), network(INPUTS, 7, OUTPUTS)]
        experts = ExpertNetwork(models, network(INPUTS, 3), keep=2)
        experts.sleep(1)
        experts.rows(noise(ROWS * INPUTS))
        layers, configurations, layout = experts._selected_bindings()
        self.assertEqual(list(layout["depths"]), [2, 0, 2])
        self.assertEqual(len(layers), 4)
        self.assertEqual(len(configurations), 4)
        start, stop = experts._offsets[1:3]
        experts.backward(noise(ROWS * OUTPUTS))
        self.assertTrue(any(experts._gradients[:start]))
        self.assertFalse(any(experts._gradients[start:stop]))
        self.assertTrue(any(experts._gradients[stop:]))
        experts.step(0.01)
        self.assertFalse(any(experts._gradients))

    def test_invalid_gradient_partition_is_rejected_before_writes(self) -> None:
        experts = team()
        experts.sleep(1)
        experts.rows(noise(ROWS * INPUTS))
        bindings = experts._selected_bindings()
        for index in (0, 1, 2, 3):
            offsets = experts._offsets[:]
            offsets[index] += 1
            signals = noise(len(experts._own_signals))
            before = signals[:]
            self.assertFalse(_cpu.reverse_sparse_team(*bindings, experts._own_inputs, experts._rates,
                                                      signals, 0.5, experts._gradients, array("f"), offsets))
            self.assertEqual(signals, before)
            self.assertFalse(any(experts._gradients))


class RunningTests(unittest.TestCase):
    def test_the_best_experts_answer_and_the_rest_do_not_run(self) -> None:
        experts = team(keep=1)
        inputs = noise(ROWS * INPUTS)
        answers = experts.rows(inputs)
        scores = list(experts.router.rows(inputs))
        self.assertEqual(sum(experts.usage), ROWS)
        ran = {position for row in experts.chosen for position in row}
        self.assertEqual(set(experts._ran), ran)
        for row in range(ROWS):
            own = scores[row * 3:row * 3 + 3]
            best = max(range(3), key=own.__getitem__)
            self.assertEqual(experts.chosen[row], [best])
        experts.rows(inputs)
        for row, (best,) in enumerate(experts.chosen):
            alone = experts.experts[best].rows(inputs[row * INPUTS:(row + 1) * INPUTS])
            for own, other in zip(alone, answers[row * OUTPUTS:(row + 1) * OUTPUTS]):
                self.assertAlmostEqual(own, other, places=5)

    def test_exploring_draws_by_the_scores(self) -> None:
        experts = team(keep=1)
        experts.router.network.layers[-1].weights[:] = array("f", [0.0] * 15)
        experts.router.network.layers[-1].bias[:] = array("f", [0.0, 1.0, 2.0])
        for _ in range(50):
            experts.rows(noise(ROWS * 10 * INPUTS), explore=True)
        for share, expected in zip(experts.usage, (0.0900, 0.2447, 0.6652)):
            self.assertAlmostEqual(share / (ROWS * 10 * 50), expected, delta=0.02)

    def test_sleeping_experts_are_not_chosen(self) -> None:
        experts = team(keep=2)
        experts.sleep(1)
        experts.rows(noise(ROWS * INPUTS), explore=True)
        self.assertEqual({position for row in experts.chosen for position in row}, {0, 2})
        with self.assertRaisesRegex(ValueError, "awake"):
            experts.sleep(0)
        experts.wake(1)
        experts.rows(noise(ROWS * 10 * INPUTS), explore=True)
        self.assertGreater(experts.usage[1], 0)

    def test_exploration_reuses_rankings_and_matches_seeded_selection(self) -> None:
        experts = team()
        experts.rows(noise(ROWS * INPUTS))
        self.assertNotIn("routing", experts._kept._kept)
        storage = None
        for rows in (ROWS, ROWS // 2, ROWS):
            step = experts._step
            experts.rows(noise(rows * INPUTS, 45), explore=True)
            tried = experts._kept.take("routing", rows * 3)
            if storage is None:
                storage = tried.obj
            self.assertIs(tried.obj, storage)
            observed = {key: list(experts._choice[key]) for key in ("chosen", "shares", "places", "starts")}
            args = experts._scores, experts._awake, experts._choice
            schedule = experts._seed, step, experts._widths, experts._active, experts._nested
            rejected = _cpu.explore_team(*args, tried[:-1], *schedule)
            self.assertEqual(rejected, dict(active=0, nested=0, rates=0))
            for key, values in observed.items():
                self.assertEqual(list(experts._choice[key]), values)
            reference = {key: array(experts._choice[key].typecode, [0]) * len(values)
                         for key, values in observed.items()}
            reference["kept"] = experts._choice["kept"]
            result = _cpu.choose_team(experts._scores, experts._awake, reference, True, *schedule)
            self.assertEqual(result["active"], len(experts._ran))
            for key, values in observed.items():
                self.assertEqual(list(reference[key]), values)

    def test_ranking_keeps_earlier_ties_and_skips_sleeping_experts(self) -> None:
        awake = array("I", [1, 0, 2, 1, 1])
        scores = array("f", [1, 99, 1, 1, 1, -5, 99, -2, -2, -1, 2, 99, 3, 4, 3])
        rankings = ((0, 2, 3, 4), (4, 2, 3, 0), (3, 2, 4, 0))
        for keep in range(1, 5):
            count = len(rankings) * keep
            choice = {"kept": keep, "chosen": array("I", [0]) * count, "shares": array("f", [0]) * count,
                      "places": array("I", [0]) * count, "starts": array("I", [0]) * (len(awake) + 1)}
            self.assertTrue(_cpu.choose_experts(scores, awake, choice, False, 0, 0))
            self.assertEqual(list(choice["chosen"]), [i for row in rankings for i in row[:keep]])

    def test_awake_mask_counts_each_available_expert_once(self) -> None:
        experts = team(keep=2)
        experts.rows(noise(ROWS * INPUTS))
        selected = experts.chosen
        awake = array("I", [2, 0, 0])
        self.assertFalse(_cpu.choose_experts(experts._scores, awake, experts._choice, False, 0, 0))
        self.assertEqual(experts.chosen, selected)

    def test_short_schedule_buffers_are_rejected_before_routing(self) -> None:
        experts = team()
        experts.rows(noise(ROWS * INPUTS))
        selected = experts.chosen
        for short in range(3):
            buffers = [experts._widths, experts._active, experts._nested]
            buffers[short] = buffers[short][:-1]
            result = _cpu.choose_team(noise(ROWS * 3, 44), experts._awake, experts._choice,
                                      False, 0, 0, *buffers)
            self.assertEqual(result, dict(active=0, nested=0, rates=0))
            self.assertEqual(experts.chosen, selected)

    def test_nested_selection_and_adam_steps_follow_only_this_batch(self) -> None:
        inner = team(optimizer="adam")
        left, right = network(INPUTS, OUTPUTS), network(INPUTS, 5, OUTPUTS)
        experts = ExpertNetwork([left, inner, right], network(INPUTS, 3), keep=2, optimizer="adam")
        for sleeping, rows in ((0, 12), (1, 3), (2, 7), (1, 1)):
            experts.sleep(sleeping)
            experts.rows(noise(rows * INPUTS))
            self.assertEqual(list(experts._ran), [i for i in range(3) if i != sleeping])
            self.assertEqual(list(experts._inner_ran), [] if sleeping == 1 else [1])
            self.assertEqual(len(experts._rates), rows * sum(
                width for i, width in enumerate((OUTPUTS, 0, 5 + OUTPUTS)) if i != sleeping))
            experts.learn(0.001, noise(rows * OUTPUTS, 2))
            experts.wake(sleeping)
        self.assertEqual(experts.usage, [11, 19, 16])
        self.assertEqual((left._adam_steps, right._adam_steps), (3, 3))
        self.assertEqual(sum(inner.usage), 2 * 19)

    def test_step_uses_all_backward_batches_once_even_after_inference(self) -> None:
        for nested in (False, True):
            with self.subTest(nested=nested):
                left, right, idle = [network(INPUTS, OUTPUTS, seed=i) for i in range(3)]
                first = (ExpertNetwork([left], network(INPUTS, 1), optimizer="adam")
                         if nested else left)
                experts = ExpertNetwork([first, right, idle], network(INPUTS, 3), optimizer="adam")
                inputs, signals = noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, 2)
                before = [model.layers[0].weights[:] for model in (left, right, idle)]
                for position in (0, 1, 0, 2):
                    for index in range(3):
                        experts.wake(index)
                    for index in range(3):
                        if index != position:
                            experts.sleep(index)
                    experts.rows(inputs)
                    if position != 2:
                        experts.backward(signals, over=3 * ROWS)
                experts.step(0.01)
                self.assertEqual([model._adam_steps for model in (left, right, idle)], [1, 1, 0])
                self.assertNotEqual(left.layers[0].weights, before[0])
                self.assertNotEqual(right.layers[0].weights, before[1])
                self.assertEqual(idle.layers[0].weights, before[2])
                self.assertFalse(any(experts._gradients))
                experts.rows(inputs)
                experts.learn(0.01, signals)
                self.assertEqual([model._adam_steps for model in (left, right, idle)], [1, 1, 1])

    def test_disjoint_routes_match_one_update_per_expert_across_steps(self) -> None:

        models = [network(INPUTS, OUTPUTS, seed=i) for i in range(3)]
        references = [RowTrainer(model.copy()) for model in models]
        experts = ExpertNetwork(models, network(INPUTS, 3))
        for route in ((0, 1, 0), (2, 1), (2, 2), (0, 2, 1)):
            for step, position in enumerate(route):
                experts.wake(position)
                for index in range(3):
                    if index != position:
                        experts.sleep(index)
                inputs, signals = noise(ROWS * INPUTS, step), noise(ROWS * OUTPUTS, step + 3)
                experts.rows(inputs)
                references[position].rows(inputs)
                for trainer in (experts, references[position]):
                    trainer.backward(signals, over=len(route) * ROWS)
            experts.step(0.1)
            for position in sorted(set(route)):
                references[position].step(0.1)
            for model, reference in zip(models, references):
                for field in ("weights", "bias"):
                    actual = getattr(model.layers[0], field)
                    expected = getattr(reference.network.layers[0], field)
                    for value, target in zip(actual, expected):
                        self.assertAlmostEqual(value, target, places=6)

    def test_shapes_are_checked(self) -> None:
        good = [network(INPUTS, OUTPUTS) for _ in range(2)]
        for experts, router, keep in ((good, network(INPUTS, 3), 1), (good, network(2, 2), 1),
                                      (good, network(INPUTS, 2), 3),
                                      ([good[0], network(INPUTS, 3)], network(INPUTS, 2), 1)):
            with self.assertRaises(ValueError):
                ExpertNetwork(experts, router, keep=keep)


class GradientTests(unittest.TestCase):
    def check(self, build: Callable[..., Any]) -> None:
        inputs, signals = noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, 2)

        def total(experts: ExpertNetwork, values: array[float] = inputs) -> float:
            return sum(map(float.__mul__, experts.rows(values), signals)) / ROWS

        experts = build()
        total(experts)
        before = [buffer[:] for buffer in parameters(experts)]
        experts.signals[:] = signals
        below = experts.backward(input_signals=True)
        experts.step(1.0)
        moved = parameters(experts)
        nudged = build()
        for which, (start, end) in enumerate(zip(before, moved)):
            for place in range(0, len(start), 3):
                buffer, totals = parameters(nudged)[which], []
                for nudge in (1e-2, -1e-2):
                    buffer[place] = start[place] + nudge
                    totals.append(total(nudged))
                buffer[place] = start[place]
                self.assertAlmostEqual(end[place] - start[place], (totals[0] - totals[1]) / 2e-2, delta=2e-3)
        for place in range(len(inputs)):
            totals = []
            for nudge in (1e-2, -1e-2):
                values = inputs[:]
                values[place] += nudge
                totals.append(total(nudged, values))
            self.assertAlmostEqual(below[place] / ROWS, (totals[0] - totals[1]) / 2e-2, delta=2e-3)

    def test_one_answer(self) -> None:
        self.check(lambda: team(keep=1))

    def test_mixed_answers(self) -> None:
        self.check(lambda: team(keep=2))
        self.check(lambda: team(keep=3))

    def test_sleeping_layers_keep_their_slots_between_active_and_nested_members(self) -> None:
        def build() -> ExpertNetwork:
            members = [network(INPUTS, OUTPUTS, seed=1), network(INPUTS, 5, 4, OUTPUTS, seed=2),
                       team(seed=3), network(INPUTS, 3, OUTPUTS, seed=4)]
            experts = ExpertNetwork(members, network(INPUTS, len(members), seed=6), keep=3)
            experts.sleep(1)
            return experts

        self.check(build)

    def test_networks_of_networks(self) -> None:
        self.check(lambda: ExpertNetwork([team(seed=1), network(INPUTS, 4, OUTPUTS, seed=20), team(seed=30)],
                                         network(INPUTS, 3, seed=40), keep=2))


class RewardTests(unittest.TestCase):
    def train(self, experts: ExpertNetwork, updates: int, target: Callable[..., Any], rewards: Sequence[float] | None = None,
              eta: float = 0.02, size: int = ROWS * 2) -> float:
        generator = Random(3)
        for _ in range(updates):
            rows = [[generator.uniform(-1, 1) for _ in range(INPUTS)] for _ in range(size)]
            answers = experts.rows(array("f", (value for row in rows for value in row)), explore=True)
            wanted = [value for row in rows for value in target(row)]
            misses = array("f", (goal - answer for goal, answer in zip(wanted, answers)))
            earned = [-sum(miss * miss for miss in misses[row * OUTPUTS:(row + 1) * OUTPUTS]) for row in range(size)]
            experts.learn(eta, misses, rewards=earned)
        return sum(earned) / size

    def test_the_router_learns_who_knows(self) -> None:
        """Two experts already know one half of the world each; only the rewards say which."""
        experts = ExpertNetwork([network(INPUTS, OUTPUTS, seed=place) for place in range(2)], network(INPUTS, 8, 2),
                                optimizer="adam")
        for expert, sign in zip(experts.experts, (1.0, -1.0)):
            expert.network.layers[0].weights[:] = array("f", [0.0, sign, 0.0, 0.0, 0.0, sign])
            expert.network.layers[0].bias[:] = array("f", [0.0, 0.0])
            expert.network.set_eta_scale(0, 0.0)

        def target(row: list[float]) -> tuple[float, float]:
            return (row[1], row[2]) if row[0] > 0 else (-row[1], -row[2])

        self.train(experts, 600, target)
        experts.rows(array("f", [0.8, 0.5, 0.5, -0.8, 0.5, 0.5]))
        self.assertEqual(experts.chosen, [[0], [1]])

    def test_costly_experts_are_kept_for_what_needs_them(self) -> None:
        """Both could answer, but the large one costs more."""
        used = []
        for price in (0.0, 0.3):
            experts = ExpertNetwork([network(INPUTS, 64, OUTPUTS, seed=1), network(INPUTS, OUTPUTS, seed=2)],
                                    network(INPUTS, 2), price=price, optimizer="adam", seed=4)
            self.train(experts, 400, lambda row: (row[0], row[1]))
            start = experts.usage[:]
            self.train(experts, 20, lambda row: (row[0], row[1]))
            used.append((experts.usage[0] - start[0]) / sum(now - then for now, then in zip(experts.usage, start)))
        self.assertLess(used[1], 0.1)
        self.assertLess(used[1], used[0])

    def test_indecision_can_be_kept_up(self) -> None:
        chances = []
        for entropy in (0.0, 1.0):
            experts = team(keep=1, optimizer="adam", entropy=entropy)
            for _ in range(300):
                experts.rows(noise(ROWS * INPUTS), explore=True)
                experts.learn(0.02, rewards=[float(row[0] == 1) for row in experts.chosen])
            experts.usage[:] = [0] * 3
            for _ in range(50):
                experts.rows(noise(ROWS * INPUTS), explore=True)
            chances.append(experts.usage[1] / sum(experts.usage))
        self.assertGreater(chances[0], 0.9)
        self.assertLess(chances[1], 0.9)
        self.assertGreater(chances[1], 0.4)

    def test_rewards_reach_the_routers_below(self) -> None:
        """Only one expert, two routers down, is ever rewarded."""
        inner = ExpertNetwork([network(INPUTS, OUTPUTS, seed=place) for place in range(2)], network(INPUTS, 2),
                              optimizer="adam")
        experts = ExpertNetwork([network(INPUTS, OUTPUTS, seed=7), inner], network(INPUTS, 2), optimizer="adam")
        for _ in range(400):
            experts.rows(noise(ROWS * INPUTS), explore=True)
            asked = iter(inner.chosen) if 1 in experts._ran else iter(())
            inside = [next(asked)[0] if row == [1] else None for row in experts.chosen]
            experts.learn(0.02, rewards=[float(place == 1) for place in inside])
        experts.rows(noise(ROWS * INPUTS))
        self.assertEqual(experts.chosen, [[1]] * ROWS)
        self.assertEqual(inner.chosen, [[1]] * ROWS)
        with self.assertRaisesRegex(ValueError, "rewards"):
            experts.reward([1.0])


if __name__ == "__main__":
    unittest.main()
