"""Networks of experts: what runs, what learns, and what it costs."""

from __future__ import annotations

from array import array
from math import exp, isnan
from random import Random
from typing import Any
import unittest

from elisa_learn import MultilayerGLE, RowTrainer, _cpu
from elisa_learn.experts import ExpertNetwork

from .members import networks
from .reference import Choice

ROWS, INPUTS, OUTPUTS = 12, 3, 2


def network(*widths: int, batch: int = 4, seed: int = 0, **options: Any) -> MultilayerGLE:
    return MultilayerGLE.from_widths(batch, widths, seed=seed, **options)


def noise(count: int, seed: int = 1) -> array[float]:
    generator = Random(seed)
    return array("f", (generator.gauss(0, 1) for _ in range(count)))


def team(keep: int = 2, count: int = 3, seed: int = 5, **options: Any) -> ExpertNetwork:
    return ExpertNetwork([network(INPUTS, 4, OUTPUTS, seed=seed + place) for place in range(count)],
                         network(INPUTS, 5, count, seed=seed + 50), keep=keep, **options)


def learned(experts: ExpertNetwork) -> list[list[list[float]]]:
    """All that descent has changed so far."""
    return [[list(values) for layer in model.layers for values in (layer.weights, layer.bias, layer.velocity, layer.second_moment)]
            + [[model._adam_steps]] for model in networks(experts)]


def steps(experts: ExpertNetwork) -> list[int]:
    """How often Adam has moved the router, and then each of the networks among the experts."""
    return [model._adam_steps for model in networks(experts)]


def ran(experts: ExpertNetwork) -> set[int]:
    """The experts that answered a row lately."""
    return {expert for row in experts.chosen for expert in row}


class NestedForwardTests(unittest.TestCase):
    def test_only_gradient_steps_advance_adam_and_consume_the_forward_pass(self) -> None:
        experts = team(optimizer="adam")
        inputs, signals = noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, seed=2)
        experts.rows(inputs)
        experts.step(.01)
        self.assertEqual(steps(experts), [0] * 4)
        experts.backward(signals)
        experts.backward(signals)
        experts.step(.01)
        self.assertEqual(steps(experts), [1] + [int(place in ran(experts)) for place in range(len(experts))])
        after = learned(experts)
        experts.step(.01)
        self.assertEqual(after, learned(experts))
        with self.assertRaisesRegex(RuntimeError, "answered"):
            experts.backward(signals)
        with self.assertRaisesRegex(RuntimeError, "answered"):
            experts.reward(noise(ROWS))

    def test_nested_routes_skip_dense_work_until_a_leaf_receives_credit(self) -> None:
        parent = ExpertNetwork([team(optimizer="adam"), network(INPUTS, OUTPUTS)], network(INPUTS, 2), optimizer="adam")
        child = parent.inner(0)
        inputs, signals = noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, 2)
        parent.sleep(1)
        for batches in (1, 2):
            for _ in range(batches):
                parent.rows(inputs)
                self.assertTrue(any(parent.backward(signals, input_signals=True) or ()))
            parent.step(.01)
        self.assertEqual(child.router()._adam_steps, 2)
        self.assertEqual(parent.network(1)._adam_steps, 0)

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
        self.assertEqual(parent.network(1)._adam_steps, 1)
        self.assertEqual(child.router()._adam_steps, 3)

    def test_reward_only_steps_follow_the_original_router_across_inference(self) -> None:
        parent = ExpertNetwork([team(optimizer="adam") for _ in range(2)], network(INPUTS, 2), optimizer="adam")
        child, idle = parent.inner(0), parent.inner(1)
        parent.sleep(1)
        parent.rows(noise(ROWS * INPUTS), explore=True)
        parent.reward(noise(ROWS))
        parent.wake(1)
        parent.sleep(0)
        parent.rows(noise(ROWS * INPUTS))
        parent.step(.01)
        self.assertEqual(parent.router()._adam_steps, 1)
        self.assertEqual(child.router()._adam_steps, 1)
        self.assertEqual((steps(child), steps(idle)), ([1, 0, 0, 0], [0] * 4))

    def test_router_and_leaf_credit_on_the_same_child_step_once(self) -> None:
        parent = ExpertNetwork([team(optimizer="adam")], network(INPUTS, 1), optimizer="adam")
        child = parent.inner(0)
        inputs = noise(ROWS * INPUTS)
        parent.rows(inputs, explore=True)
        parent.reward(noise(ROWS))
        parent.rows(inputs)
        parent.backward(noise(ROWS * OUTPUTS))
        parent.step(.01)
        self.assertEqual(child.router()._adam_steps, 1)
        self.assertEqual(steps(child)[1:], [int(place in ran(child)) for place in range(len(child))])

    def test_independent_child_step_invalidates_parent_tape(self) -> None:
        parent = ExpertNetwork([team(optimizer="adam")], network(INPUTS, 1))
        child = parent.inner(0)
        parent.rows(noise(ROWS * INPUTS))
        child.backward(noise(ROWS * OUTPUTS))
        child.step(.01)
        with self.assertRaisesRegex(RuntimeError, "answered"):
            parent.backward()

    def test_reused_grandchild_rejects_training_before_touching_siblings(self) -> None:
        parent = ExpertNetwork([team(), ExpertNetwork([team()], network(INPUTS, 1))], network(INPUTS, 2), keep=2)
        child = parent.inner(1).inner(0)
        inputs = noise(ROWS * INPUTS)
        parent.rows(inputs, explore=True)
        child.rows(noise(len(inputs), seed=9), explore=True)
        with self.assertRaisesRegex(RuntimeError, "answered"):
            parent.backward(noise(ROWS * OUTPUTS))
        with self.assertRaisesRegex(RuntimeError, "answered"):
            parent.reward(noise(ROWS))
        before = learned(parent)
        parent.step(.1)
        self.assertEqual(learned(parent), before)
        parent.rows(inputs, explore=True)
        parent.backward(noise(ROWS * OUTPUTS))
        parent.backward(noise(ROWS * OUTPUTS))
        parent.reward(noise(ROWS))

    def test_a_refused_call_leaves_the_answers_as_they_were(self) -> None:
        parent = ExpertNetwork([team()], network(INPUTS, 1))
        child = parent.inner(0)
        parent.rows(noise(ROWS * INPUTS))
        with self.assertRaises(ValueError):
            child.rows(noise(INPUTS + 1))
        with self.assertRaises(ValueError):
            parent.backward(noise(1))
        parent.backward()

    def test_a_child_may_get_other_children_of_its_own(self) -> None:
        """What comes after it in the parent's list of mixtures moves."""
        parent = ExpertNetwork([ExpertNetwork([team(), network(INPUTS, OUTPUTS)], network(INPUTS, 2)), team(seed=9)],
                               network(INPUTS, 2), keep=2)
        child, later = parent.inner(0), parent.inner(1)
        parent.rows(noise(ROWS * INPUTS))
        child.remove(0)
        answers, used = parent.rows(noise(ROWS * INPUTS)), sum(later.usage)
        self.assertEqual(used, 2 * 2 * ROWS)
        own = [list(expert.rows(noise(ROWS * INPUTS))) for expert in (child, later)]
        scores = RowTrainer(parent.router()).rows(noise(ROWS * INPUTS))
        for row in range(ROWS):
            first = 1 / (1 + exp(scores[2 * row + 1] - scores[2 * row]))
            for place in range(row * OUTPUTS, (row + 1) * OUTPUTS):
                self.assertAlmostEqual(answers[place], first * own[0][place] + (1 - first) * own[1][place], places=5)

    def test_idle_child_can_run_independently(self) -> None:
        parent = ExpertNetwork([team(), team()], network(INPUTS, 2))
        idle = parent.inner(1)
        parent.sleep(1)
        parent.rows(noise(ROWS * INPUTS))
        idle.rows(noise(ROWS * INPUTS))
        before = learned(idle)
        parent.backward(noise(ROWS * OUTPUTS))
        parent.step(.1)
        self.assertEqual(learned(idle), before)


class CreditTests(unittest.TestCase):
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
        before = list(experts.network(4).layers[0].weights)
        for seed in (3, 7):
            experts.rows(noise(ROWS * INPUTS, seed))
            experts.backward(noise(ROWS * OUTPUTS))
        experts.wake(4)
        experts.sleep(0)
        experts.rows(noise(ROWS * INPUTS))
        experts.step(0.01)
        self.assertEqual(steps(experts)[1:], [1, 1, 1, 1, 0])
        self.assertEqual(list(experts.network(4).layers[0].weights), before)

class RunningTests(unittest.TestCase):
    def test_the_best_experts_answer_and_the_rest_do_not_run(self) -> None:
        experts = team(keep=1)
        inputs = noise(ROWS * INPUTS)
        answers = experts.rows(inputs)
        scores = list(RowTrainer(experts.router()).rows(inputs))
        self.assertEqual(sum(experts.usage), ROWS)
        for row in range(ROWS):
            own = scores[row * 3:row * 3 + 3]
            best = max(range(3), key=own.__getitem__)
            self.assertEqual(experts.chosen[row], [best])
        experts.rows(inputs)
        for row, (best,) in enumerate(experts.chosen):
            alone = RowTrainer(experts.network(best)).rows(inputs[row * INPUTS:(row + 1) * INPUTS])
            for own, other in zip(alone, answers[row * OUTPUTS:(row + 1) * OUTPUTS]):
                self.assertAlmostEqual(own, other, places=5)

    def test_exploring_draws_by_the_scores(self) -> None:
        experts = team(keep=1)
        router = experts.router()
        router.layers[-1].weights[:] = array("f", [0.0] * 15)
        router.layers[-1].bias[:] = array("f", [0.0, 1.0, 2.0])
        experts.replace_router(router)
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
        places = array("I", [5]) * (2 * ROWS)
        choice = Choice(places, array("f", [0]) * len(places), 2, places[:], array("I", [0]) * 4)
        self.assertFalse(_cpu.choose_experts(noise(ROWS * 3), array("I", [2, 0, 0]), choice, False, 0, 0))
        self.assertEqual(choice.chosen, places)

    def test_nested_selection_and_adam_steps_follow_only_this_batch(self) -> None:
        experts = ExpertNetwork([network(INPUTS, OUTPUTS), team(optimizer="adam"), network(INPUTS, 5, OUTPUTS)],
                                network(INPUTS, 3), keep=2, optimizer="adam")
        for sleeping, rows in ((0, 12), (1, 3), (2, 7), (1, 1)):
            experts.sleep(sleeping)
            experts.rows(noise(rows * INPUTS))
            self.assertEqual(ran(experts), {0, 1, 2} - {sleeping})
            experts.learn(0.001, noise(rows * OUTPUTS, 2))
            experts.wake(sleeping)
        self.assertEqual(experts.usage, [11, 19, 16])
        self.assertEqual((experts.network(0)._adam_steps, experts.network(2)._adam_steps), (3, 3))
        self.assertEqual(sum(experts.inner(1).usage), 2 * 19)

    def test_step_uses_all_backward_batches_once_even_after_inference(self) -> None:
        for nested in (False, True):
            with self.subTest(nested=nested):
                left, right, idle = [network(INPUTS, OUTPUTS, seed=i) for i in range(3)]
                first = (ExpertNetwork([left], network(INPUTS, 1), optimizer="adam")
                         if nested else left)
                experts = ExpertNetwork([first, right, idle], network(INPUTS, 3), optimizer="adam")

                def leaves(experts: ExpertNetwork = experts, nested: bool = nested) -> list[MultilayerGLE]:
                    return [(experts.inner(0) if nested else experts).network(0), experts.network(1), experts.network(2)]

                inputs, signals = noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, 2)
                before = [list(model.layers[0].weights) for model in leaves()]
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
                self.assertEqual([model._adam_steps for model in leaves()], [1, 1, 0])
                self.assertEqual([list(model.layers[0].weights) == own for model, own in zip(leaves(), before)], [False, False, True])
                experts.rows(inputs)
                experts.learn(0.01, signals)
                self.assertEqual([model._adam_steps for model in leaves()], [1, 1, 1])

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
            for model, reference in zip(map(experts.network, range(3)), references):
                for field in ("weights", "bias"):
                    actual = getattr(model.layers[0], field)
                    expected = getattr(reference.network.layers[0], field)
                    for value, target in zip(actual, expected):
                        self.assertAlmostEqual(value, target, places=6)

    def test_shapes_are_checked(self) -> None:
        good = [network(INPUTS, OUTPUTS, seed=place) for place in range(2)]
        for experts, router, keep in ((good, network(INPUTS, 3), 1), (good, network(2, 2), 1),
                                      (good, network(INPUTS, 2), 3),
                                      ([good[0], network(INPUTS, 3)], network(INPUTS, 2), 1)):
            with self.assertRaises(ValueError):
                ExpertNetwork(experts, router, keep=keep)


if __name__ == "__main__":
    unittest.main()
