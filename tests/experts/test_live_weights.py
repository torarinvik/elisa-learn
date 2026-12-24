"""The weights that a mixture's networks show are live, and whatever copies an array copies them too."""

from __future__ import annotations

from array import array
from copy import copy, deepcopy
import pickle
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import MultilayerGLE
from elisa_learn.experts import ExpertNetwork

if TYPE_CHECKING:
    from collections.abc import Callable

ROWS = 4
COPIES: dict[str, Callable[[Any], Any]] = {
    "[:]": lambda values: values[:], "copy": copy, "deepcopy": deepcopy, "array": lambda values: array("f", values),
    "pickle": lambda values: pickle.loads(pickle.dumps(values)), "* 1": lambda values: values * 1,
    "+": lambda values: values + array("f"), "type": lambda values: type(values)("f", values),
}


def team(**options: Any) -> ExpertNetwork:  # noqa: ANN401 - options of a mixture's networks
    experts = [MultilayerGLE.from_widths(2, (3, 4, 2), seed=seed) for seed in (1, 2)]
    return ExpertNetwork(experts, MultilayerGLE.from_widths(ROWS, (3, 2), seed=3), keep=2, **options)


def learn(experts: ExpertNetwork) -> None:
    experts.rows(array("f", [0.5, -0.25, 1.0] * ROWS))
    experts.backward(array("f", [1.0, -1.0] * ROWS))
    experts.step(0.1)


class LiveWeightsTests(unittest.TestCase):
    def test_a_copy_keeps_the_values_from_before_a_step(self) -> None:
        for name, copied in COPIES.items():
            with self.subTest(name):
                experts = team()
                weights = experts.experts[0].network.layers[0].weights
                before, numbers = copied(weights), list(weights)
                self.assertIs(type(before), array)
                learn(experts)
                self.assertEqual(before.tolist(), numbers)
                self.assertNotEqual(list(weights), numbers)

    def test_a_copy_restores_what_was_there(self) -> None:
        experts = team()
        weights = experts.experts[0].network.layers[0].weights
        before, answers = weights[:], list(experts.rows(array("f", [0.5, -0.25, 1.0] * ROWS)))
        weights[:] = array("f", bytes(4 * len(weights)))
        self.assertNotEqual(list(experts.rows(array("f", [0.5, -0.25, 1.0] * ROWS))), answers)
        weights[:] = before
        self.assertEqual(list(experts.rows(array("f", [0.5, -0.25, 1.0] * ROWS))), answers)

    def test_a_copied_layer_no_longer_follows_the_mixture(self) -> None:
        experts = team()
        layer = experts.experts[0].network.layers[0]
        apart, before = deepcopy(layer), list(layer.weights)
        learn(experts)
        self.assertEqual(list(apart.weights), before)

    def test_writing_reaches_the_network_in_every_form(self) -> None:
        weights = team().experts[0].network.layers[0].weights
        weights[0], weights[-1] = 5.0, 6.0
        weights[1:3] = array("f", [7.0, 8.0])
        self.assertEqual((weights.view[:3].tolist(), weights.view[-1]), ([5.0, 7.0, 8.0], 6.0))
        weights.view[2:4] = array("f", [1.0, 2.0])
        self.assertEqual(weights[2:4], array("f", [1.0, 2.0]))
        with self.assertRaises(ValueError):
            weights[:] = array("f", [1.0])
        with self.assertRaises(TypeError):
            weights[:] = [1.0] * len(weights)

    def test_they_compare_as_arrays_do(self) -> None:
        left, right = (team().experts[0].network.layers[0].weights for _ in range(2))
        self.assertTrue(left == right == left[:] == right)
        right[0] += 1.0
        self.assertTrue(left != right and right[:] != left)
        self.assertFalse(left == list(left))
        self.assertEqual((left[::2], left[-3:]), (left[:][::2], left[:][-3:]))

    def test_the_mixture_answers_with_what_its_networks_were_given(self) -> None:
        rows = array("f", [0.5, -0.25, 1.0] * ROWS)
        other = MultilayerGLE.from_widths(2, (3, 4, 2), seed=11)

        def load(network: MultilayerGLE) -> None:
            network.load_state_dict(other.state_dict())

        def through_another_holder(network: MultilayerGLE) -> None:
            for mine, its in zip(MultilayerGLE(network.layers).layers, other.layers):
                mine.weights, mine.bias = its.weights, its.bias

        def activate(network: MultilayerGLE) -> None:
            network.layers[0].activation = "relu"

        for change in (load, through_another_holder, activate):
            with self.subTest(change.__name__):
                experts = team()
                learn(experts)
                kept = [expert.network.state_dict() for expert in experts.experts], experts.router.network.state_dict()
                network = experts.experts[1].network
                # A change elsewhere comes last, and hides nothing.
                change(network)
                other.set_eta_scale(0, 0.5)
                answers = list(experts.rows(rows))
                fresh = ExpertNetwork([MultilayerGLE.from_state_dict(state) for state in kept[0]],
                                      MultilayerGLE.from_state_dict(kept[1]), keep=2)
                self.assertNotEqual(answers, list(fresh.rows(rows)))
                change(fresh.experts[1].network)
                self.assertEqual(answers, list(fresh.rows(rows)))
                learn(experts)
                self.assertNotEqual(list(experts.rows(rows)), answers)

    def test_an_expert_may_learn_by_itself_between_two_lessons(self) -> None:
        def alone(network: MultilayerGLE) -> None:
            network.train([array("f", [0.5, -0.25, 1.0] * 2)] * 3, [array("f", [1.0, -1.0] * 2)] * 3, dt=1.0, tau_m=1.0, tau_r=1.0,
                          eta=0.01, optimizer="adam")

        experts = team(optimizer="adam")
        learn(experts)
        fresh = ExpertNetwork([MultilayerGLE.from_state_dict(expert.network.state_dict()) for expert in experts.experts],
                              MultilayerGLE.from_state_dict(experts.router.network.state_dict()), keep=2, optimizer="adam")
        for _ in range(2):
            for mixture in (experts, fresh):
                alone(mixture.experts[0].network)
                learn(mixture)
            self.assertEqual(experts.experts[0].network._adam_steps, fresh.experts[0].network._adam_steps)
        for mine, other in zip((experts.router, *experts.experts), (fresh.router, *fresh.experts)):
            self.assertEqual(mine.network.state_dict(), other.network.state_dict())
        self.assertEqual(experts.experts[0].network._adam_steps, 1 + 2 * 4)

    def test_what_a_program_writes_after_an_expert_has_learned_alone_counts(self) -> None:
        experts = team()
        network = experts.experts[0].network
        network.train([array("f", [0.5, -0.25, 1.0] * 2)], [array("f", [1.0, -1.0] * 2)], dt=1.0, tau_m=1.0, tau_r=1.0, eta=0.1)
        rows = array("f", [0.5, -0.25, 1.0] * ROWS)
        network.layers[0].weights[:] = array("f", bytes(4 * 12))
        silent = list(experts.rows(rows))
        fresh = ExpertNetwork([expert.network.copy() for expert in experts.experts], experts.router.network.copy(), keep=2)
        self.assertEqual(silent, list(fresh.rows(rows)))


if __name__ == "__main__":
    unittest.main()
