"""The networks of a mixture come out as copies, are trained, and go back in."""

from __future__ import annotations

from array import array
from collections.abc import Sequence
from gc import collect
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import unittest

from elisa_learn import MultilayerGLE, RowTrainer
from elisa_learn.experts import ExpertNetwork

from .members import networks

ROWS = 4
INPUTS = array("f", [0.5, -0.25, 1.0, 0.1, 0.2, -0.3, -1.0, 0.75, 0.5, 0.0, 1.0, -0.5])
SIGNALS = array("f", [1.0, -1.0] * ROWS)
# A mixture as versions before kept it, in one file for what it remembers and others for its networks, what its experts
# cost, and its next answers and those after twenty lessons.
PARTS = Path(__file__).parent / "mixture_in_parts"
PRICES = [0.1, 0.2, 0.3]
FIRST = [-1.243062, -0.798039, 0.182943, -1.344409]
LAST = [-0.466147, -1.942816, -1.802883, -0.955735]


def network(*widths: int, seed: int, batch: int = 2) -> MultilayerGLE:
    return MultilayerGLE.from_widths(batch, widths, seed=seed)


def team(seed: int = 1, **options: Any) -> ExpertNetwork:
    return ExpertNetwork([network(3, 4, 2, seed=seed), network(3, 4, 2, seed=seed + 1)], network(3, 2, seed=seed + 2, batch=ROWS),
                         keep=2, **options)


def around(**options: Any) -> ExpertNetwork:
    """A mixture of a network and two mixtures."""
    return ExpertNetwork([network(3, 2, seed=7), team(20, **options), team(30, **options)], network(3, 3, seed=8), keep=2, **options)


def learn(experts: ExpertNetwork, lessons: int = 1) -> None:
    for _ in range(lessons):
        experts.rows(INPUTS)
        experts.learn(0.1, SIGNALS)


def state(experts: ExpertNetwork) -> list[Any]:
    """What the networks have learned. How often the router's was run is no part of it."""
    return [[(list(layer.weights), list(layer.bias), list(layer.velocity), list(layer.second_moment)) for layer in own.layers]
            + [own._adam_steps] for own in networks(experts)]


class TakenOutTests(unittest.TestCase):
    def test_a_network_that_comes_out_and_goes_back_in_changes_nothing(self) -> None:
        for options in ({}, {"momentum": 0.5}, {"optimizer": "adam"}):
            with self.subTest(options=options):
                left, changed = team(**options), team(**options)
                learn(left, 3)
                learn(changed, 3)
                for place in range(len(changed)):
                    changed.replace(place, changed.network(place))
                changed.replace_router(changed.router())
                self.assertEqual(state(changed), state(left))
                learn(left, 3)
                learn(changed, 3)
                self.assertEqual(state(changed), state(left))

    def test_what_a_copy_learns_counts_once_it_is_back(self) -> None:
        experts = team(optimizer="adam")
        learn(experts)
        own = experts.network(0)
        before, answers = state(experts), list(experts.rows(INPUTS))
        trainer = RowTrainer(own, optimizer="adam")
        for _ in range(5):
            trainer.rows(INPUTS)
            trainer.learn(0.1, SIGNALS)
        self.assertEqual((state(experts), list(experts.rows(INPUTS))), (before, answers))
        weights = list(own.layers[0].weights)
        experts.replace(0, own)
        self.assertEqual((list(experts.network(0).layers[0].weights), experts.network(0)._adam_steps), (weights, 6))
        self.assertNotEqual(list(experts.rows(INPUTS)), answers)

    def test_another_network_or_mixture_takes_a_place(self) -> None:
        experts = around()
        other = network(3, 9, 5, 2, seed=11)
        weights = list(other.layers[0].weights)
        kept = state(experts.inner(2))
        experts.replace(0, other)
        self.assertEqual(list(experts.network(0).layers[0].weights), weights)
        experts.replace(0, team(40))
        self.assertEqual((len(experts), len(experts.inner(0))), (3, 2))
        experts.inner(0).replace(1, network(3, 2, seed=12))
        self.assertEqual(state(experts.inner(2)), kept)
        learn(experts, 3)
        self.assertNotEqual(state(experts.inner(2)), kept)

    def test_every_later_use_of_what_was_taken_over_names_the_mixture(self) -> None:
        own, scoring, inner, late = network(3, 2, seed=1), network(3, 2, seed=2), team(), network(3, 2, seed=3)
        layer, window = own.layers[0], team()
        whole = ExpertNetwork([window, network(3, 2, seed=4)], network(3, 2, seed=5))
        within = whole.inner(0)
        experts = ExpertNetwork([own, inner], scoring)
        self.assertRaisesRegex(RuntimeError, r"expert 0 of an ExpertNetwork.*`network\(0\)`.*network\.copy\(\)", lambda: own.layers)
        self.assertRaisesRegex(RuntimeError, r"expert 0 of an ExpertNetwork", lambda: layer.weights)
        self.assertRaisesRegex(RuntimeError, r"expert 1 of an ExpertNetwork.*`inner\(1\)`", lambda: inner.rows(INPUTS))
        self.assertRaisesRegex(RuntimeError, r"the router of an ExpertNetwork.*`router\(\)`", lambda: scoring.layers)
        experts.replace(0, late)
        self.assertRaisesRegex(RuntimeError, "expert 0 of an ExpertNetwork", lambda: late.layers)
        experts.replace(0, whole)
        for gone in (whole, within, window):
            self.assertRaisesRegex(RuntimeError, "an ExpertNetwork now", lambda gone=gone: gone.rows(INPUTS))

    def test_a_refusal_takes_nothing_over(self) -> None:
        experts = around()
        narrow, wide, inner = network(3, 4, seed=1), network(3, 5, 2, seed=2), team()
        self.assertRaisesRegex(ValueError, "answer", experts.replace, 0, narrow)
        self.assertRaises(ValueError, experts.replace_router, narrow)
        self.assertRaisesRegex(ValueError, "copy", experts.replace, 0, experts)
        self.assertRaisesRegex(ValueError, "copy", experts.replace, 0, experts.inner(1))
        self.assertRaisesRegex(ValueError, r"inner\(1\)", experts.network, 1)
        self.assertRaisesRegex(ValueError, r"network\(0\)", experts.inner, 0)
        self.assertRaises(IndexError, experts.network, 3)
        experts.rows(INPUTS)
        experts.backward(SIGNALS)
        for refused in (lambda: experts.replace(0, wide), lambda: experts.replace_router(network(3, 3, seed=1)), lambda: experts.remove(0)):
            self.assertRaisesRegex(RuntimeError, "step", refused)
        inner.rows(INPUTS)
        inner.backward(SIGNALS)
        self.assertRaisesRegex(RuntimeError, "step", ExpertNetwork, [inner], network(3, 1, seed=1))
        inner.step(0.1)
        self.assertEqual((len(narrow.layers), len(wide.layers), len(inner)), (1, 2, 2))


class WithinTests(unittest.TestCase):
    def test_a_mixture_within_learns_as_it_does_outside(self) -> None:
        for options in ({}, {"optimizer": "adam"}):
            with self.subTest(options=options):
                experts, alone = around(**options), team(20, **options)
                inner, others = experts.inner(1), (state(experts.inner(2)), list(experts.network(0).layers[0].weights))
                for _ in range(3):
                    self.assertEqual(list(inner.rows(INPUTS, explore=True)), list(alone.rows(INPUTS, explore=True)))
                    for one in (inner, alone):
                        one.learn(0.1, SIGNALS, rewards=[1.0, 0.0, -1.0, 0.5])
                self.assertEqual((state(inner), inner.usage, inner.work), (state(alone), alone.usage, alone.work))
                self.assertEqual((state(experts.inner(2)), list(experts.network(0).layers[0].weights)), others)
                self.assertIs(experts.inner(1), inner)

    def test_it_follows_its_place_and_goes_with_it(self) -> None:
        experts = around()
        first, second = experts.inner(1), experts.inner(2)
        kept = state(first), state(second)
        experts.remove(0)
        self.assertEqual((state(first), state(second)), kept)
        self.assertIs(experts.inner(0), first)
        first.split(0, nudge=0.0)
        self.assertEqual((len(first), len(second), state(second)), (3, 2, kept[1]))
        self.assertRaisesRegex(ValueError, "left awake", experts.remove, 0)
        experts.replace(0, network(3, 2, seed=9))
        self.assertRaisesRegex(RuntimeError, "another expert has its place", lambda: first.usage)
        self.assertEqual(state(second), kept[1])
        self.assertEqual(experts.split(0), 2)
        experts.remove(1)
        self.assertRaisesRegex(RuntimeError, "taken out", lambda: second.usage)

    def test_it_keeps_the_memory_that_it_lies_in(self) -> None:
        inner = around().inner(1)
        collect()
        self.assertEqual(state(inner), state(team(20)))
        learn(inner, 2)

    def test_each_mixture_learns_by_the_rule_it_was_made_with(self) -> None:
        experts = ExpertNetwork([team(20), team(30, optimizer="adam")], network(3, 2, seed=1))
        experts.sleep(0)
        learn(experts)
        self.assertEqual([own._adam_steps for own in networks(experts)], [0, 0, 0, 0, 1, 1, 1])
        experts.wake(0)
        experts.remove(0)
        learn(experts)
        self.assertEqual([own._adam_steps for own in networks(experts)], [0, 2, 2, 2])


class OptionsTests(unittest.TestCase):
    def test_a_mixture_goes_over_to_other_options_between_two_lessons(self) -> None:
        ways: tuple[dict[str, Any], ...] = ({"momentum": 0.9}, {"momentum": 0.5, "weight_decay": 0.1}, {}, {"optimizer": "adam"},
                                            {"optimizer": "adam", "betas": (0.8, 0.9)}, {"momentum": 0.3, "nesterov": True})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "team"
            experts = team()
            for options in ways:
                with self.subTest(options=options):
                    learn(experts, 2)
                    experts.save(path)
                    other = ExpertNetwork.load(path, **options)
                    experts.learn_by(**options)
                    # What was learned counts, but not another kind's averages.
                    apart = ExpertNetwork([experts.network(0), experts.network(1)], experts.router(), keep=2, **options)
                    for one in (experts, other, apart):
                        learn(one, 3)
                    self.assertEqual(state(experts), state(other))
                    self.assertEqual(state(experts), state(apart))

    def test_a_mixture_within_keeps_its_own_options(self) -> None:
        experts = around()
        first, second = experts.inner(1), experts.inner(2)
        second.learn_by(optimizer="adam")
        learn(first)
        learn(second, 2)
        self.assertEqual([[own._adam_steps for own in networks(one)] for one in (first, second)], [[0] * 3, [2] * 3])
        experts.learn_by(momentum=0.5)
        learn(second)
        self.assertEqual([own._adam_steps for own in networks(second)], [3] * 3)

    def test_wrong_options_and_waiting_gradients_change_nothing(self) -> None:
        experts, other = team(), team()
        for wrong in ({"momentum": 2.0}, {"credit": "traces"}, {"optimizer": "none"}):
            self.assertRaises(ValueError, experts.learn_by, **wrong)
        experts.rows(INPUTS)
        experts.backward(SIGNALS)
        self.assertRaisesRegex(RuntimeError, "step", experts.learn_by, optimizer="adam")
        experts.step(0.1)
        learn(other)
        self.assertEqual(state(experts), state(other))


class KeptTests(unittest.TestCase):
    def test_a_file_and_a_copy_go_on_where_the_mixture_is(self) -> None:
        for options in ({}, {"momentum": 0.5}, {"optimizer": "adam"}):
            with self.subTest(options=options), TemporaryDirectory() as folder:
                experts = around(**options)
                learn(experts, 3)
                experts.save(Path(folder) / "team")
                experts.inner(1).save(Path(folder) / "inner")
                others = [ExpertNetwork.load(Path(folder) / "team", **options), experts.copy()]
                inner = ExpertNetwork.load(Path(folder) / "inner", **options)
                self.assertEqual((state(inner), inner.usage), (state(experts.inner(1)), experts.inner(1).usage))
                learn(experts, 3)
                for other in others:
                    self.assertNotEqual(state(other), state(experts))
                    learn(other, 3)
                    self.assertEqual((state(other), other.usage), (state(experts), experts.usage))

    def test_a_mixture_in_parts_goes_on_from_there(self) -> None:
        # One of the three experts sleeps.
        experts = ExpertNetwork.load(PARTS / "mixture", networks=[PARTS / "router", PARTS / "experts"], optimizer="adam",
                                     weight_decay=0.01)
        self.assertEqual((experts.usage, experts._part(1).tolist(), len(experts)), ([67, 86, 87], PRICES, 3))
        for number in range(30, 50):
            inputs = array("f", (((7 * place + 5 * number) % 11) / 5.5 - 1 for place in range(8)))
            signals = array("f", (((3 * place + 2 * number) % 7) / 3.5 - 1 for place in range(4)))
            answers = experts.rows(inputs)
            if number == 30:
                self.assert_near(answers, FIRST)
            experts.learn(0.02, signals, rewards=array("f", (-signal * signal for signal in signals)))
        self.assert_near(answers, LAST)
        self.assertEqual(experts.usage, [147, 86, 167])

    def assert_near(self, answers: Sequence[float], others: list[float]) -> None:
        for answer, other in zip(answers, others, strict=True):
            self.assertAlmostEqual(answer, other, places=4)

    def test_parts_that_do_not_fit_together_are_refused_by_name(self) -> None:
        state, router, population = (PARTS / name for name in ("mixture", "router", "experts"))
        for wrong, networks, reason in ((state, [router], "more or fewer"), (state, [], "more or fewer"),
                                        (state, [router, population, router], "more or fewer"),
                                        (state, [population, router], "do not read and answer alike"),
                                        (router, [router, population], "damaged"), (state, [router, state], "damaged"),
                                        (state, [router, PARTS / "nothing"], "could not be read")):
            with self.subTest(networks=networks), self.assertRaisesRegex(ValueError, reason):
                ExpertNetwork.load(wrong, networks=networks)
        self.assertRaises(ValueError, ExpertNetwork.load, state)

    def test_files_that_do_not_fit_are_refused(self) -> None:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "team"
            self.assertRaises(OSError, ExpertNetwork.load, path)
            experts = team()
            experts.save(path)
            path.write_bytes(path.read_bytes()[:-1])
            self.assertRaises(ValueError, ExpertNetwork.load, path)
            experts.rows(INPUTS)
            experts.backward(SIGNALS)
            self.assertRaises(ValueError, experts.save, path)


if __name__ == "__main__":
    unittest.main()
