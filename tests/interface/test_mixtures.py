"""The Python binding of mixtures against their C header. Run it with `make test-library`."""

from __future__ import annotations

import re
import tempfile
import unittest
from array import array
from pathlib import Path
from random import Random
from typing import Any

from elisa_learn import MultilayerGLE
from elisa_learn.experts import ExpertNetwork, SpecialisingExperts, _tree
from elisa_learn.networks import (
    CompetingMixture,
    DenseNetwork,
    DensePopulation,
    DenseTeam,
    MixtureLearner,
    NetworkError,
    _competing_mixture,
    _mixture_learner,
)
from elisa_learn.objectives import SquaredError

HEADER = Path(__file__).resolve().parents[2] / "build" / "elisa_learn_mixtures.h"
KINDS = {
    "double": "c_double", "const uint32_t *": "LP_c_uint", "ElisaLearnSpecialistRule *": "LP_SpecialistRule",
    "uint32_t": "c_uint", "uint32_t *": "LP_c_uint", "uint64_t": "c_ulong", "uint64_t *": "LP_c_ulong",
    "const uint64_t *": "LP_c_ulong", "size_t": "c_ulong", "float *": "LP_c_float", "const float *": "LP_c_float",
    "double *": "LP_c_double", "const double *": "LP_c_double", "const char *": "c_char_p",
    "ElisaLearnMixtureRule *": "LP_Rule", "ElisaLearnMixtureStep *": "LP_Step",
    "ElisaLearnMixturePractice *": "LP_Practice", "ElisaLearnMixtureContest *": "LP_ContestRule",
}
ROWS, INPUTS, OUTPUTS, EXPERTS = 6, 3, 2, 4
WIDTHS, SCORING = (INPUTS, 7, OUTPUTS), (INPUTS, EXPERTS)
# What experts that differ look like.
DIFFERENT = ((INPUTS, 7, OUTPUTS), (INPUTS, OUTPUTS), (INPUTS, 4, 9, OUTPUTS))
SHAPE, FORMAT, UNANSWERED, ASLEEP = 1, 7, 30, 50
KINDS_OF_DESCENT: dict[str, dict[str, Any]] = {"sgd": {}, "momentum": {"momentum": 0.5}, "adam": {"optimizer": "adam"}}


@unittest.skipUnless(HEADER.is_file(), "run make library")
class HeaderTest(unittest.TestCase):
    def test_the_binding_declares_what_the_header_does(self) -> None:
        header, found = HEADER.read_text(), {}
        for call, parameters in re.findall(r"^int32_t elisa_learn_mixture_(?!tree_)(\w+)\((.*)\);$", header, re.MULTILINE):
            found[call] = [KINDS[re.sub(r"arg\d+(_len)?$|^const (?=Elisa)", "", part).strip()] for part in parameters.split(", ")]
        self.assertEqual(found, {call: [part.__name__ for part in parts]
                                 for call, parts in _mixture_learner.SIGNATURES.items()})
        letters = {"double": "c_double", "float": "c_float", "uint32_t": "c_uint", "uint64_t": "c_ulong"}
        for name, kind in (("MixtureRule", _mixture_learner.Rule), ("MixtureStep", _mixture_learner.Step),
                           ("MixturePractice", _mixture_learner.Practice), ("MixtureContest", _mixture_learner.ContestRule),
                           ("SpecialistRule", _competing_mixture.SpecialistRule)):
            fields = re.search(rf"struct ElisaLearn{name} \{{(.*?)\}}", header, re.DOTALL)
            self.assertIsNotNone(fields)
            self.assertEqual([(field, letters[letter]) for letter, field in re.findall(r"(\w+) (\w+);", fields.group(1))],
                             [(field, letter.__name__) for field, letter in kind._fields_])

    def test_the_arrays_of_a_mixture_are_lent_as_the_header_has_them(self) -> None:
        header = HEADER.read_text()
        letters = {"uint64_t ": "c_ulong", "uintptr_t *": "LP_c_ulong", "uint64_t *": "LP_c_ulong", "uint32_t *": "LP_c_uint",
                   "float *": "LP_c_float", "double *": "LP_c_double", "ElisaLearnLentNetwork ": "LentNetwork"}
        for name, kind in (("LentNetwork", _tree.LentNetwork), ("Mixture", _tree.LentMixture)):
            fields = re.search(rf"struct ElisaLearn{name} \{{(.*?)\}}", header, re.DOTALL)
            self.assertIsNotNone(fields)
            self.assertEqual([(field, letters[letter]) for letter, field in re.findall(r"(\w+ \*?)(\w+);", fields.group(1))],
                             [(field, letter.__name__) for field, letter in kind._fields_])


def shaped(answers: array[float]) -> memoryview[float]:
    """A batch of answers as objectives read them: one time and one step for each row."""
    return memoryview(answers).cast("B").cast("f", (1, len(answers) // OUTPUTS, OUTPUTS))


class MixtureTest(unittest.TestCase):
    def setUp(self) -> None:
        self.draw = Random(9)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def normal(self, count: int) -> array[float]:
        return array("f", (self.draw.gauss(0, 1) for _ in range(count)))

    def learner(self, optimizer: str = "sgd", **settings: Any) -> MixtureLearner:
        return MixtureLearner(DenseNetwork(ROWS, SCORING, ("linear",), seed=1, optimizer=optimizer),
                              DensePopulation(EXPERTS, 1, WIDTHS, ("tanh", "linear"), seed=2, optimizer=optimizer),
                              seed=4, **settings)

    def twin(self, mixture: MixtureLearner, experts: int, **settings: Any) -> ExpertNetwork:
        """An ExpertNetwork, and the same weights in the mixture."""
        team = ExpertNetwork([MultilayerGLE.from_widths(1, WIDTHS, activation="tanh", output_activation="linear", seed=place)
                              for place in range(experts)],
                             MultilayerGLE.from_widths(ROWS, (INPUTS, experts), output_activation="linear", seed=1), seed=4,
                             weight_decay=0.01, **settings)
        for own, other in self.weights(mixture, team):
            own[:] = array("f", other)
        return team

    @staticmethod
    def weights(mixture: MixtureLearner, team: ExpertNetwork) -> list[tuple[memoryview, Any]]:
        networks = [(mixture.router, 0, team.router()),
                    *((mixture.experts, place, team.network(place)) for place in range(len(team)))]
        return [((owner.part(position, name) if owner is mixture.router else owner.part(place, position, name)),
                 getattr(layer, name)) for owner, place, network in networks
                for position, layer in enumerate(network.layers) for name in ("weights", "bias")]

    @staticmethod
    def parts(mixture: MixtureLearner) -> list[tuple[list[Any], str]]:
        """What the router and every expert have learned."""
        router = [(mixture.router.part(0, name).tolist(), name) for name in ("weights", "bias")]
        return router + [(mixture.experts.part(place, layer, name).tolist(), name) for place in range(len(mixture.experts))
                         for layer in range(len(WIDTHS) - 1) for name in ("weights", "bias")]

    @staticmethod
    def momentum(settings: dict[str, Any]) -> dict[str, float]:
        """What the library is told of the momentum: only Adam has one of its own."""
        return {} if "optimizer" in settings else {"momentum": settings.get("momentum", 0.0)}

    def assert_alike(self, mixture: MixtureLearner, team: ExpertNetwork) -> None:
        self.assertEqual(len(mixture.experts), len(team))
        for own, other in self.weights(mixture, team):
            self.assertEqual(own.tolist(), list(other))

    def test_a_fit_is_what_its_batches_would_be(self) -> None:
        objective, examples = SquaredError(), 2 * ROWS - 1
        inputs, targets = self.normal(examples * INPUTS), self.normal(examples * OUTPUTS)
        for explore in (False, True):
            with self.subTest(explore=explore):
                fitted, stepped = (self.learner("adam", keep=2, price=0.1) for _ in range(2))
                losses = fitted.fit(inputs, targets, objective, eta=0.02, epochs=3, explore=explore, shuffled=False)
                for _ in range(3):
                    # The first example fills up the last batch.
                    for places in (range(ROWS), (*range(ROWS, examples), 0)):
                        seen, wanted = (array("f", (value for place in places for value in values[place * width:(place + 1) * width]))
                                        for values, width in ((inputs, INPUTS), (targets, OUTPUTS)))
                        answers, signals = stepped.rows(seen, explore=explore), array("f", bytes(4 * ROWS * OUTPUTS))
                        objective.add(shaped(answers), signals, targets=wanted)
                        rewards = array("f", (-sum((answers[place] - wanted[place]) ** 2 for place in range(row, row + OUTPUTS)) / 2
                                              for row in range(0, ROWS * OUTPUTS, OUTPUTS)))
                        stepped.learn(0.02, signals, rewards=rewards if explore else None)
                self.assertEqual(len(losses), 3)
                self.assertEqual(fitted.usage, stepped.usage)
                for (own, _), (other, _) in zip(self.parts(fitted), self.parts(stepped), strict=True):
                    for one, another in zip(own, other, strict=True):
                        self.assertAlmostEqual(one, another, places=5)

    def test_an_expert_network_ends_in_the_same_weights(self) -> None:
        """In single lessons with and without rewards, with a sleeping expert, and in a fit."""
        settings: dict[str, Any]
        for optimizer, settings in KINDS_OF_DESCENT.items():
            for keep in (1, 2, EXPERTS):
                with self.subTest(optimizer=optimizer, keep=keep):
                    aims: dict[str, Any] = {"keep": keep, "price": 0.1, "entropy": 0.02}
                    mixture = self.learner(optimizer, **aims)
                    team = self.twin(mixture, EXPERTS, **aims, **settings)
                    for lesson in range(20):
                        explore, inputs, signals = lesson % 2 == 1, self.normal(ROWS * INPUTS), self.normal(ROWS * OUTPUTS)
                        if keep < EXPERTS and lesson in (8, 14):
                            for each in (mixture, team):
                                (each.sleep if lesson == 8 else each.wake)(1)
                        self.assertEqual(mixture.rows(inputs, explore=explore).tolist(), team.rows(inputs, explore=explore).tolist())
                        rewards = self.normal(ROWS) if explore else None
                        mixture.learn(0.02, signals, rewards=rewards, weight_decay=0.01, **self.momentum(settings))
                        team.learn(0.02, signals, rewards=rewards)
                        self.assertEqual((mixture.usage, mixture.chosen), (team.usage, team.chosen))
                    inputs, targets = self.normal(4 * ROWS * INPUTS), self.normal(4 * ROWS * OUTPUTS)
                    how: dict[str, Any] = {"eta": 0.02, "epochs": 5, "explore": True, "seed": 7}
                    self.assertEqual(mixture.fit(inputs, targets, SquaredError(), weight_decay=0.01, **how, **self.momentum(settings)),
                                     team.fit(inputs, targets, SquaredError(), batch=ROWS, **how))
                    self.assertEqual(mixture.usage, team.usage)
                    self.assert_alike(mixture, team)
                    # Other settings from lesson to lesson.
                    for decay, momentum in ((0.1, 0.3), (0.0, 0.8), (0.02, 0.0)):
                        other = {} if optimizer == "adam" else {"momentum": momentum}
                        if optimizer != "sgd":
                            team.learn_by(weight_decay=decay, **settings | other)
                        else:
                            other = {}
                            team.learn_by(weight_decay=decay)
                        inputs, signals = self.normal(ROWS * INPUTS), self.normal(ROWS * OUTPUTS)
                        for each in (mixture, team):
                            each.rows(inputs)
                        mixture.learn(0.02, signals, weight_decay=decay, **other)
                        team.learn(0.02, signals)
                        self.assert_alike(mixture, team)

    def test_a_fit_stops_early_and_says_what_is_wrong(self) -> None:
        inputs, targets = self.normal(20 * INPUTS), self.normal(20 * OUTPUTS)
        mixture = self.learner(keep=2)
        self.assertEqual(len(mixture.fit(inputs, targets, SquaredError(), eta=0.01, epochs=9, patience=1, min_delta=1e9)), 2)
        with self.assertRaises(NetworkError) as caught:
            mixture.fit(inputs, targets[:-1], SquaredError(), eta=0.01)
        self.assertEqual(caught.exception.status, SHAPE)
        with self.assertRaises(FloatingPointError):
            mixture.fit(array("f", [float("nan")]) * len(inputs), targets, SquaredError(), eta=0.01)
        with self.assertRaises(ValueError):
            mixture.fit(inputs, targets, SquaredError(), eta=0.01, epochs=0)

    def differing(self, optimizer: str) -> list[DenseNetwork]:
        return [DenseNetwork(1, shape, ("tanh",) * (len(shape) - 2) + ("linear",), seed=place, optimizer=optimizer)
                for place, shape in enumerate(DIFFERENT)]

    def test_a_team_keeps_its_networks(self) -> None:
        networks = self.differing("adam")
        inputs = self.normal(INPUTS)
        before = [list(network.predict(inputs, tau_m=1.0, tau_r=1.0, dt=1.0).cast("B").cast("f")) for network in networks]
        team = DenseTeam(networks)
        self.assertEqual((len(team), list(team), team[1]), (len(DIFFERENT), networks, networks[1]))
        self.assertEqual(before, [list(network.predict(inputs, tau_m=1.0, tau_r=1.0, dt=1.0).cast("B").cast("f"))
                                  for network in networks])
        networks[2].part(0, "weights")[0] = 7.0
        self.assertEqual(team.part(2, 0, "weights")[0], 7.0)
        networks[1].save(self.folder / "one")
        again = DenseNetwork.load(self.folder / "one")
        self.assertEqual((again.widths, again.part(0, "weights")), (networks[1].widths, networks[1].part(0, "weights")))
        for wrong in ([], [networks[0], networks[0]]):
            with self.assertRaisesRegex(ValueError, "each of them once"):
                DenseTeam(wrong)

    def test_competing_experts_of_different_shapes_are_copied_and_taken_out(self) -> None:
        mixture = MixtureLearner(DenseNetwork(ROWS, (INPUTS, len(DIFFERENT)), ("linear",)), self.differing("sgd"))
        for expert in range(len(DIFFERENT)):
            mixture.experts[expert].part(0, "bias")[0] = expert + 1.0
        growing = CompetingMixture(mixture, candidates=1, most=5)
        growing._follow(3, 1)
        self.assertEqual([one.widths for one in growing.mixture.experts], [*DIFFERENT, DIFFERENT[1]])
        growing._follow(2, 0)
        self.assertEqual([one.widths for one in growing.mixture.experts], [*DIFFERENT[1:], DIFFERENT[1]])
        self.assertEqual([one.part(0, "bias")[0] for one in growing.mixture.experts], [2.0, 3.0, 2.0])
        first, copy = growing.mixture.experts[0], growing.mixture.experts[2]
        self.assertNotEqual(first.part(0, "weights"), copy.part(0, "weights"))

    def test_competing_mixtures_grow_as_specialising_experts_do(self) -> None:
        settings: dict[str, Any]
        for optimizer, settings in KINDS_OF_DESCENT.items():
            for candidates in (1, None):
                with self.subTest(optimizer=optimizer, candidates=candidates):
                    mixture = MixtureLearner(DenseNetwork(ROWS, (INPUTS, 2), ("linear",), seed=1, optimizer=optimizer),
                                             DensePopulation(2, 1, WIDTHS, ("tanh", "linear"), optimizer=optimizer),
                                             keep=candidates or 2, seed=4)
                    team = self.twin(mixture, 2, keep=1, **settings)
                    aims: dict[str, Any] = {"good": 1e-3, "most": 4, "gain": 0.1, "idle": 0.05, "settle": 10, "seed": 3}
                    grown = SpecialisingExperts(team, candidates=candidates, **aims)
                    growing = CompetingMixture(mixture, candidates=candidates, **aims)
                    counts = set()
                    for _ in range(200):
                        inputs = self.normal(ROWS * INPUTS)
                        targets = array("f", (abs(inputs[row * INPUTS]) + part for row in range(ROWS) for part in range(OUTPUTS)))
                        self.assertEqual(growing.learn(0.05, inputs, targets, weight_decay=0.01, **self.momentum(settings)),
                                         grown.learn(0.05, inputs, targets))
                        counts.add(len(growing.mixture.experts))
                        self.assertEqual(growing.mixture.usage, team.usage)
                    self.assertGreater(len(counts), 1)
                    self.assert_alike(growing.mixture, team)

    def test_competing_mixtures_take_many_examples_at_once(self) -> None:
        inputs, targets = self.normal(2 * ROWS * INPUTS), self.normal(2 * ROWS * OUTPUTS)
        fitted, taught = (CompetingMixture(self.learner("adam", keep=EXPERTS), most=6, settle=4) for _ in range(2))
        losses = fitted.fit(inputs, targets, eta=0.02, epochs=40, shuffled=False)
        for epoch in range(40):
            lessons = [taught.learn(0.02, inputs[first * INPUTS:(first + ROWS) * INPUTS],
                                    targets[first * OUTPUTS:(first + ROWS) * OUTPUTS]) for first in (0, ROWS)]
            self.assertAlmostEqual(losses[epoch], sum(lessons) / 2)
        self.assertNotEqual(len(fitted.mixture.experts), EXPERTS)
        self.assertEqual(fitted.mixture._state, taught.mixture._state)
        self.assertEqual(self.parts(fitted.mixture), self.parts(taught.mixture))

    def test_a_saved_mixture_carries_on(self) -> None:
        mixture = self.learner("adam", keep=2)
        for _ in range(5):
            mixture.rows(self.normal(ROWS * INPUTS), explore=True)
            mixture.learn(0.02, self.normal(ROWS * OUTPUTS), rewards=self.normal(ROWS))
        mixture.save(self.folder / "mixture")
        mixture.router.save(self.folder / "router")
        mixture.experts.save(self.folder / "experts")
        resumed = MixtureLearner(DenseNetwork.load(self.folder / "router"), DensePopulation.load(self.folder / "experts"),
                                 keep=2)
        resumed.load(self.folder / "mixture")
        self.assertEqual(resumed.usage, mixture.usage)
        inputs, signals, rewards = self.normal(ROWS * INPUTS), self.normal(ROWS * OUTPUTS), self.normal(ROWS)
        for each in (mixture, resumed):
            each.rows(inputs, explore=True)
            each.learn(0.02, signals, rewards=rewards)
        self.assertEqual(mixture.experts._cells, resumed.experts._cells)
        self.assertEqual(mixture.router._cells, resumed.router._cells)
        (self.folder / "mixture").write_bytes(b"nothing")
        with self.assertRaises(NetworkError) as caught:
            mixture.load(self.folder / "mixture")
        self.assertEqual(caught.exception.status, FORMAT)
        self.assertEqual(sum(mixture.usage), 6 * ROWS * 2)

    def test_refusals_say_why(self) -> None:
        mixture = self.learner(keep=3)
        mixture.sleep(0)
        cases = [(UNANSWERED, lambda: mixture.learn(0.1, self.normal(ROWS * OUTPUTS))), (ASLEEP, lambda: mixture.sleep(1)),
                 (SHAPE, lambda: mixture.rows(self.normal(ROWS))), (SHAPE, lambda: self.learner(keep=EXPERTS + 1)),
                 (SHAPE, lambda: self.learner(costs=[1.0]))]
        for status, call in cases:
            with self.assertRaises(NetworkError) as caught:
                call()
            self.assertEqual(caught.exception.status, status)
        with self.assertRaises(IndexError):
            mixture.wake(EXPERTS)


if __name__ == "__main__":
    unittest.main()
