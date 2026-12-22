"""The Python binding of mixtures against their C header and `ExpertNetwork`. Run it with `make test-library`."""

import re
import tempfile
import unittest
from array import array
from pathlib import Path
from random import Random
from typing import Any

from elisa_learn import MultilayerGLE
from elisa_learn.experts import ExpertNetwork
from elisa_learn.networks import (
    DenseNetwork,
    DensePopulation,
    MixtureLearner,
    NetworkError,
    _mixture_learner,
)

HEADER = Path(__file__).resolve().parents[2] / "build" / "elisa_learn_mixtures.h"
KINDS = {
    "uint32_t": "c_uint", "uint32_t *": "LP_c_uint", "uint64_t": "c_ulong", "uint64_t *": "LP_c_ulong",
    "const uint64_t *": "LP_c_ulong", "size_t": "c_ulong", "float *": "LP_c_float", "const float *": "LP_c_float",
    "double *": "LP_c_double", "const double *": "LP_c_double", "const char *": "c_char_p",
    "ElisaLearnMixtureRule *": "LP_Rule", "ElisaLearnMixtureStep *": "LP_Step",
}
ROWS, INPUTS, OUTPUTS, EXPERTS = 6, 3, 2, 4
WIDTHS, SCORING = (INPUTS, 7, OUTPUTS), (INPUTS, EXPERTS)
SHAPE, FORMAT, UNANSWERED, ASLEEP = 1, 7, 30, 50


@unittest.skipUnless(HEADER.is_file(), "run make library")
class HeaderTest(unittest.TestCase):
    def test_the_binding_declares_what_the_header_does(self) -> None:
        header, found = HEADER.read_text(), {}
        for call, parameters in re.findall(r"^int32_t elisa_learn_mixture_(\w+)\((.*)\);$", header, re.MULTILINE):
            found[call] = [KINDS[re.sub(r"arg\d+(_len)?$", "", part).strip()] for part in parameters.split(", ")]
        self.assertEqual(found, {call: [part.__name__ for part in parts]
                                 for call, parts in _mixture_learner.SIGNATURES.items()})
        letters = {"double": "c_double", "uint32_t": "c_uint"}
        for name, kind in (("Rule", _mixture_learner.Rule), ("Step", _mixture_learner.Step)):
            fields = re.search(rf"struct ElisaLearnMixture{name} \{{(.*?)\}}", header, re.DOTALL)
            self.assertIsNotNone(fields)
            self.assertEqual([(field, letters[letter]) for letter, field in re.findall(r"(\w+) (\w+);", fields.group(1))],
                             [(field, letter.__name__) for field, letter in kind._fields_])


class MixtureTest(unittest.TestCase):
    def setUp(self) -> None:
        self.draw = Random(9)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def normal(self, count: int) -> array:
        return array("f", (self.draw.gauss(0, 1) for _ in range(count)))

    def learner(self, optimizer: str = "sgd", **settings: Any) -> MixtureLearner:
        return MixtureLearner(DenseNetwork(ROWS, SCORING, ("linear",), seed=1, optimizer=optimizer),
                              DensePopulation(EXPERTS, 1, WIDTHS, ("tanh", "linear"), seed=2, optimizer=optimizer),
                              seed=4, **settings)

    def test_mixtures_learn_what_an_expert_network_does(self) -> None:
        kinds: dict[str, dict[str, Any]] = {"sgd": {}, "momentum": {"momentum": 0.5}, "adam": {"optimizer": "adam"}}
        for optimizer, settings in kinds.items():
            for keep in (1, 2, EXPERTS):
                with self.subTest(optimizer=optimizer, keep=keep):
                    aims: dict[str, Any] = {"keep": keep, "price": 0.1, "entropy": 0.02}
                    mixture = self.learner(optimizer, **aims)
                    models = [MultilayerGLE.from_widths(1, WIDTHS, activation="tanh", output_activation="linear", seed=place)
                              for place in range(EXPERTS)]
                    router = MultilayerGLE.from_widths(ROWS, SCORING, output_activation="linear", seed=1)
                    owners = [*((mixture.experts, place, model) for place, model in enumerate(models)),
                              (mixture.router, 0, router)]
                    for owner, place, model in owners:
                        for position, layer in enumerate(model.layers):
                            for name in ("weights", "bias"):
                                owner._part(place, position, name)[:] = array("f", getattr(layer, name))
                    team = ExpertNetwork(models, router, seed=4, weight_decay=0.01, **aims, **settings)
                    momentum = {} if optimizer == "adam" else {"momentum": settings.get("momentum", 0.0)}
                    for lesson in range(20):
                        if lesson == 10 and keep < EXPERTS:
                            team.sleep(1)
                            mixture.sleep(1)
                        inputs, signals, drawn = self.normal(ROWS * INPUTS), self.normal(ROWS * OUTPUTS), lesson % 2 == 1
                        self.assertEqual(mixture.rows(inputs, explore=drawn).tolist(), list(team.rows(inputs, explore=drawn)))
                        self.assertEqual((mixture.chosen, mixture.usage), (team.chosen, team.usage))
                        rewards = self.normal(ROWS) if drawn else None
                        team.learn(0.02, signals, rewards=rewards)
                        mixture.learn(0.02, signals, rewards=rewards, weight_decay=0.01, **momentum)
                    for owner, place, model in owners:
                        for position, layer in enumerate(model.layers):
                            for name in ("weights", "bias"):
                                self.assertEqual(owner._part(place, position, name).tolist(), list(getattr(layer, name)))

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
