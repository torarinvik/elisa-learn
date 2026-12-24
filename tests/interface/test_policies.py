"""The Python bindings of the policies against their C header and `PolicyTrainer`. Run it with `make test-library`."""

from __future__ import annotations

import re
import tempfile
import unittest
from array import array
from collections.abc import Mapping
from ctypes import Structure, c_uint64
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING, Any

from elisa_learn import MultilayerGLE, PolicyTrainer
from elisa_learn._gpu_training import _live_rollouts, _live_signals
from elisa_learn._reward import _actor_batch, _environment
from elisa_learn.networks import (
    DenseNetwork,
    NetworkError,
    RolloutLearner,
    _rollout_learner,
)

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics

HEADER = Path(__file__).resolve().parents[2] / "build" / "elisa_learn_policies.h"
KINDS = {
    "uint32_t": "c_uint", "uint32_t *": "LP_c_uint", "const uint32_t *": "LP_c_uint", "uint64_t": "c_ulong",
    "uint64_t *": "LP_c_ulong", "const uint64_t *": "LP_c_ulong", "size_t": "c_ulong", "float *": "LP_c_float",
    "const float *": "LP_c_float", "double": "c_double", "double *": "LP_c_double", "const double *": "LP_c_double",
    "const char *": "c_char_p", "ElisaLearnPolicyRule *": "LP_Rule", "ElisaLearnRolloutRule *": "LP_Rule",
    "ElisaLearnRolloutAims *": "LP_Aims", "ElisaLearnEnvironment *": "c_void_p", "uint8_t *": "c_char_p",
    "ElisaLearnCreditRule *": "LP__Rule", "ElisaLearnCreditBlock *": "LP__Block", "ElisaLearnPractice *": "LP__Practice",
    "ElisaLearnPracticeListener *": "LP_NativeListener",
    "ElisaLearnJudge *": "LP__Judge",
}
# What only C callers use, as Python lends the networks that its own trainers have on a GPU.
OF_C = {"practise_device"}
ROWS, INPUTS, ACTIONS = 5, 3, 2
WIDTHS, ACTIVATIONS = (INPUTS, 6, ACTIONS + 1), ("tanh", "linear")
TIMING: Dynamics = {"dt": 0.1, "tau_m": 0.3, "tau_r": 0.2}
SHAPE, FORMAT, SETTING, UNSTARTED = 1, 7, 11, 30


@unittest.skipUnless(HEADER.is_file(), "run make library")
class HeaderTest(unittest.TestCase):
    @staticmethod
    def declared(header: str, prefix: str) -> dict[str, list[str]]:
        """The types of each function's parameters, by the names that ctypes has for them."""
        return {call: [KINDS[re.sub(r"arg\d+(_len)?$|^const (?=Elisa)", "", part).strip()] for part in parameters.split(", ")]
                for call, parameters in re.findall(rf"^int32_t elisa_learn_{prefix}_(\w+)\((.*)\);$", header, re.MULTILINE)
                if call not in OF_C}

    def agrees(self, prefix: str, signatures: Mapping[str, tuple[Any, ...]], name: str,
               kind: type[Structure]) -> None:
        header = HEADER.read_text()
        self.assertEqual(self.declared(header, prefix), {call: [part.__name__ for part in parts]
                                                         for call, parts in signatures.items()})
        struct = re.search(rf"struct {name} \{{(.*?)\}}", header, re.DOTALL)
        self.assertIsNotNone(struct)
        letters = {"double": "c_double", "float": "c_float", "uint32_t": "c_uint"}
        self.assertEqual([(field, letters[letter]) for letter, field in re.findall(r"(\w+) (\w+);", struct.group(1))],
                         [(field, letter.__name__) for field, letter in kind._fields_])

    def test_bindings_declare_what_the_header_does(self) -> None:
        self.agrees("policy", _actor_batch.SIGNATURES, "ElisaLearnPolicyRule", _actor_batch.Rule)
        rollouts = {**_rollout_learner.SIGNATURES, **_live_rollouts.SIGNATURES}
        self.agrees("rollout", rollouts, "ElisaLearnRolloutAims", _rollout_learner.Aims)
        self.agrees("rollout", rollouts, "ElisaLearnRolloutRule", _rollout_learner.Rule)
        signals = self.declared(HEADER.with_name("elisa_learn_credit.h").read_text(), "credit")
        self.assertEqual({"practise_live": signals["practise_live"]},
                         {call: [part.__name__ for part in parts] for call, parts in _live_signals.SIGNATURES.items()})

    def test_environments_have_the_fields_of_the_header(self) -> None:
        for kind, name in ((_environment.EnvironmentTurn, "Turn"), (_environment._Environment, "Environment"),
                           (_environment._Recording, "Recording")):
            fields = re.search(rf"struct ElisaLearn{name} \{{(.*?)\n\}}", HEADER.read_text(), re.DOTALL).group(1)
            declared = re.findall(r"^ +(?:const )?\w+ \(?(\**)(\w+)", fields, re.MULTILINE)
            self.assertEqual([(field, bool(star)) for star, field in declared],
                             [(field, letter is not c_uint64) for field, letter in kind._fields_])


class RolloutTest(unittest.TestCase):
    def setUp(self) -> None:
        self.draw = Random(4)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def frame(self) -> array[float]:
        return array("f", (self.draw.gauss(0, 1) for _ in range(ROWS * INPUTS)))

    def outcome(self) -> tuple[array, array, list[bool], array]:
        return (array("f", (self.draw.gauss(0, 1) for _ in range(ROWS))), self.frame(),
                [self.draw.random() < 0.1 for _ in range(ROWS)], array("f", (self.draw.uniform(0, 2) for _ in range(ROWS))))

    def test_rollouts_teach_what_a_policy_trainer_does(self) -> None:
        kinds = {"sgd": {}, "momentum": {"momentum": 0.5}, "adam": {"optimizer": "adam"}}
        settings: dict[str, Any]
        for optimizer, settings in kinds.items():
            aims: dict[str, Any]
            for aims in ({}, {"clip": 0.2, "continuing": True, "gamma": 0.9}, {"normalize": False, "entropy": 0.1}):
                with self.subTest(optimizer=optimizer, **aims):
                    model = MultilayerGLE.from_widths(ROWS, WIDTHS, activation="tanh", output_activation="linear", seed=2)
                    trainer = PolicyTrainer(model, **TIMING, seed=7, weight_decay=0.01, **settings, **aims)
                    network = DenseNetwork(ROWS, WIDTHS, ACTIVATIONS, seed=2, optimizer=optimizer)
                    learner = RolloutLearner(network, **TIMING, seed=7, **aims)
                    for steps in (3, 40, 1):
                        first = self.frame()
                        self.assertEqual(learner.start(first), trainer.start(first))
                        for _ in range(steps):
                            rewards, seen, ended, elapsed = self.outcome()
                            self.assertEqual(learner.step(rewards, seen, ended, elapsed=elapsed),
                                             trainer.step(rewards, seen, ended, elapsed=elapsed))
                        self.assertEqual(learner.steps, steps)
                        passes = 3 if "clip" in aims else 1
                        momentum = {} if optimizer == "adam" else {"momentum": settings.get("momentum", 0.0)}
                        self.assertEqual(tuple(learner.learn(0.02, passes=passes, weight_decay=0.01, **momentum)),
                                         tuple(trainer.learn(0.02, passes=passes)))
                    self.assertEqual(network.steps, model._steps)
                    for position, layer in enumerate(model.layers):
                        for name in ("weights", "bias", "soma", "rates"):
                            self.assertEqual(network.part(position, name).tolist(), list(getattr(layer, name)))

    def learner(self, seed: int = 2) -> RolloutLearner:
        return RolloutLearner(DenseNetwork(ROWS, WIDTHS, ACTIVATIONS, seed=seed, optimizer="adam"), **TIMING, seed=7)

    def test_a_saved_rollout_carries_on_in_its_middle(self) -> None:
        learner = self.learner()
        learner.start(self.frame())
        for _ in range(20):
            learner.step(*self.outcome()[:3])
        learner.save(self.folder / "rollout")
        learner.network.save(self.folder / "network")
        resumed = self.learner(seed=3)
        resumed.network = DenseNetwork.load(self.folder / "network")
        resumed.load(self.folder / "rollout")
        self.assertEqual(resumed.steps, 20)
        rewards, seen, ended, _ = self.outcome()
        self.assertEqual(learner.step(rewards, seen, ended), resumed.step(rewards, seen, ended))
        self.assertEqual(learner.learn(0.02), resumed.learn(0.02))
        self.assertEqual(learner.network._cells, resumed.network._cells)
        (self.folder / "rollout").write_bytes(b"nothing")
        with self.assertRaises(NetworkError) as caught:
            learner.load(self.folder / "rollout")
        self.assertEqual(caught.exception.status, FORMAT)

    def test_refusals_say_why(self) -> None:
        learner, silence = self.learner(), array("f", bytes(4 * ROWS))
        cases = [(UNSTARTED, lambda: learner.step(silence, self.frame())), (UNSTARTED, lambda: learner.learn(0.1)),
                 (SHAPE, lambda: learner.start(silence))]
        for status, call in cases:
            with self.assertRaises(NetworkError) as caught:
                call()
            self.assertEqual(caught.exception.status, status)
        learner.start(self.frame())
        with self.assertRaises(NetworkError):
            learner.step(silence, self.frame(), [True] * (ROWS + 1))
        self.assertEqual(learner.steps, 0)
        with self.assertRaises(NetworkError) as caught:
            RolloutLearner(learner.network, **TIMING, gamma=1.5)
        self.assertEqual(caught.exception.status, SETTING)


if __name__ == "__main__":
    unittest.main()
