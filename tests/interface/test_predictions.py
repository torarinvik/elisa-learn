"""The library's successor predictors against the ones Python trains. Run it with `make test-library`."""

from __future__ import annotations

import re
import unittest
from array import array
from collections.abc import Iterable
from ctypes import (
    Structure,
    byref,
    c_double,
    c_float,
    c_int32,
    c_size_t,
    c_uint32,
    c_uint64,
)
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING, Any

from elisa_learn import SuccessorPredictor
from elisa_learn._library_binding import lent, library
from elisa_learn._prediction import _successor_adaptation
from elisa_learn.networks._native_fit import dense_network_of

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics
    from elisa_learn.networks import DenseNetwork

HEADER = Path(__file__).resolve().parents[2] / "build" / "elisa_learn_predictions.h"
KINDS = {"uint64_t *": "LP_c_ulong", "size_t": "c_ulong", "double *": "LP_c_double", "const char *": "c_char_p"}
TIMING: Dynamics = {"dt": 0.1, "tau_m": 0.3, "tau_r": 0.2}
BATCH, STEPS, INPUTS, ACTIONS, FEATURES = 3, 7, 2, 3, 2
LETTERS = {"Q": c_uint64, "I": c_uint32, "f": c_float, "d": c_double}


class Rule(Structure):
    """`ElisaLearnSuccessorRule`."""

    _fields_ = [(name, c_double) for name in ("dt", "tau_m", "tau_r", "eta", "momentum", "second_decay", "epsilon")] + [
        (name, c_uint32) for name in ("adam", "threads")]


class Plan(Structure):
    """`ElisaLearnSuccessorPlan`."""

    _fields_ = [(name, c_uint64) for name in ("features", "actions", "block", "checkpoint", "passes")] + [
        (name, c_uint32) for name in ("start", "reset", "forward", "reserved")]


def borrowed(values: array[Any]) -> tuple[Any, c_size_t]:
    pointer, count = lent(values, LETTERS[values.typecode], values.typecode)
    return pointer, c_size_t(count)


def learn(network: DenseNetwork, rule: Rule, plan: Plan, arrays: Iterable[array[Any]]) -> float:
    """One call of `elisa_learn_successor_learn`, whose last arrays are the observations and what follows them."""
    call = library().elisa_learn_successor_learn
    call.restype = c_int32
    loss = array("d", (0.0,))
    status = call(*borrowed(network._counts), *borrowed(network._cells), byref(rule), byref(plan),
                  *(part for values in (*arrays, loss) for part in borrowed(values)))
    if status:
        raise ValueError(status)
    return loss[0]


@unittest.skipUnless(HEADER.is_file(), "run make library")
class HeaderTest(unittest.TestCase):
    def test_bindings_declare_what_the_header_does(self) -> None:
        header = HEADER.read_text()
        for name, signature in _successor_adaptation._FILES.items():
            parameters, = re.findall(rf"^int32_t elisa_learn_correction_{name}\((.*)\);$", header, re.MULTILINE)
            kinds = [KINDS[re.sub(r"arg\d+(_len)?$", "", part).strip()] for part in parameters.split(", ")]
            self.assertEqual(kinds, [part.__name__ for part in signature])


class LearningTest(unittest.TestCase):
    def test_library_learns_what_the_predictor_does_bit_for_bit(self) -> None:
        draw = Random(3)
        count = BATCH * STEPS
        observations = array("f", (draw.uniform(-1, 1) for _ in range(count * INPUTS)))
        actions = array("I", (draw.randrange(ACTIONS + 1) for _ in range(count)))
        features = array("f", (draw.uniform(-1, 1) for _ in range(count * FEATURES)))
        none = array("I"), array("Q"), array("I")
        codes = memoryview(actions).cast("B").cast("I", (STEPS, BATCH))
        frames, wanted = (memoryview(values).cast("B").cast("f", (STEPS, BATCH, width))
                          for values, width in ((observations, INPUTS), (features, FEATURES)))
        for descriptors in (None, ((0.0,), (1.0,), (-0.5,))):
            for options in ({"block": 2, "start": True}, {"block": 7, "passes": 3, "reset_each_block": True},
                            {"block": 4, "checkpoint_steps": 3}, {"block": 3, "temporal_credit": "forward"}):
                with self.subTest(descriptors=descriptors, options=options):
                    predictor = SuccessorPredictor(BATCH, INPUTS, (5,), ACTIONS, FEATURES, seed=6,
                                                   action_descriptors=descriptors, **TIMING)
                    train: dict[str, Any] = {"eta": 0.01, "encoded_actions": True, **options}
                    predictor.train_blocks(frames, codes, wanted, **train)
                    native = dense_network_of(predictor.network)
                    rule = Rule(**TIMING, eta=0.01, momentum=0.9, second_decay=0.999, epsilon=1e-8, adam=1)
                    plan = Plan(FEATURES, ACTIONS, options["block"], options.get("checkpoint_steps", 0),
                                options.get("passes", 1), options.get("start", False),
                                options.get("reset_each_block", False), options.get("temporal_credit") == "forward")
                    given = observations, actions, features, *none, predictor._catalog, array("f")
                    self.assertEqual(learn(native, rule, plan, given),
                                     predictor.train_blocks(frames, codes, wanted, **train))
                    expected = dense_network_of(predictor.network)
                    self.assertEqual(native._counts, expected._counts)
                    self.assertEqual(memoryview(native._cells).tobytes(), memoryview(expected._cells).tobytes())


if __name__ == "__main__":
    unittest.main()
