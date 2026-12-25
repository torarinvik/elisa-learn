"""Blocks on a trainer that the caller holds, through the C functions for it, against the processor's learner."""

from __future__ import annotations

import unittest
from array import array
from ctypes import (
    POINTER,
    Structure,
    addressof,
    byref,
    c_char_p,
    c_double,
    c_float,
    c_int32,
    c_size_t,
    c_uint32,
    c_uint64,
    create_string_buffer,
)
from random import Random
from typing import TYPE_CHECKING, Any

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT
from backends.bare_trainer import NOTHING_RECORDED, BareTrainer
from backends.bare_trainer import BlockPlan as DevicePlan
from elisa_learn import MultilayerGLE
from elisa_learn._library_binding import explained, functions
from elisa_learn.networks import BlockLearner, DenseNetwork
from elisa_learn.networks._block_learner import BlockPlan
from elisa_learn.networks._dense_network import (
    _CELLS,
    _COUNTS,
    _REALS,
    Rule,
    described_counts,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from elisa_learn._types import Activation, Dynamics

BATCH, WIDTHS, STEPS, BLOCK = 3, (5, 7, 3), 24, 6
ACTIVATIONS: tuple[Activation, ...] = ("tanh", "logistic")
TIMING: Dynamics = {"dt": 0.1, "tau_m": 0.4, "tau_r": 0.3}
# How much of the learning rate each layer takes.
SCALES = (0.5, 2.0)
DAMPING, FLOOR, DECAY, BOUND, PROBE_EVERY, PROBE_SEED = 0.3, 0.01, 0.9, 0.005, 2, 5
GAUSS_NEWTON = 1
# Under `BlockProgress::Curved`, of a learner whose device keeps its curvature.
APART = 2


class LiveTrainer(Structure):
    """`ElisaLearnLiveTrainer`."""

    _fields_ = [(name, c_uint64) for name in ("library", "trainer", "layout", "settings", "cells")]


_TRAINER = (POINTER(LiveTrainer), *_COUNTS, *_COUNTS, *_REALS, POINTER(c_uint32), c_size_t, POINTER(Rule), POINTER(BlockPlan))
_LESSONS = (*_CELLS, *_CELLS, *_REALS, POINTER(c_uint32), c_size_t, c_char_p, c_size_t, POINTER(c_uint32))


def followers() -> dict[str, Callable[..., int]]:
    return functions("", {"blocks_follow": (*_TRAINER, *_LESSONS), "sequences_follow": (*_TRAINER, *_REALS, *_LESSONS)}, c_int32)


def lent(values: array[Any], kind: type[Any]) -> tuple[Any, int]:
    return (kind * len(values)).from_buffer(values), len(values)


def frames(seed: int, width: int) -> array[float]:
    draw = Random(seed)
    return array("f", (draw.uniform(-1, 1) for _ in range(STEPS * BATCH * width)))


def weights(network: DenseNetwork) -> list[float]:
    return [value for layer in range(len(ACTIVATIONS)) for part in ("weights", "bias") for value in network.part(layer, part)]


def on_processor(rates: list[float], trust: bool, sequence: int) -> list[float]:
    """The weights after the processor's learner took the lessons."""
    network = DenseNetwork(BATCH, WIDTHS, ACTIVATIONS, seed=1)
    for layer, scale in enumerate(SCALES):
        network.part(layer, "eta_scale")[0] = scale
    learner = BlockLearner(network, block=BLOCK, sequence=sequence, boundary="zero", curvature="gauss_newton", trust=trust,
                           damping=DAMPING, damping_floor=FLOOR, curvature_decay=DECAY, step_bound=BOUND,
                           probe_every=PROBE_EVERY, probe_seed=PROBE_SEED)
    inputs, targets = frames(2, WIDTHS[0]), frames(3, WIDTHS[-1])
    # A sequence at a time, since the learner's rates are those of passes over all of them.
    for number, rate in enumerate(rates):
        taken, wanted = (slice(number * len(values) // len(rates), (number + 1) * len(values) // len(rates))
                         for values in (inputs, targets))
        learner.train(inputs[taken], targets[wanted], rates=[rate], **TIMING)
    return weights(network)


def on_trainer(rates: list[float], trust: bool, sequence: int) -> list[float]:
    """The weights after a trainer on the device did, with the layers as its caller lays them out."""
    model = MultilayerGLE.from_widths(BATCH, WIDTHS, activation=ACTIVATIONS[0], output_activation=ACTIVATIONS[1], seed=1,
                                      device=BLOCK_DEVICE)
    for layer, scale in enumerate(SCALES):
        model.set_eta_scale(layer, scale)
    trainer = BareTrainer(model._gpu)
    settings = DevicePlan(length=BLOCK, supervised=1, record_layer=NOTHING_RECORDED)
    live = LiveTrainer(trainer.library, trainer.handle, addressof(trainer.layout), addressof(settings), trainer.state_count)
    rule = Rule(*TIMING.values(), rates[0])
    plan = BlockPlan(length=BLOCK, sequence=sequence, damping_floor=FLOOR, curvature_decay=DECAY, step_bound=BOUND,
                     curvature=GAUSS_NEWTON, probe_every=PROBE_EVERY, invert_every=1, probe_seed=PROBE_SEED, trust=trust)
    counts, progress = described_counts(BATCH, WIDTHS, [0] * len(ACTIVATIONS)), array("Q", (0, 0, 0, 0, 0, 0, APART, 0))
    losses, settled, message = array("d", bytes(8 * len(rates))), array("I", (0,)), create_string_buffer(1024)
    learner = (*lent(counts, c_uint64), *lent(progress, c_uint64), *lent(array("d", (DAMPING,)), c_double))
    lessons = (*lent(frames(2, WIDTHS[0]), c_float), *lent(frames(3, WIDTHS[-1]), c_float), *lent(losses, c_double))
    status = followers()["sequences_follow" if sequence else "blocks_follow"](
        byref(live), *learner, trainer.ranges, len(trainer.ranges), byref(rule), byref(plan),
        *(lent(array("d", rates), c_double) if sequence else ()), *lessons, *lent(settled, c_uint32), message, len(message), None)
    if status:
        raise RuntimeError(message.value.decode() or explained(status))
    trainer.worked()
    return [value for layer in model.state_dict()["layers"] for part in ("weights", "bias") for value in layer[part]]


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class FollowedTrainer(unittest.TestCase):
    def assert_same_steps(self, rates: list[float], sequence: int) -> None:
        """The trainer's weights move as far as the processor's, each layer at its own share of the rate."""
        first = DenseNetwork(BATCH, WIDTHS, ACTIVATIONS, seed=1)
        started, one_layer = weights(first), (WIDTHS[0] + 1) * WIDTHS[1]
        for trust in (False, True):
            with self.subTest(trust=trust):
                expected, found = (learner(rates, trust, sequence) for learner in (on_processor, on_trainer))
                for layer in (slice(0, one_layer), slice(one_layer, None)):
                    moved = max(abs(end - start) for end, start in zip(expected[layer], started[layer]))
                    self.assertGreater(moved, 1e-3)
                    self.assertLess(max(abs(ours - theirs) for ours, theirs in zip(found[layer], expected[layer])), 0.01 * moved)

    def test_blocks_move_the_weights_as_the_processor_does(self) -> None:
        self.assert_same_steps([1.0], 0)

    def test_sequences_move_the_weights_as_the_processor_does(self) -> None:
        self.assert_same_steps([1.0, 0.5, 1.0, 0.25], BLOCK)


if __name__ == "__main__":
    unittest.main()
