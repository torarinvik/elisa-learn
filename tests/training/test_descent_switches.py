"""Averages belong to the kind of descent that made them: whoever goes on by another one starts with empty ones."""

from __future__ import annotations

import os
import tempfile
import unittest
from array import array
from random import Random
from typing import TYPE_CHECKING, Any

from elisa_learn import GLEPopulation, MultilayerGLE, RowTrainer, SignalTrainer
from elisa_learn.experts import ExpertNetwork
from elisa_learn.networks import BlockLearner
from elisa_learn.networks._native_fit import dense_network_of, networks_of
from elisa_learn.objectives import SquaredError

if TYPE_CHECKING:
    from collections.abc import Callable

    from elisa_learn._types import Checkpoint

    Learner = Callable[[list[Checkpoint], dict[str, Any]], list[Checkpoint]]

DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
BATCH, WIDTHS, STEPS = 3, (4, 5, 2), 6
TIMING: dict[str, Any] = dict(dt=.1, tau_m=.4, tau_r=.3)
ETA = .01
MOMENTUM: dict[str, Any] = {"momentum": .9}
ADAM: dict[str, Any] = {"optimizer": "adam"}
PLAIN: dict[str, Any] = {}


def values(seed: int, *shape: int) -> memoryview[float]:
    size = 1
    for extent in shape:
        size *= extent
    random = Random(seed)
    return memoryview(array("f", [random.gauss(0, 1) for _ in range(size)])).cast("B").cast("f", shape)


FRAMES, WANTED = values(1, STEPS, BATCH, WIDTHS[0]), values(2, STEPS, BATCH, WIDTHS[-1])
ROWS, ANSWERS = values(1, STEPS * BATCH * WIDTHS[0]), values(2, STEPS * BATCH * WIDTHS[-1])


def restored(states: list[Checkpoint], device: str = DEVICE) -> list[MultilayerGLE]:
    return [MultilayerGLE.from_state_dict(state, device=device) for state in states]


def of_one(teach: Callable[[MultilayerGLE, dict[str, Any]], object]) -> Learner:
    def learner(states: list[Checkpoint], how: dict[str, Any]) -> list[Checkpoint]:
        networks = restored(states)
        teach(networks[0], how)
        return [networks[0].state_dict()]
    return learner


def population(states: list[Checkpoint], how: dict[str, Any], *, fit: bool) -> list[Checkpoint]:
    together, count = GLEPopulation(restored(states, "cpu"), device=DEVICE), len(states)
    lessons = values(3, count, STEPS, BATCH, WIDTHS[0]), values(4, count, STEPS, BATCH, WIDTHS[-1])
    if fit:
        together.fit(*lessons, epochs=3, eta=ETA, **TIMING, **how)
    else:
        together.train(*lessons, eta=ETA, **TIMING, **how)
    return together.state_dicts()


def blocks_there(network: MultilayerGLE, how: dict[str, Any]) -> None:
    for _ in range(3):
        network.train_blocks(FRAMES, WANTED, block=2, eta=ETA, boundary="zero", **TIMING, **how)


def blocks(states: list[Checkpoint], how: dict[str, Any]) -> list[Checkpoint]:
    network = restored(states)[0]
    network._start_moments(("velocity", "second_moment"))
    native = dense_network_of(network)
    rule = {"adam": True, "momentum": .9, "second_decay": .999, "epsilon": 1e-8} if how is ADAM else {"adam": False, "momentum": 0., **how}
    BlockLearner(native, block=2).train(FRAMES, WANTED, rates=[ETA] * 3, **TIMING, **rule)
    return [networks_of(native)[0].state_dict()]


def signals(network: MultilayerGLE, how: dict[str, Any]) -> None:
    trainer = SignalTrainer(network, **TIMING, **how)
    for _ in range(3):
        trainer.forward(FRAMES)
        trainer.learn(ETA, WANTED)


def experts(states: list[Checkpoint], how: dict[str, Any], *, by_steps: bool) -> list[Checkpoint]:
    first, second, router = restored(states)
    mixture = ExpertNetwork([first, second], router, keep=2, seed=3, **how)
    if by_steps:
        for _ in range(3):
            mixture.rows(ROWS)
            mixture.learn(ETA, ANSWERS)
    else:
        mixture.fit(ROWS, ANSWERS, SquaredError(), eta=ETA, epochs=3, batch=6)
    return [network.state_dict() for network in (mixture.network(0), mixture.network(1), mixture.router())]


# Every learner that carries averages from step to step, and how many networks it teaches.
LEARNERS: dict[str, tuple[int, Learner]] = {
    "train": (1, of_one(lambda network, how: network.train(FRAMES, WANTED, eta=ETA, **TIMING, **how))),
    "run": (1, of_one(lambda network, how: network.run(FRAMES, WANTED, eta=ETA, **TIMING, **how))),
    "fit": (1, of_one(lambda network, how: network.fit(FRAMES, WANTED, epochs=3, eta=ETA, shuffle=True, **TIMING, **how))),
    "blocks": (1, blocks if DEVICE == "cpu" else of_one(blocks_there)),
    "signals": (1, of_one(signals)),
    "blocks of signals": (1, of_one(lambda network, how: SignalTrainer(network, **TIMING, **how).fit(
        FRAMES, ANSWERS, SquaredError(), eta=ETA, block=3, epochs=3))),
    "population": (3, lambda states, how: population(states, how, fit=False)),
    "fit of a population": (3, lambda states, how: population(states, how, fit=True)),
}
if DEVICE == "cpu":
    LEARNERS |= {
        "rows": (1, of_one(lambda network, how: RowTrainer(network, **how).fit(ROWS, ANSWERS, SquaredError(), eta=ETA, epochs=3))),
        "experts": (3, lambda states, how: experts(states, how, by_steps=False)),
        "experts step by step": (3, lambda states, how: experts(states, how, by_steps=True)),
    }


def emptied(states: list[Checkpoint]) -> list[Checkpoint]:
    """The same networks, which know nothing of how they descended."""
    return [{**{name: value for name, value in state.items() if name != "adam_steps"},
             "layers": [{**layer, **{name: [0.] * len(layer[name]) for name in ("velocity", "second_moment") if name in layer}}
                        for layer in state["layers"]]} for state in states]  # type: ignore[misc]  # built by the names it had


def weights(states: list[Checkpoint]) -> list[Any]:
    return [(layer["weights"], layer["bias"]) for state in states for layer in state["layers"]]


def averages(states: list[Checkpoint]) -> list[Any]:
    """What descent carries on, where a second moment of zeros is as good as none."""
    return [(layer["velocity"], any(layer.get("second_moment", ()))) for state in states for layer in state["layers"]]


class DescentSwitchTests(unittest.TestCase):

    def beginning(self, count: int) -> list[Checkpoint]:
        return [MultilayerGLE.from_widths(BATCH, WIDTHS, seed=seed, activation="tanh").state_dict() for seed in range(count)]

    def test_every_learner_starts_afresh_by_another_descent(self) -> None:
        for name, (count, learn) in LEARNERS.items():
            for first, second in ((MOMENTUM, ADAM), (ADAM, MOMENTUM)):
                with self.subTest(learner=name, first=first):
                    before = learn(self.beginning(count), first)
                    after = learn(before, second)
                    self.assertEqual(after, learn(emptied(before), second))
                    self.assertNotEqual(after, before)
                    # And once more back to where it came from.
                    self.assertEqual(learn(after, first), learn(emptied(after), first))

    def test_plain_descent_leaves_velocities_alone_and_empties_adam(self) -> None:
        for name, (count, learn) in LEARNERS.items():
            for first in (MOMENTUM, ADAM):
                with self.subTest(learner=name, first=first):
                    before = learn(self.beginning(count), first)
                    after, afresh = learn(before, PLAIN), learn(emptied(before), PLAIN)
                    self.assertNotEqual(weights(after), weights(before))
                    self.assertEqual(weights(after), weights(afresh))
                    self.assertEqual(averages(after), averages(before if first is MOMENTUM else emptied(before)))
                    self.assertEqual([state.get("adam_steps", 0) for state in after], [0] * count)

    def test_only_the_networks_of_a_population_that_change_start_afresh(self) -> None:
        for name in ("population", "fit of a population"):
            learn = LEARNERS[name][1]
            for first, second in ((MOMENTUM, ADAM), (ADAM, MOMENTUM)):
                with self.subTest(learner=name, first=first):
                    changing, going_on, new = self.beginning(3)
                    changing, going_on = learn([changing] * 3, first)[0], learn([going_on] * 3, second)[0]
                    self.assertEqual(learn([changing, going_on, new], second), learn([*emptied([changing]), going_on, new], second))
                    self.assertNotEqual(learn([changing, going_on, new], second)[1], learn([changing, *emptied([going_on]), new], second)[1])

    def test_the_same_descent_goes_on_from_its_averages(self) -> None:
        for name, (count, learn) in LEARNERS.items():
            for how in (MOMENTUM, ADAM):
                with self.subTest(learner=name, how=how):
                    before = learn(self.beginning(count), how)
                    self.assertNotEqual(learn(before, how), learn(emptied(before), how))

    def test_adam_after_momentum_does_not_throw_a_network_out(self) -> None:
        network = MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=DEVICE)
        for _ in range(20):
            loss = network.train(FRAMES, WANTED, eta=ETA, **MOMENTUM, **TIMING)
        history = network.fit(FRAMES, WANTED, epochs=5, eta=.001, **ADAM, **TIMING)
        self.assertLess(max(history), 2 * loss)

    def test_a_network_that_only_answers_keeps_its_averages(self) -> None:
        network = MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=DEVICE)
        network.train(FRAMES, WANTED, eta=ETA, **ADAM, **TIMING)
        kept = [(list(layer.velocity), list(layer.second_moment)) for layer in network.layers]
        network.run(FRAMES, WANTED, eta=0., **MOMENTUM, **TIMING)
        network.train(FRAMES, WANTED, eta=0., **TIMING)
        network.predict(FRAMES, **TIMING)
        self.assertEqual([(list(layer.velocity), list(layer.second_moment)) for layer in network.layers], kept)
        self.assertEqual(network.state_dict()["adam_steps"], STEPS)

    def test_files_say_whose_averages_they_hold(self) -> None:
        for first, second in ((MOMENTUM, ADAM), (ADAM, MOMENTUM)):
            network = MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=DEVICE)
            network.train(FRAMES, WANTED, eta=ETA, **first, **TIMING)
            with self.subTest(first=first), tempfile.TemporaryDirectory() as folder:
                network.save(os.path.join(folder, "network"))
                again = MultilayerGLE.load(os.path.join(folder, "network"), device=DEVICE)
                for one in (network, again):
                    one.train(FRAMES, WANTED, eta=ETA, **second, **TIMING)
                self.assertEqual(again.state_dict(), network.state_dict())


if __name__ == "__main__":
    unittest.main()
