"""What a call promises to leave alone or to restore, and what a caller keeps, while a network's buffers are live."""

from __future__ import annotations

from array import array
from copy import copy, deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import GLEPopulation, MultilayerGLE, SignalTrainer
from elisa_learn.objectives import Objectives, SquaredError, teach
from elisa_learn.plasticity import Controls, NeuronPlasticity, Protection

if TYPE_CHECKING:
    from collections.abc import Callable

    from elisa_learn._types import Dynamics

    Call = Callable[[MultilayerGLE], object]

TIMING: Dynamics = {"dt": 0.1, "tau_m": 1.0, "tau_r": 0.5}
STEPS, BATCH, INPUTS, OUTPUTS = 3, 2, 3, 2


def values(count: int, seed: int) -> array[float]:
    return array("f", ((place * 37 + seed * 11) % 19 / 16 - 0.5 for place in range(count)))


def frames(width: int, seed: int, *before: int) -> memoryview[float]:
    shape = (*before, STEPS, BATCH, width)
    count = width * STEPS * BATCH * (before[0] if before else 1)
    return memoryview(values(count, seed)).cast("B").cast("f", shape)


SEEN, WANTED = frames(INPUTS, 1), frames(OUTPUTS, 2)


def network(*, momentum: bool = True) -> MultilayerGLE:
    """A network in the middle of its work: it has learned, and its state is not at rest."""
    model = MultilayerGLE.from_widths(BATCH, (INPUTS, 4, OUTPUTS), seed=5)
    model.train(SEEN, WANTED, eta=0.1, momentum=0.9 if momentum else 0.0, **TIMING)
    return model


def learn(model: MultilayerGLE) -> None:
    model.train(SEEN, WANTED, eta=0.2, momentum=0.9, **TIMING)


def refused(call: Call) -> Call:
    def attempt(model: MultilayerGLE) -> None:
        try:
            call(model)
        except (TypeError, ValueError):
            return
        raise AssertionError("the call was not refused")

    return attempt


def saved(model: MultilayerGLE) -> None:
    with TemporaryDirectory() as folder:
        model.save(Path(folder) / "network.json")


def tried(model: MultilayerGLE) -> None:
    """A trial learns apart from the network that it is a trial of."""
    trainer = SignalTrainer(model, **TIMING)
    trial = Controls(trainer, learning_rate=0.1, protection=Protection(trainer)).trial()
    trial.trainer.forward(SEEN)
    trial.trainer.backward(WANTED)
    trial.step()


LEFT_ALONE: dict[str, Call] = {
    "predict": lambda model: model.predict(SEEN, **TIMING),
    "predict from rest": lambda model: model.predict(SEEN, from_rest=True, **TIMING),
    "evaluate": lambda model: model.evaluate(SEEN, WANTED, **TIMING),
    "copy": lambda model: learn(model.copy()),
    "copy.copy of a layer's buffers": lambda model: copy(model.layers[0].weights).__setitem__(0, 9.0),
    "deepcopy": lambda model: learn(deepcopy(model)),
    "deepcopy of a layer": lambda model: deepcopy(model.layers[0]).weights.__setitem__(0, 9.0),
    "with_batch": lambda model: model.with_batch(1).layers[0].weights.__setitem__(0, 9.0),
    "with_time_constants": lambda model: learn(model.with_time_constants(tau_m=[[1.0] * 4, [1.0] * OUTPUTS])),
    "from_state_dict": lambda model: learn(MultilayerGLE.from_state_dict(model.state_dict())),
    "save": saved,
    "Controls.trial": tried,
    "a run of a wrong shape": refused(lambda model: model.train(SEEN, SEEN, eta=0.1, momentum=0.9, **TIMING)),
    "a refused checkpoint": refused(lambda model: model.load_state_dict(
        MultilayerGLE.from_widths(BATCH, (INPUTS, 5, OUTPUTS)).state_dict())),
    "a refused buffer": refused(lambda model: setattr(model.layers[0], "weights", array("f", [1.0]))),
    "teach by a method there is not": refused(lambda model: teach(
        model, SEEN, SquaredError(), eta=0.1, method="none", targets=WANTED, **TIMING)),  # type: ignore[arg-type]
}
KEPT: dict[str, Callable[[MultilayerGLE], Any]] = {
    "state_dict": lambda model: model.state_dict(),
    "a list of slices": lambda model: [layer.weights[:] for layer in model.layers],
    "a part of a buffer": lambda model: model.layers[0].weights[2:5],
    "copy.copy": lambda model: [copy(layer.velocity) for layer in model.layers],
    "deepcopy": lambda model: deepcopy([layer.bias for layer in model.layers]),
    "predict": lambda model: model.predict(SEEN, **TIMING),
}


class RestoringTests(unittest.TestCase):
    def test_what_a_call_leaves_alone(self) -> None:
        for name, call in LEFT_ALONE.items():
            with self.subTest(name):
                model, untouched = network(), network()
                call(model)
                self.assertEqual(model.state_dict(), untouched.state_dict())
                learn(model)
                learn(untouched)
                self.assertEqual(model.state_dict(), untouched.state_dict())

    def test_what_a_caller_keeps_stays_while_training_goes_on(self) -> None:
        for name, taken in KEPT.items():
            with self.subTest(name):
                model = network()
                kept, expected = taken(model), taken(network())
                learn(model)
                self.assertEqual(kept, expected)
                self.assertNotEqual(taken(model), expected)

    def test_teaching_by_dynamics_goes_on_from_where_the_network_was(self) -> None:
        for eta in (0.0, 0.1):
            model, expected = network(momentum=False), network(momentum=False)
            objectives = Objectives(error=SquaredError())
            for _ in range(2):
                trainer = SignalTrainer(expected.copy(), **TIMING)
                loss = objectives.add(trainer.forward(SEEN, fresh=False), trainer.signals, targets=WANTED)
                expected.run(SEEN, memoryview(trainer.signals).cast("B").cast("f", WANTED.shape), eta=eta, **TIMING)
                self.assertEqual(teach(model, SEEN, objectives, eta=eta, method="dynamics", targets=WANTED, **TIMING), loss)
                self.assertEqual(model.state_dict()["layers"], expected.state_dict()["layers"])

    def test_the_other_ways_to_teach_start_from_rest(self) -> None:
        methods: tuple[Any, ...] = ("reverse", "traces", "forward")
        for method in methods:
            with self.subTest(method):
                timing: Dynamics = {"dt": 0.1, "tau_m": 0.1, "tau_r": 0.1}
                model = network(momentum=False)
                rested = model.copy()
                rested.reset_state()
                for one in (model, rested):
                    teach(one, SEEN, SquaredError(), eta=0.1, method=method, targets=WANTED, **timing)
                for layer, other in zip(model.layers, rested.layers):
                    self.assertEqual((layer.weights, layer.bias, layer.soma, layer.rates),
                                     (other.weights, other.bias, other.soma, other.rates))

    def test_the_best_pass_comes_back(self) -> None:
        for optimizer in ("sgd", "adam"):
            passes: list[Any] = []
            model = network(momentum=False)
            history = model.fit(SEEN, WANTED, epochs=6, eta=3.0, optimizer=optimizer, validation=(SEEN, WANTED), patience=6,
                                restore_best=True, callback=lambda epoch, _: passes.append(model.state_dict()), **TIMING)
            assert history.best_epoch is not None
            self.assertEqual(model.state_dict(), passes[history.best_epoch])

    def test_a_population_is_left_alone(self) -> None:
        seen, wanted = frames(INPUTS, 1, 2), frames(OUTPUTS, 2, 2)
        calls: dict[str, Callable[[GLEPopulation], object]] = {
            "predict": lambda some: some.predict(seen, **TIMING),
            "evaluate": lambda some: some.evaluate(seen, wanted, **TIMING),
            "copy": lambda some: some.copy().train(seen, wanted, eta=0.1, **TIMING),
            "network": lambda some: learn(some.network(0)),
        }
        for name, call in calls.items():
            with self.subTest(name):
                some = GLEPopulation.from_widths(2, BATCH, (INPUTS, 4, OUTPUTS), seed=5)
                some.train(seen, wanted, eta=0.1, **TIMING)
                before = some.state_dicts()
                call(some)
                self.assertEqual(some.state_dicts(), before)
                some.train(seen, wanted, eta=0.1, **TIMING)
                self.assertNotEqual(some.state_dicts(), before)

    def test_a_limited_step_is_measured_from_the_weights_before_it(self) -> None:
        moved = []
        for limit in (0.0, 0.01):
            model = network(momentum=False)
            trainer = SignalTrainer(model, **TIMING)
            controls = Controls(trainer, learning_rate=0.5)
            controls.set(update_limit=limit)
            before = [value for layer in model.layers for part in (layer.weights, layer.bias) for value in part[:]]
            trainer.forward(SEEN)
            trainer.backward(WANTED)
            controls.step()
            after = [value for layer in model.layers for part in (layer.weights, layer.bias) for value in part]
            moved.append(sum((new - old) ** 2 for new, old in zip(after, before)) ** 0.5)
        self.assertGreater(moved[0], 0.02)
        self.assertLess(moved[1], moved[0])
        self.assertGreater(moved[1], 0.0)

    def test_the_shares_of_neurons_are_those_of_their_step(self) -> None:
        trainer = SignalTrainer(network(momentum=False), **TIMING)
        neurons = NeuronPlasticity(trainer)
        found = []
        for seen in (SEEN, frames(INPUTS, 7)):
            trainer.forward(seen)
            trainer.backward(WANTED)
            neurons.step(0.1)
            found.append((neurons.shares(0), list(neurons.shares(0))))
        for shares, expected in found:
            self.assertEqual(list(shares), expected)


if __name__ == "__main__":
    unittest.main()
