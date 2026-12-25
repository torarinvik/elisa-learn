"""The memory of a network belongs to the library, and its layers show live views of it."""

from __future__ import annotations

from array import array
from copy import deepcopy
import gc
import json
from pathlib import Path
import pickle
from typing import TYPE_CHECKING, Any
import unittest
from weakref import ref

from elisa_learn import DenseGLE, GLEPopulation, MultilayerGLE

if TYPE_CHECKING:
    from collections.abc import Callable

BEFORE = Path(__file__).with_name("before_ownership")
TIMING = {"dt": 0.1, "tau_m": 1.0, "tau_r": 1.0}


def values(count: int, seed: int) -> array[float]:
    return array("f", (((place * 37 + seed * 11) % 19 - 9) / 16 for place in range(count)))


def network(batch: int = 2) -> MultilayerGLE:
    return MultilayerGLE.from_widths(batch, (3, 4, 2), seed=5)


def learn(model: MultilayerGLE, **settings: float) -> None:
    model.train([values(6, 1)] * 3, [values(4, 2)] * 3, eta=0.1, **TIMING, **settings)


class OwnershipTests(unittest.TestCase):
    def test_an_assignment_copies_into_the_network_s_memory(self) -> None:
        model = network()
        view, given = model.layers[0].weights, values(12, 3)
        model.layers[0].weights = given
        self.assertIs(model.layers[0].weights, view)
        self.assertEqual(list(view), list(given))
        given[0] = 7.0
        self.assertNotEqual(view[0], 7.0)
        learn(model)
        self.assertNotEqual(list(view), list(values(12, 3)))

    def test_a_change_through_a_view_takes_effect_at_once(self) -> None:
        changed, assigned = network(), network()
        for model in (changed, assigned):
            learn(model)
        changed.layers[0].weights[:] = values(12, 3)
        assigned.layers[0].weights = values(12, 3)
        for model in (changed, assigned):
            learn(model)
        self.assertEqual(changed.state_dict(), assigned.state_dict())

    def test_a_buffer_that_does_not_fit_is_refused_and_changes_nothing(self) -> None:
        model = network()
        before = model.state_dict()
        for given, message in ((values(11, 3), "expects 12 values, received 11"), (array("d", [0.0] * 12), "FP32"),
                               ([0.0] * 12, "FP32"), (array("f"), "cannot be empty")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                model.layers[0].weights = given  # type: ignore[assignment]  # what is refused
        self.assertEqual(model.state_dict(), before)

    def test_a_view_outlives_its_network(self) -> None:
        model = network()
        kept, owner = model.layers[0].weights[2:5], ref(model)
        shown = list(kept)
        del model
        gc.collect()
        self.assertIsNone(owner())
        for seed in range(50):
            network().layers[0].weights[:] = values(12, seed)
        self.assertEqual(list(kept), shown)

    def test_a_view_from_before_new_moments_stays_readable(self) -> None:
        model = network()
        learn(model)
        former = model.layers[0].weights
        shown = list(former)
        learn(model, momentum=0.9)
        self.assertEqual(list(former), shown)
        latest = model.layers[0].weights
        self.assertIsNot(latest, former)
        learned = list(latest)
        former[:] = values(12, 9)
        self.assertEqual(list(latest), learned)
        del model, latest
        gc.collect()
        self.assertEqual(list(former), list(values(12, 9)))

    def test_moments_start_at_zero_and_keep_what_was_learned(self) -> None:
        model = network()
        learn(model)
        before = model.state_dict()
        model._start_moments(("velocity", "second_moment"))
        self.assertFalse(any(model.layers[0].velocity) or any(model.layers[1].second_moment))
        after = model.state_dict()
        self.assertEqual(after["steps"], before["steps"])
        self.assertEqual([entry["weights"] for entry in after["layers"]], [entry["weights"] for entry in before["layers"]])

    def test_a_layer_belongs_to_one_network(self) -> None:
        first, second = network(), network()
        for layers in (first.layers[:1], (first.layers[0], second.layers[1])):
            with self.assertRaisesRegex(ValueError, "belongs to one network"):
                MultilayerGLE(layers)
        alone = MultilayerGLE([deepcopy(first.layers[0])])
        alone.layers[0].weights[0] = 9.0
        self.assertNotEqual(first.layers[0].weights[0], 9.0)
        together = MultilayerGLE(first.layers)
        learn(together, momentum=0.9)
        self.assertIs(together.layers[0].weights, first.layers[0].weights)
        learn(first, momentum=0.9)

    def test_a_layer_of_the_callers_own_kind_is_refused(self) -> None:
        class OwnLayer(DenseGLE):
            pass

        with self.assertRaisesRegex(TypeError, "none of a subclass"):
            MultilayerGLE([OwnLayer.initialized(1, 3, 2)])

    def test_layers_of_a_network_that_is_gone_can_make_another(self) -> None:
        layers = network().layers
        gc.collect()
        self.assertEqual(MultilayerGLE(layers[:1]).layers, layers[:1])

    def test_parts_that_a_layer_gains_move_in_with_the_others(self) -> None:
        model = network()
        learn(model)
        weights = list(model.layers[0].weights)
        model.set_plasticity(0, 0.0)
        learn(model)
        self.assertEqual(list(model.layers[0].weights), weights)
        model.set_plasticity(0, None)
        learn(model)
        self.assertNotEqual(list(model.layers[0].weights), weights)


    def test_networks_of_other_batches_keep_their_own_layout(self) -> None:
        for batch in (2, 5, 1, 2):
            model = network(batch)
            self.assertEqual([len(model.layers[1].soma), len(model.layers[1].feedback)], [2 * batch, 4 * batch])

    def test_a_copy_goes_on_alone_with_all_that_the_network_has(self) -> None:
        model = network()
        learn(model, momentum=0.9)
        model.set_eta_scale(1, 0.25)
        model.set_plasticity(0, 0.5)
        for ready in (False, True):
            with self.subTest(ready=ready):
                other = model.copy()
                self.assertEqual(other.state_dict(), model.state_dict())
                self.assertEqual(other.state_dict(), MultilayerGLE.from_state_dict(model.state_dict()).state_dict())
                before = model.state_dict()
                learn(other, momentum=0.9)
                other.set_eta_scale(0, 0.0)
                self.assertEqual(model.state_dict(), before)
                learn(model, momentum=0.9)
        self.assertIsNot(other.layers[0], model.layers[0])

    def test_a_fit_learns_where_the_network_lies(self) -> None:
        model = network()
        learn(model, momentum=0.9)
        view, room = model.layers[0].weights, model._owned._room.number
        seen: list[list[float]] = []
        saved = model.state_dict()

        def between(epoch: int, _loss: float) -> None:
            seen.append(list(view))
            if epoch == 1:
                # The network gets other memory for a moment, and the fit goes on from what it holds.
                model.load_state_dict(saved)

        reference = MultilayerGLE.from_state_dict(saved)
        settings: dict[str, Any] = {"eta": 0.1, "momentum": 0.9, "reset_each_epoch": False, **TIMING}
        frames = [values(6, 1)] * 3, [values(4, 2)] * 3
        losses = list(model.fit(*frames, epochs=4, callback=between, **settings))
        expected = list(reference.fit(*frames, epochs=2, **settings))
        self.assertEqual(losses, expected * 2)
        self.assertNotEqual(seen[0], seen[1])
        # The fit stays in the memory where it began.
        self.assertEqual(model._owned._room.number, room)
        self.assertEqual(model.state_dict()["layers"], reference.state_dict()["layers"])

    def test_a_fit_learns_with_the_activation_that_a_layer_was_given(self) -> None:
        inputs, targets = [[[0.5, -1.0, 0.25]]] * 3, [[[0.5, -0.25]]] * 3
        losses = []
        for first in ("tanh", "relu"):
            network = MultilayerGLE.from_widths(1, [3, 5, 2], activation=first, seed=7)
            network.layers[0].activation = "relu"
            losses.append(list(network.fit(inputs, targets, epochs=3, dt=0.1, tau_m=0.4, tau_r=0.3, eta=0.05)))
            self.assertEqual(network.copy().layers[0].activation, "relu")
        self.assertEqual(*losses)

    def test_a_checkpoint_without_moments_starts_them_again(self) -> None:
        saved = network().state_dict()
        settings: dict[str, Any] = {"eta": 0.1, "momentum": 0.9, "reset_each_epoch": False, **TIMING}
        frames = [values(6, 1)] * 3, [values(4, 2)] * 3
        model = MultilayerGLE.from_state_dict(saved)
        losses = list(model.fit(*frames, epochs=3, callback=lambda epoch, _: model.load_state_dict(saved), **settings))
        self.assertEqual(losses, losses[:1] * 3)

    def test_the_networks_of_a_population_learn_as_each_would_alone(self) -> None:
        settings: dict[str, Any] = {"eta": 0.1, "momentum": 0.9, "epochs": 3, **TIMING}
        frames = [values(6, 1)] * 3, [values(4, 2)] * 3
        members = [MultilayerGLE.from_widths(2, (3, 4, 2), seed=seed) for seed in (1, 2, 3)]
        alone = [member.copy() for member in members]
        views = [member.layers[0].weights for member in members]
        members[1].set_eta_scale(0, 0.5)
        alone[1].set_eta_scale(0, 0.5)
        seen: list[int] = []
        population = GLEPopulation(members)
        population.fit([frames[0]] * 3, [frames[1]] * 3, callback=lambda epoch, _: seen.append(epoch), **settings)
        self.assertEqual(seen, [0, 1, 2])
        for place, (one, view) in enumerate(zip(alone, views)):
            # Views taken before the population took the network over stay as they were.
            self.assertEqual(list(view), list(one.layers[0].weights))
            one.fit(*frames, **settings)
            self.assertEqual(population.network(place).state_dict(), one.state_dict())

    def test_a_network_that_a_population_has_says_so_and_a_refused_one_stays(self) -> None:
        members = [MultilayerGLE.from_widths(2, (3, 4, 2), seed=seed) for seed in (1, 2)]
        layer, before = members[1].layers[0], members[1].state_dict()
        with self.assertRaisesRegex(ValueError, "network 1 has widths"):
            GLEPopulation([members[1], MultilayerGLE.from_widths(2, (3, 5, 2), seed=1)])
        self.assertEqual(members[1].state_dict(), before)
        population = GLEPopulation(members)
        uses: tuple[Callable[[], object], ...] = (
            lambda: members[1].state_dict(), lambda: members[1].layers, lambda: members[1].copy(), lambda: setattr(members[1], "_steps", 3),
            lambda: deepcopy(members[1]), lambda: pickle.dumps(members[1]), lambda: layer.weights,
            lambda: setattr(layer, "weights", array("f", [0.0]) * 12), lambda: GLEPopulation([members[1]]),
            lambda: MultilayerGLE([layer]))
        for use in uses:
            with self.assertRaisesRegex(RuntimeError, r"network 1 of GLEPopulation\(networks=2.*network\(1\)"):
                use()
        self.assertIsInstance(members[1], MultilayerGLE)
        self.assertIn("network 1 of", repr(members[1]))
        self.assertEqual(population.network(1).state_dict(), before)

    def test_copies_and_pickles_of_a_population_go_on_apart(self) -> None:
        frames = [[values(6, 1)] * 3] * 2, [[values(4, 2)] * 3] * 2
        settings: dict[str, Any] = {"eta": 0.1, "optimizer": "adam", **TIMING}
        population = GLEPopulation(MultilayerGLE.from_widths(2, (3, 4, 2), seed=seed, activation="tanh") for seed in (1, 2))
        population.train(*frames, **settings)
        others = [population.copy(), deepcopy(population), pickle.loads(pickle.dumps(population))]
        before, losses = population.state_dicts(), population.train(*frames, **settings)
        for other in others:
            self.assertEqual(other.state_dicts(), before)
            self.assertEqual(other.train(*frames, **settings), losses)
            self.assertEqual(other.state_dicts(), population.state_dicts())

    def test_a_part_and_moments_gained_together_lie_apart(self) -> None:
        for names in (("velocity",), ("velocity", "second_moment")):
            model = network()
            before = model.state_dict()["layers"]
            model.set_plasticity(0, 0.5)
            model._start_moments(names)
            parts = [getattr(layer, name) for layer in model.layers
                     for name in ("weights", "bias", "soma", "rates", "feedback", "plasticity", *names)]
            for number, part in enumerate(parts):
                part[:] = array("f", [number]) * len(part)
            self.assertEqual([set(part) for part in parts], [{number} if len(part) else set() for number, part in enumerate(parts)])
            self.assertEqual(len(model.layers[0].weights), len(before[0]["weights"]))


class EarlierFilesTests(unittest.TestCase):
    """Files that the package wrote while Python's arrays still held the networks."""

    def check(self, model: MultilayerGLE) -> None:
        expected = json.loads((BEFORE / "next_run.json").read_text())
        rates = model.run([values(6, 7), values(6, 8)], [values(4, 9), values(4, 10)], eta=0.01, momentum=0.9,
                          record_layer=1, **TIMING)
        # Another processor than the one that wrote the files may round the last bit differently.
        for found, wanted in ((rates.cast("B").cast("f"), expected["rates"]),
                              *((layer.weights, weights) for layer, weights in zip(model.layers, expected["weights"]))):
            self.assertEqual(len(found), len(wanted))
            for value, number in zip(found, wanted):
                self.assertAlmostEqual(value, number, places=6)
        self.assertEqual(model.state_dict()["steps"], 4)

    def test_a_checkpoint_goes_on_as_it_would_have(self) -> None:
        self.check(MultilayerGLE.load(BEFORE / "checkpoint.json"))

    def test_a_pickle_goes_on_as_it_would_have(self) -> None:
        self.check(pickle.loads((BEFORE / "network.pickle").read_bytes()))

    def test_a_checkpoint_is_written_as_before(self) -> None:
        checkpoint = json.loads((BEFORE / "checkpoint.json").read_text())
        self.assertEqual(json.loads(json.dumps(MultilayerGLE.load(BEFORE / "checkpoint.json").state_dict())), checkpoint)


if __name__ == "__main__":
    unittest.main()
