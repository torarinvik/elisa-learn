from __future__ import annotations

from array import array
import contextlib
import io
import json
from math import isclose
import os
from pathlib import Path
from random import Random
from typing import Any
import tempfile
import unittest
from unittest.mock import Mock

from elisa_learn import DenseGLE, GLEPopulation, MultilayerGLE, reduce_on_plateau, warmup
from elisa_learn._gpu_training._gpu import DeviceFrames


DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
WIDTHS = (3, 5, 4, 2)
BATCH, STEPS, NETWORKS = 4, 6, 5
OPTIONS: dict[str, Any] = dict(dt=.25, tau_m=2., tau_r=1., eta=.05)


def network(seed: int) -> MultilayerGLE:
    random = Random(seed)
    return MultilayerGLE(DenseGLE(BATCH, inputs, outputs,
                                  [random.uniform(-.5, .5) for _ in range(inputs * outputs)])
                         for inputs, outputs in zip(WIDTHS, WIDTHS[1:]))


def there(member: MultilayerGLE) -> MultilayerGLE:
    """The network on the device that these tests run on."""
    return MultilayerGLE.from_state_dict(member.state_dict(), device=DEVICE)


def chunks(seed: int, width: int) -> list[list[list[list[float]]]]:
    random = Random(seed)
    return [[[[random.uniform(-1., 1.) for _ in range(width)] for _ in range(BATCH)]
             for _ in range(STEPS)] for _ in range(NETWORKS)]


class PopulationTests(unittest.TestCase):
    def test_each_network_trains_as_it_would_alone(self) -> None:
        for options in (OPTIONS, dict(OPTIONS, weight_decay=.3)):
            with self.subTest(options=options):
                self.check_each_network_trains_as_it_would_alone(options)

    def check_each_network_trains_as_it_would_alone(self, options: dict[str, Any]) -> None:
        inputs, targets = chunks(1, WIDTHS[0]), chunks(2, WIDTHS[-1])
        population = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        alone = [network(seed) for seed in range(NETWORKS)]
        for _ in range(3):
            together = population.train(inputs, targets, **options)
            apart = [member.train(chunk, target, **options)
                     for member, chunk, target in zip(alone, inputs, targets)]
            self.assertEqual(len(together), NETWORKS)
            for actual, expected in zip(together, apart):
                self.assertTrue(isclose(actual, expected, rel_tol=1e-5, abs_tol=1e-7), (actual, expected))
        for checkpoint, member in zip(population.state_dicts(), alone):
            for actual, expected in zip(checkpoint["layers"], member.state_dict()["layers"]):
                for field in ("weights", "bias", "rates", "errors", "feedback"):
                    for x, y in zip(actual[field], expected[field]):
                        self.assertTrue(isclose(x, y, rel_tol=1e-4, abs_tol=1e-6), (field, x, y))

    def trained_apart(self, **options: Any) -> list[MultilayerGLE]:
        """Networks of which each has learned for longer than the one before."""
        members = [network(seed) for seed in range(NETWORKS)]
        for position, (member, *lesson) in enumerate(zip(members, chunks(1, WIDTHS[0]), chunks(2, WIDTHS[-1]))):
            for _ in range(position):
                member.train(*lesson, **options)
        return members

    def test_networks_that_have_trained_apart_go_on_as_they_would_alone(self) -> None:
        """Adam's corrections and the noise of the backward weights follow how many steps a network has taken."""
        options = dict(OPTIONS, optimizer="adam", pal_noise=.1, pal_rate=.05, pal_seed=3)
        population = GLEPopulation(self.trained_apart(**options), device=DEVICE)
        alone = [there(member) for member in self.trained_apart(**options)]
        lessons = chunks(1, WIDTHS[0]), chunks(2, WIDTHS[-1])
        for _ in range(2):
            self.assertEqual(population.train(*lessons, **options),
                             tuple(one.train(*lesson, **options) for one, *lesson in zip(alone, *lessons)))
        self.assertEqual(population.state_dicts(), [one.state_dict() for one in alone])
        again = GLEPopulation.from_state_dicts(population.state_dicts(), device=DEVICE)
        self.assertEqual(again.train(*lessons, **options), population.train(*lessons, **options))
        self.assertEqual(again.state_dicts(), population.state_dicts())

    @unittest.skipIf(DEVICE == "cpu", "blocks need a GPU")
    def test_networks_that_have_trained_apart_go_on_in_blocks_as_they_would_alone(self) -> None:
        given, options = dict(OPTIONS, optimizer="adam"), dict(OPTIONS, optimizer="adam", eta=.005, block=3)
        population = GLEPopulation(self.trained_apart(**given), device=DEVICE)
        alone = [there(member) for member in self.trained_apart(**given)]
        lessons = chunks(1, WIDTHS[0]), chunks(2, WIDTHS[-1])
        for _ in range(2):
            self.assertEqual(population.train_blocks(*lessons, **options),
                             tuple(one.train_blocks(*lesson, **options) for one, *lesson in zip(alone, *lessons)))
        self.assertEqual(population.state_dicts(), [one.state_dict() for one in alone])

    def test_a_fit_and_its_files_keep_the_steps_that_each_network_has_taken(self) -> None:
        options = dict(OPTIONS, optimizer="adam", chunk_steps=4, reset_each_epoch=False)
        given = dict(OPTIONS, optimizer="adam")
        lessons = chunks(1, WIDTHS[0]), chunks(2, WIDTHS[-1])
        alone = [there(member) for member in self.trained_apart(**given)]
        apart = [one.fit(*lesson, epochs=3, **options) for one, *lesson in zip(alone, *lessons)]
        with tempfile.TemporaryDirectory() as folder:
            best, kept = os.path.join(folder, "best"), os.path.join(folder, "fit")
            population = GLEPopulation(self.trained_apart(**given), device=DEVICE)
            history = population.fit(*lessons, epochs=3, checkpoint=best, **options)
            self.assertEqual(list(history), list(zip(*apart)))
            self.assertEqual(population.state_dicts(), [one.state_dict() for one in alone])
            self.assertEqual(GLEPopulation.load(best).state_dicts(), population.state_dicts())
            for epochs in (2, 3):
                resumed = GLEPopulation(self.trained_apart(**given), device=DEVICE)
                resumed.fit(*lessons, epochs=epochs, resume=kept, **options)
            self.assertEqual(resumed.state_dicts(), population.state_dicts())

    @unittest.skipUnless(DEVICE == "cpu", "networks on a GPU all keep the same moments")
    def test_a_fit_resumes_whatever_networks_have_learned_with_before(self) -> None:
        lessons = chunks(1, WIDTHS[0]), chunks(2, WIDTHS[-1])
        adam, momentum = {"optimizer": "adam"}, {"momentum": .9}

        def learned(before: tuple[dict[str, Any], ...]) -> GLEPopulation:
            members = [network(seed) for seed in range(NETWORKS)]
            for member, how, *lesson in zip(members, before, *lessons):
                member.train(*lesson, **OPTIONS, **how)
            return GLEPopulation(members)

        for before in ((), (adam,), (momentum,), (adam, {}, momentum), (adam,) * NETWORKS):
            for how in ({}, momentum, adam):
                with self.subTest(before=before, how=how), tempfile.TemporaryDirectory() as folder:
                    settings = dict(OPTIONS, **how, shuffle=True, resume=os.path.join(folder, "fit"))
                    plain = dict(settings, resume=None)
                    whole, resumed = learned(before), learned(before)
                    losses = whole.fit(*lessons, epochs=4, **plain)
                    learned(before).fit(*lessons, epochs=2, **settings)
                    self.assertEqual(list(resumed.fit(*lessons, epochs=4, **settings)), list(losses))
                    self.assertEqual(resumed.state_dicts(), whole.state_dicts())
                    # What they learn with later starts at the same place too.
                    onward = [population.fit(*lessons, epochs=2, **OPTIONS, **momentum) for population in (whole, resumed)]
                    self.assertEqual(list(onward[1]), list(onward[0]))
                    self.assertEqual(resumed.state_dicts(), whole.state_dicts())

    def test_networks_that_share_layers_are_refused(self) -> None:
        first = network(0)
        before = first.state_dict()
        with self.assertRaisesRegex(ValueError, "share layers"):
            GLEPopulation([first, first], device=DEVICE)
        self.assertEqual(first.state_dict(), before)

    def test_networks_that_learned_in_different_ways_go_on_as_they_would_alone(self) -> None:
        """A network that has no moments starts them where the others have some, and each counts its own Adam steps."""
        ways: tuple[dict[str, Any], ...] = ({}, {"momentum": .9}, {"momentum": .8, "nesterov": True}, {"optimizer": "adam"})
        options = dict(OPTIONS, eta=.01)
        lessons = chunks(1, WIDTHS[0])[:len(ways)], chunks(2, WIDTHS[-1])[:len(ways)]

        def learned() -> list[MultilayerGLE]:
            members = [network(seed) for seed in range(len(ways))]
            for place, (member, how) in enumerate(zip(members, ways)):
                for _ in range(place + 1):
                    member.train(lessons[0][place], lessons[1][place], **options, **how)
            return members

        for how in ways:
            with self.subTest(how=how):
                population, alone = GLEPopulation(learned(), device=DEVICE), [there(member) for member in learned()]
                for _ in range(10):
                    together = population.train(*lessons, **options, **how)
                    apart = tuple(one.train(*lesson, **options, **how) for one, *lesson in zip(alone, *lessons))
                    self.assertEqual(together, apart)
                found, wanted = population.state_dicts(), [one.state_dict() for one in alone]
                self.assertEqual([(state["steps"], state.get("adam_steps", 0)) for state in found],
                                 [(state["steps"], state.get("adam_steps", 0)) for state in wanted])
                for mine, theirs in zip(found, wanted):
                    for layer, other in zip(mine["layers"], theirs["layers"]):
                        self.assertEqual({name: layer[name] for name in ("weights", "bias", "rates", "errors")},
                                         {name: other[name] for name in ("weights", "bias", "rates", "errors")})

    @unittest.skipIf(DEVICE == "cpu", "blocks need a GPU")
    def test_a_curvature_steps_networks_that_learned_in_different_ways_as_alone(self) -> None:
        lessons = chunks(1, WIDTHS[0])[:2], chunks(2, WIDTHS[-1])[:2]

        def learned() -> list[MultilayerGLE]:
            members = [network(seed) for seed in range(2)]
            members[1].train(lessons[0][1], lessons[1][1], **OPTIONS, optimizer="adam")
            return members

        for optimizer in ("gauss_newton", "empirical_fisher"):
            with self.subTest(optimizer):
                population, alone = GLEPopulation(learned(), device=DEVICE), [there(member) for member in learned()]
                options = dict(OPTIONS, optimizer=optimizer, eta=.05, block=3)
                for _ in range(10):
                    together = population.train_blocks(*lessons, **options)
                    apart = tuple(one.train_blocks(*lesson, **options) for one, *lesson in zip(alone, *lessons))
                    self.assertEqual(together, apart)
                self.assertEqual([[layer["weights"] for layer in state["layers"]] for state in population.state_dicts()],
                                 [[layer["weights"] for layer in one.state_dict()["layers"]] for one in alone])
                self.assertEqual([state.get("adam_steps", 0) for state in population.state_dicts()],
                                 [one.state_dict().get("adam_steps", 0) for one in alone])

    def test_networks_of_different_kinds_are_refused_by_name(self) -> None:
        def member(**options: Any) -> MultilayerGLE:
            return MultilayerGLE([DenseGLE.initialized(2, 3, 4, seed=1), DenseGLE.initialized(2, 4, 2, seed=2, **options)])

        kinds: tuple[dict[str, Any], ...] = ({"activation": "tanh"}, {"tau_m": [.5, .6]}, {"backward_initialization": "glorot"})
        for options in kinds:
            with self.subTest(options), self.assertRaisesRegex(ValueError, "layer 1.*network 0.*one by one"):
                GLEPopulation([member(), member(**options)], device=DEVICE)

    def test_a_large_population_reports_each_networks_own_loss(self) -> None:
        """A backend may bring the losses from its device several networks at a time."""
        count, steps = 35, 2
        random = Random(11)
        inputs = [[[[random.uniform(-1., 1.) for _ in range(WIDTHS[0])] for _ in range(BATCH)]
                   for _ in range(steps)] for _ in range(count)]
        targets = [[[[random.uniform(-1., 1.) for _ in range(WIDTHS[-1])] for _ in range(BATCH)]
                    for _ in range(steps)] for _ in range(count)]
        together = GLEPopulation((network(seed) for seed in range(count)), device=DEVICE).train(inputs, targets,
                                                                                                **OPTIONS)
        apart = [network(seed).train(chunk, target, **OPTIONS)
                 for seed, (chunk, target) in enumerate(zip(inputs, targets))]
        self.assertEqual(len(together), count)
        self.assertEqual(len(set(apart)), count)
        for position, (actual, expected) in enumerate(zip(together, apart)):
            self.assertTrue(isclose(actual, expected, rel_tol=1e-5, abs_tol=1e-7), (position, actual, expected))

    def test_packed_buffers_and_checkpoints(self) -> None:
        inputs, targets = chunks(3, WIDTHS[0]), chunks(4, WIDTHS[-1])
        def packed(values: list[list[list[list[float]]]], width: int) -> memoryview[float]:
            flat = array("f", (x for chunk in values for frame in chunk for row in frame for x in row))
            return memoryview(flat.tobytes()).cast("f", (NETWORKS, STEPS, BATCH, width))
        first = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        second = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        nested = first.train(inputs, targets, **OPTIONS)
        buffered = second.train(packed(inputs, WIDTHS[0]), packed(targets, WIDTHS[-1]), **OPTIONS)
        self.assertEqual(nested, buffered)
        resumed = GLEPopulation.from_state_dicts(first.state_dicts(), device=DEVICE)
        for actual, expected in zip(resumed.train(inputs, targets, **OPTIONS),
                                    second.train(inputs, targets, **OPTIONS)):
            self.assertTrue(isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-8))

    def test_evaluate_copy_and_network_leave_the_population_unchanged(self) -> None:
        inputs, targets = chunks(5, WIDTHS[0]), chunks(6, WIDTHS[-1])
        population = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        population.train(inputs, targets, **OPTIONS)
        before = population.state_dicts()
        settings = {name: OPTIONS[name] for name in ("dt", "tau_m", "tau_r")}
        losses = population.evaluate(inputs, targets, **settings)
        self.assertEqual(population.state_dicts(), before)
        # Evaluation is training with learning off, on a copy.
        self.assertEqual(losses, population.copy().train(inputs, targets, **dict(OPTIONS, eta=0.)))
        rested = population.copy()
        rested.reset_state()
        self.assertEqual(population.evaluate(inputs, targets, from_rest=True, **settings),
                         rested.train(inputs, targets, **dict(OPTIONS, eta=0.)))
        last = population.network(-1, device=DEVICE)
        self.assertEqual(last.state_dict(), before[-1])
        last.train(inputs[-1], targets[-1], **OPTIONS)
        self.assertEqual(population.state_dicts(), before)
        with self.assertRaises(IndexError):
            population.network(NETWORKS)

    def test_from_widths_gives_each_network_its_own_seeds(self) -> None:
        population = GLEPopulation.from_widths(3, BATCH, WIDTHS, seed=2, activation="relu", device=DEVICE)
        self.assertEqual(len(population), 3)
        layers = len(WIDTHS) - 1
        expected = [MultilayerGLE.from_widths(BATCH, WIDTHS, seed=2 + network * layers, activation="relu").state_dict()
                    for network in range(3)]
        self.assertEqual(population.state_dicts(), expected)
        with self.assertRaises(ValueError):
            GLEPopulation.from_widths(0, BATCH, WIDTHS)

    def test_predict_matches_each_network_alone_and_leaves_the_population(self) -> None:
        population = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        settings = {name: OPTIONS[name] for name in ("dt", "tau_m", "tau_r")}
        population.train(chunks(13, WIDTHS[0]), chunks(14, WIDTHS[-1]), eta=.05, **settings)
        before = population.state_dicts()
        inputs = chunks(15, WIDTHS[0])
        options: dict[str, Any]
        for options in (dict(), dict(from_rest=True), dict(repeat=2)):
            with self.subTest(options=options):
                predicted = population.predict(inputs, **options, **settings)
                self.assertEqual(len(predicted), NETWORKS)
                for position, rates in enumerate(predicted):
                    alone = population.network(position, device=DEVICE).predict(inputs[position], **options,
                                                                               **settings)
                    self.assertEqual(rates.shape, (STEPS * options.get("repeat", 1), BATCH, WIDTHS[-1]))
                    self.assertEqual(rates.tolist(), alone.tolist())
        self.assertEqual(population.state_dicts(), before)

    def test_repeat_fits_and_evaluates_as_the_expanded_frames_do(self) -> None:
        inputs, targets = chunks(11, WIDTHS[0]), chunks(12, WIDTHS[-1])
        expanded_inputs, expanded_targets = ([[frame for frame in sequence for _ in range(3)] for sequence in values]
                                             for values in (inputs, targets))
        settings = {name: OPTIONS[name] for name in ("dt", "tau_m", "tau_r")}
        compact = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        expanded = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        # Chunks of four steps split a held frame between two calls.
        self.assertEqual(compact.fit(inputs, targets, epochs=2, eta=.05, chunk_steps=4, repeat=3, **settings),
                         expanded.fit(expanded_inputs, expanded_targets, epochs=2, eta=.05, chunk_steps=4, **settings))
        self.assertEqual(compact.state_dicts(), expanded.state_dicts())
        self.assertEqual(compact.evaluate(inputs, targets, repeat=3, **settings),
                         expanded.evaluate(expanded_inputs, expanded_targets, **settings))
        with self.assertRaises(ValueError):
            compact.fit(inputs, targets, epochs=1, eta=.05, repeat=0, **settings)

    def test_fit_shuffles_as_each_network_alone_and_validates_from_rest(self) -> None:
        inputs, targets = chunks(16, WIDTHS[0]), chunks(17, WIDTHS[-1])
        validation = (chunks(18, WIDTHS[0]), chunks(19, WIDTHS[-1]))
        settings = {name: OPTIONS[name] for name in ("dt", "tau_m", "tau_r")}
        population = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        alone = [network(seed).copy(device=DEVICE) for seed in range(NETWORKS)]
        history = population.fit(inputs, targets, epochs=2, eta=.05, shuffle=True, hold=2, seed=5,
                                 validation=validation, **settings)
        histories = [member.fit(inputs[position], targets[position], epochs=2, eta=.05, shuffle=True, hold=2,
                                seed=5, **settings) for position, member in enumerate(alone)]
        self.assertEqual(history, [tuple(losses[epoch] for losses in histories) for epoch in range(2)])
        self.assertEqual(population.state_dicts(), [member.state_dict() for member in alone])
        self.assertEqual(history.validation[-1], population.evaluate(*validation, from_rest=True, **settings))
        self.assertEqual(len(history.validation), 2)
        with self.assertRaises(ValueError):
            population.fit(inputs, targets, epochs=1, eta=.05, shuffle=True, hold=4, **settings)

    def test_fit_stops_after_patience_and_restores_the_best_mean_pass(self) -> None:
        population = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        # The mean validation loss falls to pass 1 and then rises.
        scripted = iter([(.5,) * NETWORKS, (.2,) * NETWORKS, (.1, .9) + (.3,) * (NETWORKS - 2), (.4,) * NETWORKS])
        population.evaluate = Mock(side_effect=scripted)
        states = []
        settings = {name: OPTIONS[name] for name in ("dt", "tau_m", "tau_r")}

        def record(epoch: int, losses: tuple[float, ...]) -> None:
            states.append(population.state_dicts())

        history = population.fit(chunks(20, WIDTHS[0]), chunks(21, WIDTHS[-1]), epochs=6, eta=.05,
                                 validation=(chunks(22, WIDTHS[0]), chunks(23, WIDTHS[-1])), patience=2,
                                 restore_best=True, callback=record, **settings)
        self.assertEqual(len(history), 4)
        self.assertEqual(history.best_epoch, 1)
        self.assertEqual(population.state_dicts(), states[1])
        self.assertNotEqual(states[1], states[3])
        with self.assertRaises(ValueError):
            population.fit(chunks(20, WIDTHS[0]), chunks(21, WIDTHS[-1]), epochs=1, eta=.05, patience=1, **settings)

    def test_a_score_per_network_picks_the_best_mean_pass(self) -> None:
        population = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        # The mean score peaks at pass 1, though one network scores highest at pass 2.
        scripted = iter([(.1,) * NETWORKS, (.6,) * NETWORKS, (.9, .1) + (.5,) * (NETWORKS - 2), (.2,) * NETWORKS])
        states = []
        settings = {name: OPTIONS[name] for name in ("dt", "tau_m", "tau_r")}

        def record(epoch: int, losses: tuple[float, ...]) -> None:
            states.append(population.state_dicts())

        history = population.fit(chunks(20, WIDTHS[0]), chunks(21, WIDTHS[-1]), epochs=6, eta=.05,
                                 score=lambda scored: next(scripted), patience=2, restore_best=True, callback=record,
                                 **settings)
        self.assertEqual(len(history), 4)
        self.assertEqual(history.scores[1], (.6,) * NETWORKS)
        self.assertEqual(history.best_epoch, 1)
        self.assertEqual(population.state_dicts(), states[1])
        with self.assertRaises(ValueError):
            population.fit(chunks(20, WIDTHS[0]), chunks(21, WIDTHS[-1]), epochs=1, eta=.05,
                           score=lambda scored: [1.] * (NETWORKS + 1), **settings)

    def test_min_delta_follows_the_mean_score(self) -> None:
        population = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        # The mean score rises by 0.02 at pass 1, too little to count, and by 0.2 at pass 2.
        scripted = iter([(.5,) * NETWORKS, (.52,) * NETWORKS, (.7, .74) + (.72,) * (NETWORKS - 2)])
        settings = {name: OPTIONS[name] for name in ("dt", "tau_m", "tau_r")}
        history = population.fit(chunks(20, WIDTHS[0]), chunks(21, WIDTHS[-1]), epochs=3, eta=.05,
                                 score=lambda scored: next(scripted), min_delta=.1, **settings)
        self.assertEqual(history.best_epoch, 2)
        with self.assertRaises(ValueError):
            population.fit(chunks(20, WIDTHS[0]), chunks(21, WIDTHS[-1]), epochs=1, eta=.05,
                           score=lambda scored: [1.] * NETWORKS, min_delta=-1., **settings)

    def test_load_state_dicts_takes_checkpoints_of_the_same_shape(self) -> None:
        source = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        source.train(chunks(24, WIDTHS[0]), chunks(25, WIDTHS[-1]), **OPTIONS)
        target = GLEPopulation((network(seed + 10) for seed in range(NETWORKS)), device=DEVICE)
        target.load_state_dicts(source.state_dicts())
        self.assertEqual(target.state_dicts(), source.state_dicts())
        self.assertEqual(target.device, DEVICE)
        for wrong in (source.state_dicts()[:-1], [network(0).with_batch(BATCH + 1).state_dict()] * NETWORKS):
            with self.assertRaises(ValueError):
                target.load_state_dicts(wrong)

    def test_warmup_reports_mean_validation_loss_to_inner_schedule(self) -> None:
        inputs, targets = chunks(9, WIDTHS[0]), chunks(10, WIDTHS[-1])
        population = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        schedule = reduce_on_plateau(.05, patience=1)
        population.evaluate = Mock(return_value=list(range(NETWORKS)))
        population.fit(inputs, targets, epochs=2, schedule=warmup(schedule, 2),
                       validation=(inputs, targets), **OPTIONS)
        self.assertEqual(schedule.best, (NETWORKS - 1) / 2)
        self.assertEqual(schedule.eta, .025)

    def test_fit_saves_each_pass_and_feeds_the_mean_loss_to_a_plateau_schedule(self) -> None:
        inputs, targets = chunks(9, WIDTHS[0]), chunks(10, WIDTHS[-1])
        population = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        schedule = reduce_on_plateau(.05, patience=1)
        settings = {name: OPTIONS[name] for name in ("dt", "tau_m", "tau_r")}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "population.json"
            history = population.fit(inputs, targets, epochs=2, eta=1., schedule=schedule, checkpoint=path,
                                     **settings)
            self.assertEqual(GLEPopulation.load(path, device=DEVICE).state_dicts(), population.state_dicts())
        self.assertEqual(schedule.best, min(sum(losses) / len(losses) for losses in history))

    def test_fit_matches_chunked_training_and_follows_the_schedule(self) -> None:
        inputs, targets = chunks(7, WIDTHS[0]), chunks(8, WIDTHS[-1])
        fitted = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        manual = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        settings = {name: OPTIONS[name] for name in ("dt", "tau_m", "tau_r")}
        seen = []
        history = fitted.fit(inputs, targets, epochs=2, eta=.05, chunk_steps=4,
                             schedule=lambda epoch: .05 / (epoch + 1),
                             callback=lambda epoch, losses: seen.append(epoch), **settings)
        expected = []
        for epoch in range(2):
            manual.reset_state()
            totals = [0.] * NETWORKS
            for start in range(0, STEPS, 4):
                stop = min(start + 4, STEPS)
                losses = manual.train([chunk[start:stop] for chunk in inputs], [chunk[start:stop] for chunk in targets],
                                      eta=.05 / (epoch + 1), **settings)
                totals = [total + loss * (stop - start) for total, loss in zip(totals, losses)]
            expected.append(tuple(total / STEPS for total in totals))
        self.assertEqual(history, expected)
        self.assertEqual(seen, [0, 1])
        self.assertEqual(fitted.state_dicts(), manual.state_dicts())
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            quiet = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE).fit(
                inputs, targets, epochs=2, eta=.05, chunk_steps=4, schedule=lambda epoch: .05 / (epoch + 1),
                verbose=True, **settings)
        self.assertEqual(quiet, history)
        lines = printed.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[1].startswith("epoch 2/2: loss "), lines[1])
        self.assertIn(f"{max(history[1]):.6g} highest", lines[1])
        stopped = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        self.assertEqual(len(stopped.fit(inputs, targets, epochs=3, eta=.05, callback=lambda epoch, losses: False,
                                         **settings)), 1)

    def test_save_and_load_restore_every_network(self) -> None:
        inputs, targets = chunks(9, WIDTHS[0]), chunks(10, WIDTHS[-1])
        population = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        population.train(inputs, targets, **OPTIONS)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "population.json"
            population.save(path)
            restored = GLEPopulation.load(path, device=DEVICE)
            self.assertEqual(restored.state_dicts(), population.state_dicts())
            self.assertEqual(restored.train(inputs, targets, **OPTIONS), population.train(inputs, targets, **OPTIONS))
            path.write_text("[]")
            with self.assertRaisesRegex(ValueError, "does not hold a population"):
                GLEPopulation.load(path)

    def test_files_that_python_wrote_before_the_library_read_them_load(self) -> None:
        written = Path(__file__).parents[1] / "networks" / "written_by_python"
        network, population = json.loads((written / "network.json").read_text()), json.loads((written / "population.json").read_text())
        for device in {"cpu", DEVICE}:
            self.assertEqual(GLEPopulation.load(written / "population.json", device=device).state_dicts(), population["networks"])
        self.assertEqual(MultilayerGLE.load(written / "network.json").state_dict(), network)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "network.json"
            for wrong, said in (({"soma": [float("nan")] * 20}, "no JSON"), ({"soma": [1e300] * 20}, "soma"),
                                ({"bias": [0.0]}, r"layers\[0\]\.bias"),
                                ({"activation": "sine"}, r"layers\[0\]"), ({"tau_m": [0.0] * 5}, "tau_m")):
                path.write_text(json.dumps({**network, "layers": [{**network["layers"][0], **wrong}, *network["layers"][1:]]}))
                with self.assertRaisesRegex(ValueError, said):
                    MultilayerGLE.load(path)
            with self.assertRaises(FileNotFoundError):
                MultilayerGLE.load(Path(folder) / "none.json")

    def test_set_eta_scale_freezes_a_layer_in_every_network(self) -> None:
        inputs, targets = chunks(11, WIDTHS[0]), chunks(12, WIDTHS[-1])
        population = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        alone = [network(seed) for seed in range(NETWORKS)]
        first_layer = -(len(WIDTHS) - 1)
        for scale in (0., 1.):
            population.set_eta_scale(first_layer, scale)
            for member in alone:
                member.set_eta_scale(0, scale)
            before = population.state_dicts()
            together = population.train(inputs, targets, **OPTIONS)
            apart = [member.train(chunk, target, **OPTIONS) for member, chunk, target in zip(alone, inputs, targets)]
            for actual, expected in zip(together, apart):
                self.assertTrue(isclose(actual, expected, rel_tol=1e-5, abs_tol=1e-7), (scale, actual, expected))
            for old, new in zip(before, population.state_dicts()):
                frozen = new["layers"][0]["weights"] == old["layers"][0]["weights"]
                self.assertEqual(frozen, scale == 0., scale)
                self.assertEqual(new["layers"][0].get("eta_scale", 1.), scale)

    def test_chunks_kept_on_the_device_train_as_their_buffers_do(self) -> None:
        inputs, targets = chunks(5, WIDTHS[0]), chunks(6, WIDTHS[-1])
        given = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        kept = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        kept_inputs, kept_targets = kept.to_device(inputs, targets)
        if DEVICE != "cpu":
            self.assertIsInstance(kept_inputs._values, DeviceFrames)
        self.assertEqual(kept_inputs.shape, (NETWORKS, STEPS, BATCH, WIDTHS[0]))
        self.assertEqual(kept_targets.shape, (NETWORKS, STEPS, BATCH, WIDTHS[-1]))
        self.assertEqual(kept_targets.device, DEVICE)
        for _ in range(3):
            expected = given.train(inputs, targets, **OPTIONS)
            actual = kept.train(kept_inputs, kept_targets, **OPTIONS)
            for mine, theirs in zip(actual, expected):
                self.assertTrue(isclose(mine, theirs, rel_tol=1e-6, abs_tol=1e-9), (mine, theirs))
        self.assertEqual(kept.state_dicts(), given.state_dicts())
        # A copy of the same shape on the same device trains on them too.
        self.assertEqual(len(kept.copy().train(kept_inputs, kept_targets, **OPTIONS)), NETWORKS)

    def test_an_evaluation_on_kept_chunks_ends_as_on_their_buffers(self) -> None:
        """A chunk that leaves the weights still, as an evaluation is, runs on kept chunks too: a backend that runs
        such a chunk forward in blocks from host frames takes kept ones step by step, to the same losses, rates,
        errors and feedback."""
        inputs, targets = chunks(7, WIDTHS[0]), chunks(8, WIDTHS[-1])
        given = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        kept = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        kept_inputs, kept_targets = kept.to_device(inputs, targets)
        still: dict[str, Any] = dict(OPTIONS, eta=0.0)
        for _ in range(2):
            expected = given.train(inputs, targets, **still)
            actual = kept.train(kept_inputs, kept_targets, **still)
            for mine, theirs in zip(actual, expected):
                self.assertTrue(isclose(mine, theirs, rel_tol=1e-5, abs_tol=1e-7), (mine, theirs))
        for mine, theirs in zip(kept.state_dicts(), given.state_dicts()):
            for actual, expected in zip(mine["layers"], theirs["layers"]):
                self.assertEqual(actual["weights"], expected["weights"])
                for field in ("rates", "errors", "feedback"):
                    for x, y in zip(actual[field], expected[field]):
                        self.assertTrue(isclose(x, y, rel_tol=1e-4, abs_tol=1e-6), (field, x, y))

    def test_kept_chunks_go_only_to_train_on_a_population_they_fit(self) -> None:
        population = GLEPopulation([network(0), network(1)], device=DEVICE)
        inputs, targets = chunks(1, WIDTHS[0])[:2], chunks(2, WIDTHS[-1])[:2]
        kept_inputs, kept_targets = population.to_device(inputs, targets)
        with self.assertRaisesRegex(TypeError, "both come from to_device"):
            population.train(kept_inputs, targets, **OPTIONS)
        larger = GLEPopulation([network(0), network(1), network(2)], device=DEVICE)
        with self.assertRaisesRegex(ValueError, "does not fit"):
            larger.train(kept_inputs, kept_targets, **OPTIONS)
        with self.assertRaisesRegex(TypeError, "already kept"):
            population.to_device(kept_inputs, kept_targets)
        with self.assertRaisesRegex(TypeError, r"train\(\) only"):
            population.predict(kept_inputs, dt=OPTIONS["dt"], tau_m=OPTIONS["tau_m"], tau_r=OPTIONS["tau_r"])
        if DEVICE != "cpu":
            elsewhere = GLEPopulation([network(0), network(1)])
            with self.assertRaisesRegex(ValueError, "not on the population's"):
                elsewhere.train(kept_inputs, kept_targets, **OPTIONS)

    def test_rejects_mismatched_networks_and_chunks(self) -> None:
        other = MultilayerGLE([DenseGLE(BATCH, 3, 2, [0.] * 6)])
        with self.assertRaisesRegex(ValueError, "share one shape"):
            GLEPopulation([network(0), other], device=DEVICE)
        with self.assertRaisesRegex(ValueError, "at least one"):
            GLEPopulation([], device=DEVICE)
        population = GLEPopulation([network(0), network(1)], device=DEVICE)
        with self.assertRaisesRegex(ValueError, "expects 2 networks"):
            population.train(chunks(1, WIDTHS[0]), chunks(2, WIDTHS[-1]), **OPTIONS)


if __name__ == "__main__":
    unittest.main()
