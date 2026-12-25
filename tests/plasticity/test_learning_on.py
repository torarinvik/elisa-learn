"""How freely to learn: neuron by neuron, context by context, and by the hand of another program."""

from __future__ import annotations

from array import array
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import MultilayerGLE, RowTrainer, SignalTrainer, _cpu
from elisa_learn.exploration import LearningProgress
from elisa_learn.objectives import SquaredError
from elisa_learn.plasticity import (ContextAdapters, Controls, LearnedPlasticity, NeuronPlasticity,
                                                 PlasticityRegulator, Protection, TraceTimescales)

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics

INSTANT: Dynamics = {"dt": 0.1, "tau_m": 0.1, "tau_r": 0.1}


def network(*widths: int, batch: int = 8, seed: int = 3, **options: Any) -> MultilayerGLE:
    return MultilayerGLE.from_widths(batch, widths, seed=seed, **options)


class NeuronTests(unittest.TestCase):
    def test_neurons_that_follow_noise_learn_least(self) -> None:
        generator, trainer = Random(1), RowTrainer(network(3, 2))
        plasticity = NeuronPlasticity(trainer, least=0.1)
        for step in range(200):
            rows = [[generator.gauss(0, 1) for _ in range(3)] for _ in range(8)]
            answers = trainer.rows(array("f", (value for row in rows for value in row)))
            # The first neuron has a target that moves away as it nears it, the second one that means nothing.
            trainer.signals[:] = array("f", (signal for row, answer in zip(rows, answers[::2]) for signal in
                                             (row[0] * (1.0 + 0.1 * step) - answer, generator.gauss(0, 1))))
            trainer.backward()
            plasticity.step(0.05)
        first, second = plasticity.shares(0)
        self.assertGreater(first, 0.9)
        self.assertLess(second, 0.3)
        self.assertEqual(list(trainer.network.layers[0].plasticity)[:6], [first] * 3 + [second] * 3)

    def test_saved_plasticity_goes_on_as_if_it_had_never_stopped(self) -> None:
        trainers = [RowTrainer(network(3, 4, 2)) for _ in range(2)]
        own, other = map(NeuronPlasticity, trainers)
        generator = Random(4)
        with TemporaryDirectory() as folder:
            path = Path(folder, "plasticity")
            for step in range(30):
                rows = array("f", (generator.gauss(0, 1) for _ in range(24)))
                signals = array("f", (generator.gauss(0.3, 1) for _ in range(16)))
                if step == 12:
                    other.save(path)
                    other = NeuronPlasticity.load(path, trainers[1])
                for trainer, plasticity in zip(trainers, (own, other)):
                    trainer.rows(rows)
                    trainer.backward(signals)
                    plasticity.step(0.05)
            self.assertEqual(trainers[0].network.state_dict(), trainers[1].network.state_dict())
            self.assertLess(min(own.shares(0)), 1.0)
            with self.assertRaisesRegex(ValueError, "other layers"):
                NeuronPlasticity.load(path, RowTrainer(network(3, 5, 2)))

    def test_plasticity_refuses_what_it_cannot_follow(self) -> None:
        for settings in ({"rate": 1.0}, {"least": 1.5}, {"full": 0.0}, {"rate": float("nan")}):
            with self.subTest(settings), self.assertRaisesRegex(ValueError, "rate in"):
                NeuronPlasticity(RowTrainer(network(3, 2)), **settings)

    def test_a_step_needs_a_gradient(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "backward"):
            NeuronPlasticity(RowTrainer(network(3, 2))).step(0.1)


class TimescaleTests(unittest.TestCase):
    def block(self, generator: Random) -> tuple[array[float], array[float]]:
        """Cues at random, and signals: for the first neuron at once, and for the second three steps on."""
        cues = [[generator.gauss(0, 1) for _ in range(8)] for _ in range(20)]
        inputs = array("f", (value for row in cues for value in row))
        asked = array("f", (signal for step, row in enumerate(cues) for sample, cue in enumerate(row) for signal in
                            (cue, sum(cues[step - back][sample] for back in range(1, 4)) if step >= 3 else 0.0)))
        return inputs, asked

    def test_every_neuron_finds_how_far_back_it_matters(self) -> None:
        generator = Random(2)
        trainer = SignalTrainer(network(1, 2), **INSTANT, credit="traces", trace_decay=0.5)
        trainer.network.layers[0].weights[:] = array("f", [1.0, 1.0])
        timescales = TraceTimescales(trainer)
        for _ in range(10):
            inputs, asked = self.block(generator)
            trainer.forward(inputs)
            trainer.backward(asked)
            timescales.update()
        now, later = trainer.trace_decays
        self.assertEqual(now, 0.0)
        self.assertGreaterEqual(later, 0.5)

    def test_saved_timescales_go_on_as_if_they_had_never_stopped(self) -> None:
        generator = Random(6)
        trainer = SignalTrainer(network(1, 2), **INSTANT, credit="traces")
        timescales = TraceTimescales(trainer)
        with TemporaryDirectory() as folder:
            path = Path(folder, "timescales")
            for block in range(6):
                inputs, asked = self.block(generator)
                trainer.forward(inputs)
                trainer.backward(asked)
                if block == 3:
                    timescales.save(path)
                    again = TraceTimescales.load(path, trainer)
                timescales.update()
                chosen = trainer.trace_decays
                if block >= 3:
                    again.update()
                    self.assertEqual(trainer.trace_decays, chosen)
            with self.assertRaisesRegex(ValueError, "neurons"):
                TraceTimescales.load(path, SignalTrainer(network(1, 3), **INSTANT, credit="traces"))
        for settings in ({"memory": 1.0}, {"decays": ()}, {"decays": [1.5]}, {"decays": [float("nan")]}):
            with self.subTest(settings), self.assertRaisesRegex(ValueError, "decays in"):
                TraceTimescales(trainer, **settings)

    def test_each_neuron_fades_by_its_own(self) -> None:
        inputs, asked = self.block(Random(3))
        found = []
        for decays in (0.0, 0.9, [0.0, 0.9]):
            trainer = SignalTrainer(network(1, 2), **INSTANT, credit="traces", trace_decay=decays)
            trainer.forward(inputs)
            trainer.backward(asked)
            found.append(list(trainer._gradients))
        self.assertEqual(found[2], [found[0][0], found[1][1], found[0][2], found[1][3]])

    def test_hidden_layers_have_signals_too(self) -> None:
        trainer = SignalTrainer(network(1, 4, 2), **INSTANT, credit="traces")
        timescales = TraceTimescales(trainer)
        trainer.forward(self.block(Random(4))[0])
        with self.assertRaisesRegex(RuntimeError, "backward"):
            trainer.layer_signals(0)
        trainer.backward(self.block(Random(4))[1])
        timescales.update()
        self.assertEqual(trainer.layer_signals(0).shape, (20, 8, 4))
        self.assertEqual(len(trainer.trace_decays), 6)
        with self.assertRaisesRegex(ValueError, "neurons"):
            trainer.trace_decays = [0.5, 0.5]
        with self.assertRaisesRegex(ValueError, "traces"):
            TraceTimescales(SignalTrainer(network(1, 2), **INSTANT))


class RegulatorTests(unittest.TestCase):
    def test_native_shares_match_each_observation_across_chunks(self) -> None:
        options: dict[str, Any] = dict(low=0.12, preserve=0.07, doubt=0.42, speed=0.13)
        scalar, native = PlasticityRegulator(**options), PlasticityRegulator(**options)
        rng = Random(61)
        for key, errors in (("low", [0.1] * 95), ("noise", [rng.random() for _ in range(205)]),
                            ("low", [float("nan"), 0.8, 0.7] * 60), ("noise", [0.01] * 90)):
            values = array("f", errors)
            expected = [scalar.observe(error, key) for error in values]
            actual = array("d", [0]) * len(values)
            for start, stop in ((0, 49), (49, 50), (50, len(values))):
                native.observe_into(memoryview(values)[start:stop], memoryview(actual)[start:stop], key)
            for left, right in zip(actual, expected, strict=True):
                self.assertAlmostEqual(left, right, places=12)
            self.assertAlmostEqual(native.share(key), scalar.share(key), places=12)
            self.assertEqual(native.verdict(key), scalar.verdict(key))
            self.assertEqual(native.progress.count(key), scalar.progress.count(key))
            self.assertAlmostEqual(native.observe(0.08, key), scalar.observe(0.08, key), places=12)

    def test_a_lesson_moves_the_share_once(self) -> None:
        regulator = PlasticityRegulator(low=0.1, preserve=0.0, speed=0.25)
        self.assertEqual(regulator.observe([0.05] * 60), 0.75)
        self.assertEqual(regulator.observe(0.05), 0.5625)

    def test_what_was_learned_goes_on_from_a_file(self) -> None:
        generator, progress = Random(4), LearningProgress()
        regulator, learned = PlasticityRegulator(low=0.2, progress=progress), LearnedPlasticity(progress=progress)

        def lesson(regulator: PlasticityRegulator, learned: LearnedPlasticity, key: str, error: float) -> tuple[object, ...]:
            share = regulator.observe(error, key), regulator.verdict(key), learned.choose(key)
            learned.report(share[2] - error)
            return share

        for step in range(200):
            lesson(regulator, learned, "ab"[step % 2], generator.random() * (step % 2))
        with TemporaryDirectory() as folder:
            for name, part in (("progress", progress), ("regulator", regulator), ("learned", learned)):
                part.save(Path(folder, name))
            other = LearningProgress.load(Path(folder, "progress"), progress.keys)
            again = (PlasticityRegulator.load(Path(folder, "regulator"), progress=other),
                     LearnedPlasticity.load(Path(folder, "learned"), progress=other))
        for step in range(200):
            key, error = "abc"[step % 3], generator.random() * (step % 2)
            self.assertEqual(lesson(*again, key, error), lesson(regulator, learned, key, error))

    def test_trajectory_rejects_bad_output_before_registering_a_context(self) -> None:
        regulator = PlasticityRegulator(low=0.1)
        values = array("f", [0, 1])
        for output in (array("d", [0]), array("f", [0, 0]), memoryview(bytes(16)).cast("d")):
            with self.assertRaises(ValueError):
                regulator.observe_into(values, output, "test")
        regulator.observe_into(array("f"), array("d"), "test")
        self.assertEqual(list(regulator.progress), [])

    def test_scores_go_to_the_choices_they_belong_to(self) -> None:
        """Each choice waits for its score while others are made. Only full steps pay."""
        regulator = LearnedPlasticity(confidence=1.0)
        waiting = [regulator.decide("one"), regulator.decide("two", changed=True)]
        for _ in range(200):
            waiting.append(regulator.decide("one"))
            decision = waiting.pop(0)
            decision.report(decision.settings)
        self.assertEqual(regulator.choose("one"), 1.0)
        regulator.report(1.0)
        with self.assertRaisesRegex(RuntimeError, "already"):
            decision.report(4.0)
        with self.assertRaisesRegex(RuntimeError, "choose"):
            regulator.report(4.0)

    def test_what_learning_calls_for(self) -> None:
        regulator, generator = PlasticityRegulator(low=0.1), Random(5)
        for step in range(900):
            regulator.observe(max(0.05, 1.0 - step / 60) + generator.gauss(0, 0.01), "mastered")
            regulator.observe(abs(generator.gauss(0, 1)), "static")
            regulator.observe(2.0 - step / 500 + generator.gauss(0, 0.01), "learning")
        self.assertAlmostEqual(regulator.share("mastered"), 0.05, delta=0.02)
        self.assertAlmostEqual(regulator.share("static"), 0.3, delta=0.05)
        self.assertGreater(regulator.share("learning"), 0.95)
        self.assertEqual(regulator.verdict("learning"), "learn")
        self.assertEqual(regulator.share("unseen"), 1.0)

    def test_the_right_share_can_be_learned(self) -> None:
        """Full steps pay where the error is large, and none where it is nearly all noise."""
        regulator, generator = LearnedPlasticity(confidence=1.0), Random(6)
        for step in range(200):
            regulator.progress.observe(5.0 - step / 100 + generator.gauss(0, 0.01), "large")
            regulator.progress.observe(abs(generator.gauss(0, 1)), "noise")
        for _ in range(400):
            for key, sign in (("large", 1.0), ("noise", -1.0)):
                regulator.report(sign * regulator.choose(key) + generator.gauss(0, 0.1))
        self.assertEqual([regulator.choose(key) for key in ("large", "noise")], [1.0, 0.0])


class AdapterTests(unittest.TestCase):
    def test_gates_fit_one_network_to_contexts_that_disagree(self) -> None:
        generator = Random(7)
        trainer = RowTrainer(network(2, 16, 1, batch=16))
        kept = [value for layer in trainer.network.layers for value in layer.weights]
        adapters, losses = ContextAdapters(trainer, 3), []
        for _ in range(1500):
            rows = [[generator.uniform(-1, 1) for _ in range(2)] for _ in range(16)]
            contexts = [generator.randrange(2) for _ in rows]
            answers = trainer.rows(array("f", (value for row in rows for value in row)), gates=adapters.gates(contexts))
            trainer.signals[:] = array("f", (row[context] * (1 if context else -1) - answer
                                             for row, context, answer in zip(rows, contexts, answers)))
            losses.append(sum(miss * miss for miss in trainer.signals) / 16)
            trainer.backward()
            adapters.learn(0.3)
        self.assertLess(sum(losses[-50:]) / 50, 0.15 * sum(losses[:50]) / 50)
        self.assertEqual([value for layer in trainer.network.layers for value in layer.weights], kept)
        # The third context was never seen, so it answers as the network does until it starts from another.
        self.assertEqual(set(adapters.tables[0][4:]), {1.0})
        adapters.copy_context(1, 2)
        self.assertEqual(adapters.tables[1][16:32], adapters.tables[1][32:])
        with self.assertRaisesRegex(ValueError, "contexts"):
            adapters.gates([3])

    def test_native_fit_matches_online_credit_without_training_weights(self) -> None:
        inputs = array("f", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
        targets = array("f", [1, 0, -1, 0, 1, 0])
        contexts = array("I", [1, 0, 1, 0, 0, 1])
        trainer = RowTrainer(network(2, 4, 1))
        reference = ContextAdapters(trainer, 3, layers=[0])
        other = RowTrainer(network(2, 4, 1))
        native = ContextAdapters(other, 3, layers=[0])
        before = [(layer.weights[:], layer.bias[:]) for layer in other.network.layers]
        expected = []
        for row in (0, 3):
            gates = reference.gates(contexts[row:row + 3])
            values = trainer.rows(inputs[2 * row:2 * (row + 3)], gates=gates)
            signals = array("f", (targets[row + i] - value for i, value in enumerate(values)))
            expected.append(sum(value * value for value in signals) / 6)
            trainer.backward(signals)
            reference.learn(0.03)
        losses = native.fit(inputs, targets, contexts, SquaredError(), batch=3, eta=0.03)
        self.assertEqual(len(losses), 2)
        for loss, wanted in zip(losses, expected):
            self.assertAlmostEqual(loss, wanted, delta=1e-6 * max(1, wanted))
        self.assertEqual(reference.tables, native.tables)
        self.assertEqual(before, [(layer.weights, layer.bias) for layer in other.network.layers])
        self.assertEqual(other.network._steps, 2)
        self.assertIsNone(other._gradients)

    def test_fit_rejects_invalid_late_context_before_learning(self) -> None:
        trainer = RowTrainer(network(2, 4, 1))
        adapters = ContextAdapters(trainer, 2)
        for contexts in ([0, 0, 0, 2], [0, 1, 1], []):
            with self.assertRaises(ValueError):
                adapters.fit([1, 2] * 4, [1] * 4, contexts, SquaredError(), batch=2, eta=0.1)
            self.assertEqual(trainer.network._steps, 0)
            for table in adapters.tables.values():
                self.assertEqual(set(table), {1.0})

    def test_gated_conflict_measures_acquisition_before_the_final_score(self) -> None:
        from benchmarks.learning.forgetting import BATCH, conflict
        from benchmarks.learning.harness import Meter

        meter = Meter(target=-float("inf"))
        conflict("gates")(meter, seed=5, lessons=101)
        self.assertEqual(meter.reached, 100 * BATCH)
        self.assertGreater(meter.memory, 0)

    def test_packed_gather_matches_mapping_through_learning(self) -> None:
        for layers in (None, [1], [0, 2]):
            with self.subTest(layers=layers):
                trainer = RowTrainer(network(2, 4, 3, 1))
                adapters = ContextAdapters(trainer, 3, layers=layers)
                for table in adapters.tables.values():
                    for index in range(len(table)):
                        table[index] = 0.1 * index
                inputs = [1, 2, 3, 4, 5, 6]
                contexts = [2, 0, 2]
                mapping = adapters.gates(contexts)
                expected = bytes(trainer.rows(inputs, gates=mapping))
                expected_gates = bytes(trainer._packed_gates(mapping, 3))
                packed = adapters.packed_gates(contexts)
                self.assertEqual(bytes(trainer.rows(inputs, gates=packed)), expected)
                self.assertEqual(bytes(trainer._packed_gates(packed, 3)), expected_gates)
                trainer.backward([0.3, -0.7, 0.1])
                adapters.learn(0.17)
                self.assertEqual(bytes(trainer._packed_gates(packed, 3)), expected_gates)

    def test_packed_gates_require_matching_trainer_and_row_count(self) -> None:
        trainer = RowTrainer(network(2, 4, 1))
        other = RowTrainer(network(2, 4, 1))
        adapters = ContextAdapters(trainer, 2)
        gates = adapters.packed_gates([0])
        with self.assertRaisesRegex(ValueError, "trainer"):
            other.rows([1, 2], gates=gates)
        with self.assertRaisesRegex(ValueError, "row count"):
            trainer.rows([1, 2, 3, 4], gates=gates)
        for invalid in ([], [0, 2]):
            with self.assertRaisesRegex(ValueError, "contexts"):
                adapters.packed_gates(invalid)
        # The contexts of the last call that fit are still the ones that learn.
        trainer.rows([1, 2], gates=gates)
        trainer.backward([1])
        adapters.learn(0.1)
        self.assertNotEqual(set(adapters.tables[0][:2]), {1.0})

    def test_packed_credit_matches_individual_updates_for_selected_layers(self) -> None:
        trainer = RowTrainer(network(2, 4, 3, 1))
        adapters = ContextAdapters(trainer, 3, layers=[0, 2])
        contexts = array("I", [2, 0, 2])
        trainer.rows([1, 2, 3, 4, 5, 6], gates=adapters.gates(contexts))
        trainer.backward([0.3, -0.7, 0.1], over=7)
        original = bytes(trainer._gate_signals)
        expected = {layer: array("f", table) for layer, table in adapters.tables.items()}
        for layer, table in expected.items():
            asked = trainer.gate_signals(layer)
            _cpu.scale_values(asked, 0.17 / len(contexts))
            self.assertTrue(_cpu.put_back_rows(asked, contexts, 1, array("f"), table))
        adapters.learn(0.17)
        self.assertEqual(adapters.tables, expected)
        self.assertEqual(bytes(trainer._gate_signals), original)

    def test_signal_trainer_uses_current_table_and_preserves_other_contexts(self) -> None:
        trainer = SignalTrainer(network(2, 3, 1, batch=2), **INSTANT)
        adapters = ContextAdapters(trainer, 2, layers=[0])
        with self.assertRaises(TypeError):
            adapters.tables[0] = array("f", [2.0]) * 4  # type: ignore[index]  # tables are written into, not replaced
        adapters.tables[0][:] = array("f", [2.0]) * 4
        trainer.forward(array("f", [1, 2, 3, 4]), gates=adapters.gates([1, 1]))
        trainer.backward(array("f", [1, 1]))
        adapters.learn(0.1)
        self.assertEqual(list(adapters.tables[0][:2]), [2, 2])
        self.assertNotIn(2.0, adapters.tables[0][2:])

    def test_invalid_context_copy_cannot_resize_tables(self) -> None:
        adapters = ContextAdapters(RowTrainer(network(2, 4, 1)), 2)
        before = {layer: array("f", table) for layer, table in adapters.tables.items()}
        for source, target in ((-1, 0), (0, -1), (2, 0), (0, 2)):
            with self.assertRaises(ValueError):
                adapters.copy_context(source, target)
            self.assertEqual(adapters.tables, before)

    def test_adapters_go_on_from_a_file(self) -> None:
        inputs, targets, contexts = array("f", range(12)), array("f", [1, 0, -1, 0, 1, 0]), [1, 0, 1, 0, 0, 1]
        trainer = RowTrainer(network(2, 4, 1))
        for layers in (None, [1]):
            whole = ContextAdapters(trainer, 3, layers=layers)
            whole.fit(inputs, targets, contexts, SquaredError(), batch=3, eta=0.03)
            with TemporaryDirectory() as folder:
                path = Path(folder, "gates")
                whole.save(path)
                loaded = ContextAdapters.load(path, trainer)
                with self.assertRaisesRegex(ValueError, "other layers"):
                    ContextAdapters.load(path, RowTrainer(network(2, 5, 1)))
            for adapters in (whole, loaded):
                adapters.fit(inputs, targets, contexts, SquaredError(), batch=3, eta=0.03)
            self.assertEqual(loaded.tables, whole.tables)
            self.assertEqual(set(loaded.tables), {0, 1} if layers is None else {1})

    def test_fit_refuses_inputs_that_are_no_numbers_before_learning(self) -> None:
        trainer = RowTrainer(network(2, 4, 1))
        adapters = ContextAdapters(trainer, 2)
        with self.assertRaisesRegex(ValueError, "after 0 of 2"):
            adapters.fit([1, 2, float("nan"), 4], [1, 1], [0, 1], SquaredError(), batch=1, eta=0.1)
        self.assertEqual({value for table in adapters.tables.values() for value in table}, {1.0})
        # A target that is no number is a missing one.
        self.assertEqual(adapters.fit([1, 2], [float("nan")], [0], SquaredError(), batch=1, eta=0.1)[0], 0.0)

    def test_fit_stops_at_an_answer_that_is_no_number_and_keeps_what_came_before(self) -> None:
        trainer = RowTrainer(network(1, 2, 1, activation="linear"))
        first, second = trainer.network.layers
        first.weights[:], second.weights[:] = array("f", [2, -2]), array("f", [1, 1])
        adapters = ContextAdapters(trainer, 2)
        # The second input drives the hidden neurons to opposite infinities.
        with self.assertRaisesRegex(ValueError, "after 1 of 2"):
            adapters.fit([1, 3e38], [1, 1], [0, 1], SquaredError(), batch=1, eta=0.1)
        self.assertNotIn(1.0, adapters.tables[1][:2])
        self.assertEqual(set(adapters.tables[1][2:]), {1.0})
        self.assertEqual(trainer.network._steps, 1)

    def test_credit_must_match_context_batch_before_updating(self) -> None:
        trainer = RowTrainer(network(2, 4, 1))
        adapters = ContextAdapters(trainer, 2)
        trainer.rows([1, 2, 3, 4], gates=adapters.gates([0, 1]))
        trainer.backward([1, 1])
        adapters.gates([0])
        with self.assertRaisesRegex(ValueError, "gate signals"):
            adapters.learn(0.1)
        for table in adapters.tables.values():
            self.assertEqual(set(table), {1.0})

    def test_only_the_layers_named_adapt(self) -> None:
        adapters = ContextAdapters(RowTrainer(network(2, 4, 1)), 2, layers=[-1])
        self.assertEqual(list(adapters.tables), [1])


class ControlTests(unittest.TestCase):
    def learn(self, controls: Controls, scale: float = 1.0) -> float:
        trainer = controls.trainer
        rows = array("f", (float(value) for value in range(-12, 12)))
        answers = trainer.rows(rows)
        trainer.signals[:] = array("f", (scale - answer for answer in answers))
        trainer.backward()
        return controls.step()

    def test_settings_say_what_there_is_and_can_be_set(self) -> None:
        trainer = RowTrainer(network(3, 2))
        controls = Controls(trainer, learning_rate=0.1, protection=Protection(trainer))
        self.assertEqual(set(controls.settings()), {"learning_rate", "update_limit", "protection", "layer_0"})
        controls.set(protection=2.0, layer_0=0.5, learning_rate=0.2)
        self.assertEqual(controls.protection.strength, 2.0)
        self.assertEqual(trainer.network.layers[0].eta_scale, 0.5)
        self.assertEqual(controls.settings()["learning_rate"].value, 0.2)
        self.assertEqual(controls.changes[0], ("protection", 1.0, 2.0))
        wrong: dict[str, Any]
        for wrong in (dict(learning_rate=-1.0), dict(charm=1.0), dict(update_limit=float("inf"))):
            with self.assertRaises(ValueError):
                controls.set(**wrong)
        traces = Controls(SignalTrainer(network(3, 2), **INSTANT, credit="traces"), learning_rate=0.1)
        traces.set(trace_decay=0.3)
        self.assertAlmostEqual(traces.settings()["trace_decay"].value, 0.3, places=6)

    def test_no_step_goes_past_the_limit(self) -> None:
        for optimizer in ("sgd", "adam"):
            controls = Controls(RowTrainer(network(3, 2), optimizer=optimizer), learning_rate=1.0)
            before = [list(layer.weights) + list(layer.bias) for layer in controls.trainer.network.layers]
            controls.set(update_limit=0.01)
            self.assertGreater(self.learn(controls), 0.01)
            after = [list(layer.weights) + list(layer.bias) for layer in controls.trainer.network.layers]
            moved = sum((new - old) ** 2 for now, then in zip(after, before) for new, old in zip(now, then)) ** 0.5
            self.assertAlmostEqual(moved, 0.01, places=5)

    def test_a_trial_learns_apart_until_it_is_adopted(self) -> None:
        trainer = RowTrainer(network(3, 2))
        controls = Controls(trainer, learning_rate=0.01, protection=Protection(trainer))
        before = list(trainer.network.layers[0].weights)
        trial = controls.trial()
        trial.set(learning_rate=0.05)
        for _ in range(3):
            self.learn(trial)
        self.assertEqual(list(trainer.network.layers[0].weights), before)
        self.assertEqual(controls.settings()["learning_rate"].value, 0.01)
        controls.adopt(trial)
        self.assertEqual(trainer.network.layers[0].weights, trial.trainer.network.layers[0].weights)
        self.assertEqual(controls.settings()["learning_rate"].value, 0.05)
        self.assertEqual(controls.changes[-1], ("learning_rate", 0.01, 0.05))
        self.learn(controls)

    def test_nothing_is_set_where_one_of_several_cannot_be(self) -> None:
        trainer = RowTrainer(network(3, 2))
        controls = Controls(trainer, learning_rate=0.1)
        for name, value in (("layer_9", 1.0), ("layer_01", 1.0), ("layer_", 1.0), ("protection", 1.0), ("trace_decay", 0.5)):
            with self.assertRaisesRegex(ValueError, "unknown control"):
                controls.set(**{"learning_rate": 0.5, name: value})
        with self.assertRaisesRegex(ValueError, "layer_0 must be from 0.0"):
            controls.set(learning_rate=0.5, layer_0=float("nan"))
        self.assertEqual((controls.settings()["learning_rate"].value, controls.changes), (0.1, ()))
        with self.assertRaisesRegex(ValueError, "learning_rate"):
            Controls(trainer, learning_rate=-0.1)

    def test_a_trial_of_a_network_that_has_grown_is_not_taken_over(self) -> None:
        controls = Controls(RowTrainer(network(3, 2)), learning_rate=0.1)
        other = Controls(RowTrainer(network(4, 2)), learning_rate=0.5)
        with self.assertRaisesRegex(ValueError, "other layers"):
            controls.adopt(other)
        self.assertEqual(controls.changes, ())

    def test_a_trial_has_its_own_rates_and_decays(self) -> None:
        trainer = SignalTrainer(network(3, 2), **INSTANT, credit="traces", trace_decay=0.5)
        controls = Controls(trainer, learning_rate=0.1)
        trial = controls.trial()
        trial.set(trace_decay=0.25, layer_0=0.5)
        self.assertEqual((list(trial.trainer.trace_decays), list(trainer.trace_decays)), ([0.25], [0.5]))
        self.assertEqual((trial.trainer.network.layers[0].eta_scale, trainer.network.layers[0].eta_scale), (0.5, 1.0))
        controls.adopt(trial)
        self.assertEqual((list(trainer.trace_decays), trainer.network.layers[0].eta_scale), ([0.25], 0.5))
        self.assertEqual(controls.changes, (("trace_decay", 0.5, 0.25), ("layer_0", 1.0, 0.5)))

    def test_controls_go_on_from_a_file(self) -> None:
        trainer = RowTrainer(network(3, 2))
        controls = Controls(trainer, learning_rate=0.1, protection=Protection(trainer, strength=2.0))
        assert controls.protection is not None
        self.learn(controls)
        controls.protection.consolidate([1.0] * len(controls.protection.importance))
        controls.set(update_limit=0.01, protection=3.0)
        with TemporaryDirectory() as folder:
            controls.save(Path(folder) / "controls")
            apart = RowTrainer(trainer.network.copy())
            again = Controls.load(Path(folder) / "controls", apart)
            with self.assertRaises(ValueError):
                Controls.load(Path(folder) / "controls", RowTrainer(network(4, 4)))
        self.assertEqual((again.settings(), again.changes), (controls.settings(), controls.changes))
        for one in (controls, again):
            for _ in range(3):
                self.learn(one)
        self.assertEqual(list(apart.network.layers[0].weights), list(trainer.network.layers[0].weights))
        # The protection stays its owner's: what it is told later, the controls heed.
        controls.protection.strength = 5.0
        self.assertEqual((controls.settings()["protection"].value, again.settings()["protection"].value), (5.0, 3.0))


if __name__ == "__main__":
    unittest.main()
