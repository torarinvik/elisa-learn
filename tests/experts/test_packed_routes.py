"""Packed expert schedules use the same optimizer and route order as object batches."""

from array import array
from unittest import TestCase
from unittest.mock import patch

from elisa_learn import _cpu
from elisa_learn.experts import PackedTrainingRoutes, RouteFlags, TrainingRoute

from .test_network import INPUTS, OUTPUTS, ROWS, noise, parameters, team


class PackedRoutesTests(TestCase):
    def test_packed_routes_preserve_accumulation_order_and_optimizer_state(self):
        values = [noise(ROWS * INPUTS, seed) for seed in (1, 2)]
        signals = [noise(ROWS * OUTPUTS, seed) for seed in (3, 4)]
        indices = array("I", [1, 0, 1])
        flags = [RouteFlags.INPUT_SIGNALS, RouteFlags.EXPLORE | RouteFlags.UPDATE,
                 RouteFlags.UPDATE | RouteFlags.INPUT_SIGNALS]
        schedule = PackedTrainingRoutes(values[0] + values[1], signals[0] + signals[1],
                                        indices, batch_size=ROWS, flags=flags)
        # Scheduling metadata is independent of the caller's staging arrays.
        indices[0] = 0
        normal = [TrainingRoute(values[1], signals[1], input_signals=True, update=False),
                  TrainingRoute(values[0], signals[0], explore=True),
                  TrainingRoute(values[1], signals[1], input_signals=True)]
        for options in ({}, {"momentum": 0.8}, {"optimizer": "adam"}):
            with self.subTest(options=options):
                packed, reference = team(**options), team(**options)
                for _ in range(2):
                    result = packed.train_routes(schedule, eta=0.001)
                    expected = reference.train_routes(normal, eta=0.001)
                    self.assertEqual(result.answers, sum((answers for answers, _ in expected), array("f")))
                    self.assertEqual(result.input_signals, expected[0][1] + expected[2][1])
                    self.assertEqual(packed.usage, reference.usage)
                    self.assertEqual(parameters(packed), parameters(reference))
                    for got, want in zip((*packed.experts, packed.router), (*reference.experts, reference.router)):
                        self.assertEqual(got.network._adam_steps, want.network._adam_steps)
                        for layer, expected_layer in zip(got.network.layers, want.network.layers):
                            self.assertEqual(layer.velocity, expected_layer.velocity)
                            self.assertEqual(layer.second_moment, expected_layer.second_moment)

    def test_invalid_late_native_batch_leaves_the_entire_sequence_untrained(self):
        model = team(optimizer="adam")
        values, signals = noise(ROWS * INPUTS), noise(ROWS * OUTPUTS)
        schedule = PackedTrainingRoutes(values, signals, [0, 0], batch_size=ROWS)
        native_train = _cpu.train_moment_packed_routes

        def corrupt(*args):
            layers, activations, router_layers, router_models, packed, *work = args
            return native_train(layers, activations, router_layers, router_models,
                                {**packed, "batches": array("I", [0, 1])}, *work)

        initial = [buffer[:] for buffer in parameters(model)]
        with patch.object(_cpu, "train_moment_packed_routes", side_effect=corrupt), self.assertRaises(ValueError):
            model.train_routes(schedule, eta=0.001)
        self.assertEqual(parameters(model), initial)
        self.assertEqual(model._step, 0)
        self.assertFalse(any(model.usage))


    def test_flat_native_parameters_validate_before_mutating(self):
        from benchmarks.flat_routes import packed_layers, prepare

        model = team(optimizer="adam")
        values, signals = noise(ROWS * INPUTS), noise(ROWS * OUTPUTS)
        schedule = PackedTrainingRoutes(values, signals, [0, 0], batch_size=ROWS)
        layers, activations, router, models, packed, *work = prepare(model, schedule)
        flat = packed_layers(layers)
        initial = flat["parameters"][:]
        malformed = flat["biases"][:]
        malformed[-1] += 1
        train = _cpu.train_flat_moment_packed_routes
        for layout in (
            {**flat, "biases": malformed},
            {**flat, "parameters": flat["parameters"] + array("f", [0.0])},
            {**flat, "second_moment": array("f")},
        ):
            with self.subTest(layout=layout):
                self.assertFalse(train(layout, activations, router, models, packed, *work))
                self.assertEqual(flat["parameters"], initial)
                self.assertFalse(any(packed["answers"]))
        with self.assertRaises(ValueError):
            train({**flat, "velocity": flat["parameters"]}, activations, router, models, packed, *work)
        self.assertEqual(flat["parameters"], initial)
        self.assertTrue(train(flat, activations, router, models, packed, *work))
        self.assertNotEqual(flat["parameters"], initial)
