"""Packed expert schedules use the same optimizer and route order as object batches."""

from __future__ import annotations

from array import array
from typing import Any
from unittest import TestCase
from unittest.mock import patch

from elisa_learn import _cpu
from elisa_learn.experts import ExpertNetwork, PackedTrainingRoutes, RouteFlags, TrainingRoute

from .test_network import INPUTS, OUTPUTS, ROWS, noise, parameters, team
from .test_routes import single_awake_route


class PackedRoutesTests(TestCase):
    def test_retained_routes_use_original_buffers_and_release_on_exit(self) -> None:
        schedule = PackedTrainingRoutes(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, seed=2),
                                        [0, 0], batch_size=ROWS,
                                        flags=[RouteFlags.INPUT_SIGNALS, RouteFlags.UPDATE])
        options: dict[str, Any]
        for options in ({"optimizer": "adam"}, {"momentum": 0.8}):
            with self.subTest(options=options):
                model, reference = team(**options), team(**options)
                weights = model.experts[0].network.layers[0].weights
                with model.retain_route_parameters():
                    with self.assertRaisesRegex(ValueError, "release retained"):
                        model.split(0)
                    with self.assertRaisesRegex(ValueError, "release retained"):
                        model.remove(0)
                    with self.assertRaises(BufferError):
                        weights.append(0.0)
                    weights[0] = reference.experts[0].network.layers[0].weights[0] = 0.125
                    with patch.object(_cpu, "train_retained_routes", wraps=_cpu.train_retained_routes) as train:
                        for _ in range(3):
                            self.assertEqual(model.train_routes(schedule, eta=0.001),
                                             reference.train_routes(schedule, eta=0.001))
                        self.assertEqual(train.call_count, 3)
                    self.assertIs(weights, model.experts[0].network.layers[0].weights)
                    for got, want in zip(model.experts, reference.experts, strict=True):
                        self.assertEqual(got.network.state_dict(), want.network.state_dict())
                weights.append(0.0)
                weights.pop()

    def test_retained_adam_publishes_once_and_preserves_large_clocks(self) -> None:
        model, route = single_awake_route("adam")
        schedule = PackedTrainingRoutes(route.inputs, route.signals, [0], batch_size=ROWS)
        network = model.experts[0].network
        with model.retain_route_parameters():
            before = model._retained_routes.clocks.values
            model.train_routes(schedule, eta=0.001)
            self.assertEqual(before.tolist(), [0, 0, 0])
            network._adam_steps = 2**40
            model.train_routes(schedule, eta=0.001)
        self.assertEqual(network.state_dict()["adam_steps"], 2**40 + 1)

    def test_retained_routes_reject_replaced_buffers_and_release_on_error(self) -> None:
        model = team(optimizer="adam")
        layer = model.experts[0].network.layers[0]
        old = layer.weights
        schedule = PackedTrainingRoutes(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS), [0], batch_size=ROWS)
        with self.assertRaisesRegex(ValueError, "unchanged layers"):
            with model.retain_route_parameters():
                layer.weights = old[:]
                model.train_routes(schedule, eta=0.001)
        old.append(0.0)
        self.assertEqual(model._step, 0)
        model.train_routes(schedule, eta=0.001)

    def test_retained_parameters_cannot_also_supply_inputs(self) -> None:
        model = team(optimizer="adam")
        weights = model.experts[0].network.layers[0].weights
        rows = len(weights) // INPUTS
        schedule = PackedTrainingRoutes(weights, noise(rows * OUTPUTS), [0], batch_size=rows)
        before = weights[:]
        with model.retain_route_parameters():
            with self.assertRaises(ValueError):
                model.train_routes(schedule, eta=0.001)
        self.assertEqual(weights, before)
        self.assertEqual(model._step, 0)

    def test_prepared_columns_lend_native_storage_to_layers(self) -> None:
        options: dict[str, Any]
        for options in ({}, {"momentum": 0.8}, {"optimizer": "adam"}):
            with self.subTest(options=options):
                model = team(**options)
                layer = model.experts[0].network.layers[0]
                original = layer.weights
                before = original[0]
                model.prepare_flat_routes()
                columns = model._flat_route_parameters[2]
                for name in ("weights", "biases", "scales"):
                    self.assertTrue(columns[name].readonly)
                for name in ("parameters", "velocity", "second_moment"):
                    self.assertFalse(columns[name].readonly)
                view = layer.weights[:]
                view[0] = before + 1
                self.assertEqual(columns["parameters"][0], view[0])
                self.assertEqual(original[0], before)
                columns["parameters"][0] = 0.25
                del model, layer, columns
                self.assertEqual(view[0], 0.25)
                view[0] = 0.5
                self.assertEqual(view[0], 0.5)

    def test_native_placement_rejects_incomplete_moment_columns(self) -> None:
        model = team()
        records, _, _ = model._bound((), defer_models=True)
        with self.assertRaises(_cpu.RouteParameterError):
            _cpu.pack_route_parameters(records, True, True)
        with self.assertRaises(_cpu.RouteParameterError):
            _cpu.pack_route_parameters(records, False, True)

    def test_scheduled_rates_match_separate_updates(self) -> None:
        values, signals = noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, seed=2)
        flags = [RouteFlags.INPUT_SIGNALS, RouteFlags.UPDATE | RouteFlags.EXPLORE,
                 RouteFlags.UPDATE | RouteFlags.INPUT_SIGNALS]
        optimizer: dict[str, Any]
        for optimizer, use_flat in (({}, False), ({}, True), ({"momentum": 0.8}, True),
                                    ({"optimizer": "adam"}, False), ({"optimizer": "adam"}, True)):
            with self.subTest(optimizer=optimizer, use_flat=use_flat):
                rates = array("f", [0.003, 0.0007])
                schedule = PackedTrainingRoutes(values, signals, [0, 0, 0], batch_size=ROWS,
                                                flags=flags, rates=rates)
                first = PackedTrainingRoutes(values, signals, [0, 0], batch_size=ROWS, flags=flags[:2])
                last = PackedTrainingRoutes(values, signals, [0], batch_size=ROWS, flags=flags[2:])
                candidate, reference = (team(weight_decay=0.11, **optimizer) for _ in range(2))
                if use_flat:
                    candidate.prepare_flat_routes()
                expected = [reference.train_routes(part, eta=eta) for part, eta in zip((first, last), rates)]
                rates[0] = 0.2
                entry = "train_flat_routes_with_workspace" if use_flat else "train_packed_routes_scheduled"
                with patch.object(_cpu, entry, wraps=getattr(_cpu, entry)) as native:
                    result = candidate.train_routes(schedule)
                    native.assert_called_once()
                self.assertEqual(result.answers, expected[0].answers + expected[1].answers)
                self.assertEqual(result.input_signals, expected[0].input_signals + expected[1].input_signals)
                self.assertEqual(candidate.usage, reference.usage)
                for got, want in zip((*candidate.experts, candidate.router), (*reference.experts, reference.router)):
                    self.assertEqual(got.network.state_dict(), want.network.state_dict())

    def test_rejects_bad_rate_column_before_the_first_update(self) -> None:
        values, signals = noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, seed=2)
        with self.assertRaisesRegex(ValueError, "one finite learning rate"):
            PackedTrainingRoutes(values, signals, [0, 0], batch_size=ROWS, rates=[0.01])
        with self.assertRaisesRegex(ValueError, "one finite learning rate"):
            PackedTrainingRoutes(values, signals, [0, 0], batch_size=ROWS, rates=[0.01, float("nan")])
        schedule = PackedTrainingRoutes(values, signals, [0, 0], batch_size=ROWS, rates=[0.01, 2.0])
        model = team(weight_decay=0.6)
        before = parameters(model)
        with self.assertRaisesRegex(ValueError, "supply eta or one learning rate"):
            model.train_routes(schedule, eta=0.01)
        with self.assertRaisesRegex(ValueError, "native route training rejected"):
            model.train_routes(schedule)
        self.assertEqual(parameters(model), before)
        self.assertEqual(model.usage, [0, 0, 0])

    def test_packed_routes_preserve_accumulation_order_and_optimizer_state(self) -> None:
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
        options: dict[str, Any]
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

    def test_unrelated_layer_edits_keep_prepared_routes_bound(self) -> None:
        model, route = single_awake_route("adam")
        unrelated, _ = single_awake_route("adam")
        model.prepare_flat_routes()
        schedule = PackedTrainingRoutes(route.inputs, route.signals, [0], batch_size=ROWS)
        unrelated.experts[0].network.layers[0].activation = "relu"
        with patch.object(model, "_refresh_experts", wraps=model._refresh_experts) as refresh:
            model.train_routes(schedule, eta=0.001)
            refresh.assert_not_called()

    def test_shared_network_changes_refresh_every_team(self) -> None:
        first, route = single_awake_route("adam")
        shared = first.experts[0].network
        other, _ = single_awake_route("adam")
        second = ExpertNetwork([shared, *(expert.network for expert in other.experts[1:])],
                               other.router.network, keep=1, optimizer="adam")
        schedule = PackedTrainingRoutes(route.inputs, route.signals, [0], batch_size=ROWS)
        for model in (first, second):
            model.train_routes(schedule, eta=0.001)

        previous = shared.layers[0]
        shared.load_state_dict(shared.state_dict())
        for model in (first, second):
            with patch.object(model, "_refresh_experts", wraps=model._refresh_experts) as refresh:
                model.train_routes(schedule, eta=0.001)
                refresh.assert_called_once()

        previous.activation = "relu"
        with patch.object(first, "_refresh_experts", wraps=first._refresh_experts) as refresh:
            first.train_routes(schedule, eta=0.001)
            refresh.assert_not_called()

        shared.layers[0].activation = "relu"
        with patch.object(second, "_refresh_experts", wraps=second._refresh_experts) as refresh:
            second.train_routes(schedule, eta=0.001)
            refresh.assert_called_once()

    def test_foreign_parameter_views_are_still_rejected(self) -> None:
        model = team(momentum=0.8)
        layer = model.experts[0].network.layers[0]
        layer.weights = memoryview(layer.weights)
        with self.assertRaisesRegex(ValueError, "independent FP32"):
            model.prepare_flat_routes()

    def test_invalid_late_native_batch_leaves_the_entire_sequence_untrained(self) -> None:
        model = team(optimizer="adam")
        values, signals = noise(ROWS * INPUTS), noise(ROWS * OUTPUTS)
        schedule = PackedTrainingRoutes(values, signals, [0, 0], batch_size=ROWS)
        native_train = _cpu.train_moment_packed_routes

        def corrupt(*args: Any) -> bool:
            layers, activations, router_layers, router_models, packed, *work = args
            return native_train(layers, activations, router_layers, router_models,
                                {**packed, "batches": array("I", [0, 1])}, *work)

        initial = [buffer[:] for buffer in parameters(model)]
        with patch.object(_cpu, "train_moment_packed_routes", side_effect=corrupt), self.assertRaises(ValueError):
            model.train_routes(schedule, eta=0.001)
        self.assertEqual(parameters(model), initial)
        self.assertEqual(model._step, 0)
        self.assertFalse(any(model.usage))
