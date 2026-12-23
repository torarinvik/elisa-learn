"""Expert parameters in one flat storage train as separately stored ones do, and follow what is edited."""

from __future__ import annotations

from array import array
from struct import pack
from typing import TYPE_CHECKING, Any
from unittest import TestCase
from unittest.mock import patch

from elisa_learn import _cpu
from elisa_learn.experts import ExpertNetwork, PackedTrainingRoutes, RouteFlags, _routes

from .test_network import INPUTS, OUTPUTS, ROWS, noise, parameters, team
from .test_routes import single_awake_route

if TYPE_CHECKING:
    from elisa_learn._types import Floats


class FlatRoutesTests(TestCase):
    def test_public_flat_routes_track_live_buffers_and_checkpoint_replacement(self) -> None:
        schedule = PackedTrainingRoutes(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, seed=2),
                                        [0, 0], batch_size=ROWS,
                                        flags=[RouteFlags.INPUT_SIGNALS, RouteFlags.UPDATE])
        optimizer: dict[str, Any]
        for optimizer, unpacked in (({"optimizer": "adam"}, "train_moment_packed_routes"),
                                    ({"momentum": 0.8}, "train_moment_packed_routes"),
                                    ({}, "train_sgd_packed_routes")):
            with self.subTest(optimizer=optimizer):
                prepared, reference = team(**optimizer), team(**optimizer)
                for model in (prepared, reference):
                    model.train_routes(schedule, eta=0.001)
                network = prepared.experts[0].network
                reference_network = reference.experts[0].network
                previous = network.layers[0].weights
                prepared.prepare_flat_routes()
                current = network.layers[0].weights
                self.assertIsInstance(current, memoryview)
                self.assertIsNot(current, previous)
                prepared.prepare_flat_routes()
                self.assertIs(network.layers[0].weights, current)
                current[0] = reference_network.layers[0].weights[0] = 0.25
                initial = previous[:]
                with patch.object(_cpu, "train_flat_routes_with_workspace",
                                  wraps=_cpu.train_flat_routes_with_workspace) as native:
                    self.assertEqual(prepared.train_routes(schedule, eta=0.001),
                                     reference.train_routes(schedule, eta=0.001))
                    native.assert_called_once()
                    tags = native.call_args.args[1]
                    self.assertIsInstance(tags, memoryview)
                    self.assertTrue(tags.readonly)
                    self.assertEqual(tags.format, "N")
                self.assertEqual(previous, initial)
                self.assertEqual(prepared.usage, reference.usage)
                for got, want in zip(prepared.experts, reference.experts, strict=True):
                    self.assertEqual(got.network.state_dict(), want.network.state_dict())
                network.load_state_dict(network.state_dict())
                with patch.object(_cpu, unpacked, wraps=getattr(_cpu, unpacked)) as native:
                    self.assertEqual(prepared.train_routes(schedule, eta=0.001),
                                     reference.train_routes(schedule, eta=0.001))
                    # The unpacked reference also used this entry.
                    self.assertEqual(native.call_count, 2)
                self.assertEqual(parameters(prepared), parameters(reference))
                prepared.prepare_flat_routes()
                self.assertIsInstance(network.layers[0].weights, memoryview)

    def test_flat_work_follows_changing_batch_sizes(self) -> None:
        values, signals = noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, seed=2)
        flags = [RouteFlags.INPUT_SIGNALS | RouteFlags.UPDATE]
        optimizer: dict[str, Any]
        for optimizer in ({}, {"optimizer": "adam"}):
            with self.subTest(optimizer=optimizer):
                prepared, reference = team(**optimizer), team(**optimizer)
                prepared.prepare_flat_routes()
                for rows in (ROWS, ROWS // 2, ROWS // 2, ROWS):
                    schedule = PackedTrainingRoutes(values, signals, [0], batch_size=rows, flags=flags)
                    self.assertEqual(prepared.train_routes(schedule, eta=0.002),
                                     reference.train_routes(schedule, eta=0.002))
                self.assertEqual(prepared.usage, reference.usage)
                for got, want in zip((*prepared.experts, prepared.router), (*reference.experts, reference.router)):
                    self.assertEqual(got.network.state_dict(), want.network.state_dict())

    def test_first_flat_route_reuses_prepared_binding(self) -> None:
        model, route = single_awake_route("adam")
        schedule = PackedTrainingRoutes(route.inputs, route.signals, [0], batch_size=ROWS)
        with patch.object(_routes, "_compact_binding", wraps=_routes._compact_binding) as build_binding:
            model.prepare_flat_routes()
            model.train_routes(schedule, eta=0.001)
            # Once for the experts and once for the router's activation column.
            built = [call.args[0] for call in build_binding.call_args_list]
            self.assertEqual(len(built), 2)
            self.assertEqual(built.count((model.router.network,)), 1)

    def test_flat_storage_holds_optional_buffers_at_their_size(self) -> None:
        values, signals = noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, seed=2)
        schedule = PackedTrainingRoutes(values, signals, [0], batch_size=ROWS, flags=[RouteFlags.UPDATE])
        optimizer: dict[str, Any]
        for optimizer in ({}, {"momentum": 0.8}, {"optimizer": "adam"}):
            with self.subTest(optimizer=optimizer):
                model, reference = team(**optimizer), team(**optimizer)
                model.prepare_flat_routes()
                layer = model.experts[0].network.layers[0]
                size = len(layer.weights) + len(layer.bias)
                # A gate cannot appear in place, so training does not look for one.
                with self.assertRaises(BufferError):
                    layer.plasticity.extend(array("f", [0.0]) * size)
                with patch.object(_cpu, "train_flat_routes_with_workspace",
                                  wraps=_cpu.train_flat_routes_with_workspace) as flat:
                    model.train_routes(schedule, eta=0.001)
                    flat.assert_called_once()
                reference.train_routes(schedule, eta=0.001)
                self.assertEqual(parameters(model), parameters(reference))
                # Assigning a gate is a layer edit: the team leaves flat storage and obeys it.
                for current in (model, reference):
                    current.experts[0].network.layers[0].plasticity = array("f", [0.0]) * size
                with patch.object(_cpu, "train_flat_routes_with_workspace",
                                  wraps=_cpu.train_flat_routes_with_workspace) as flat:
                    model.train_routes(schedule, eta=0.001)
                    flat.assert_not_called()
                reference.train_routes(schedule, eta=0.001)
                self.assertEqual(parameters(model), parameters(reference))

    def test_flat_preparation_revalidates_tags_after_interleaved_edit(self) -> None:
        model, route = single_awake_route("adam")
        reference, _ = single_awake_route("adam")
        schedule = PackedTrainingRoutes(route.inputs, route.signals, [0], batch_size=ROWS)
        reference.experts[0].network.layers[0].activation = "relu"
        place_parameters = _routes.pack_route_parameters

        def place_then_edit(*args: Any) -> dict[str, Any]:
            flat = place_parameters(*args)
            model.experts[0].network.layers[0].activation = "relu"
            return flat

        with patch.object(_routes, "pack_route_parameters", side_effect=place_then_edit):
            model.prepare_flat_routes()
        with patch.object(_cpu, "train_flat_routes_with_workspace",
                          wraps=_cpu.train_flat_routes_with_workspace) as native:
            self.assertEqual(model.train_routes(schedule, eta=0.001),
                             reference.train_routes(schedule, eta=0.001))
            native.assert_called_once()
            self.assertEqual(native.call_args.args[1][0], 3)
        self.assertEqual(parameters(model), parameters(reference))

    def test_flat_adam_column_publishes_exact_live_clocks(self) -> None:
        model, route = single_awake_route("adam")
        network = model.experts[0].network
        network._adam_steps = 6
        model.prepare_flat_routes()
        column = model._flat_route_parameters[3]
        before = column.values
        native = _cpu.train_flat_routes_with_workspace

        def inspect(layers: dict[str, Any], activations: memoryview[int], router: list[dict[str, Any]],
                    models: memoryview[int], schedule: dict[str, Any], choice: dict[str, Any], state: dict[str, Any],
                    work: dict[str, Floats | float], *options: Any) -> bool:
            self.assertIsNot(state["steps"], before)
            done = native(layers, activations, router, models, schedule, choice, state, work, *options)
            self.assertEqual(column.values.tolist(), [6, 0, 0])
            self.assertEqual(state["steps"].tolist(), [7, 0, 0])
            return done

        schedule = PackedTrainingRoutes(route.inputs, route.signals, [0], batch_size=ROWS)
        with patch.object(_cpu, "train_flat_routes_with_workspace", side_effect=inspect):
            model.train_routes(schedule, eta=0.001)
        self.assertEqual(column.values.tolist(), [7, 0, 0])
        self.assertEqual(network.copy().state_dict()["adam_steps"], 7)
        model.rows(route.inputs)
        model.backward(route.signals)
        model.step(0.001)
        self.assertEqual(column.values.tolist(), [8, 0, 0])
        model.train_routes(schedule, eta=0.001)
        self.assertEqual(column.values.tolist(), [9, 0, 0])

    def test_flat_adam_keeps_idle_clock_changes_made_during_dispatch(self) -> None:
        model, route = single_awake_route("adam")
        model.prepare_flat_routes()
        schedule = PackedTrainingRoutes(route.inputs, route.signals, [0], batch_size=ROWS)
        native = _cpu.train_flat_routes_with_workspace

        def inspect(*args: Any) -> bool:
            done = native(*args)
            model.experts[1].network._adam_steps = 23
            self.assertFalse(any(model.usage))
            return done

        with patch.object(_cpu, "train_flat_routes_with_workspace", side_effect=inspect):
            model.train_routes(schedule, eta=0.001)
        self.assertEqual([expert.network._adam_steps for expert in model.experts], [1, 23, 0])
        self.assertEqual(model.usage, [ROWS, 0, 0])

    def test_flat_adam_clocks_survive_large_checkpoints_and_repreparation(self) -> None:
        model, route = single_awake_route("adam")
        model.prepare_flat_routes()
        network = model.experts[0].network
        schedule = PackedTrainingRoutes(route.inputs, route.signals, [0], batch_size=ROWS)
        network._adam_steps = 2**31 - 1
        model.train_routes(schedule, eta=0.001)
        self.assertEqual(network._adam_steps, 2**31)
        model.train_routes(schedule, eta=0.001)
        self.assertEqual(network._adam_steps, 2**31 + 1)
        network.load_state_dict({**network.state_dict(), "adam_steps": 2**40})
        model.prepare_flat_routes()
        model.train_routes(schedule, eta=0.001)
        self.assertEqual(network.state_dict()["adam_steps"], 2**40 + 1)
        network.load_state_dict({**network.state_dict(), "adam_steps": 7})
        model.prepare_flat_routes()
        model.train_routes(schedule, eta=0.001)
        self.assertEqual(network.state_dict()["adam_steps"], 8)

    def test_flat_adam_clock_owner_can_move_to_another_team(self) -> None:
        first, route = single_awake_route("adam")
        first.prepare_flat_routes()
        old = first._flat_route_parameters[3]
        schedule = PackedTrainingRoutes(route.inputs, route.signals, [0], batch_size=ROWS)
        first.train_routes(schedule, eta=0.001)
        second = ExpertNetwork([expert.network for expert in first.experts],
                               first.router.network.copy(), optimizer="adam", keep=1)
        second.sleep(1)
        second.sleep(2)
        second.prepare_flat_routes()
        self.assertFalse(old.valid)
        second.train_routes(schedule, eta=0.001)
        first.train_routes(schedule, eta=0.001)
        network = first.experts[0].network
        self.assertEqual(network.state_dict()["adam_steps"], 3)
        self.assertEqual(second._flat_route_parameters[3].values.tolist(), [3, 0, 0])

    def test_flat_workspace_rejects_short_scratch_before_training(self) -> None:
        model = team(optimizer="adam")
        model.prepare_flat_routes()
        schedule = PackedTrainingRoutes(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, seed=2),
                                        [0, 0], batch_size=ROWS,
                                        flags=[RouteFlags.INPUT_SIGNALS, RouteFlags.UPDATE])
        initial = [array("f", buffer) for buffer in parameters(model)]
        train = _cpu.train_flat_routes_with_workspace
        prepared = model._flat_route_parameters
        clocks = prepared[3].values
        dirty = model._gradients

        def truncate(layers: dict[str, Any], activations: memoryview[int], router: list[dict[str, Any]],
                     models: memoryview[int], routes: dict[str, Any], choice: dict[str, Any], state: dict[str, Any],
                     work: dict[str, Floats | float], *options: Any) -> bool:
            short = {**work, "values": work["values"][:-1]}
            trained = train(layers, activations, router, models, routes, choice, state, short, *options)
            state["steps"][0] += 9
            state["gradients"][-1] = 9.0
            return trained

        with patch.object(_cpu, "train_flat_routes_with_workspace", side_effect=truncate):
            with self.assertRaisesRegex(ValueError, "rejected"):
                model.train_routes(schedule, eta=0.001)
        self.assertEqual(parameters(model), initial)
        self.assertFalse(any(model.usage))
        self.assertEqual(model._step, 0)
        self.assertFalse(any(clocks))
        self.assertEqual([expert.network._adam_steps for expert in model.experts], [0, 0, 0])
        self.assertEqual(dirty[-1], 9.0)
        with patch.object(_cpu, "train_flat_routes_with_workspace", wraps=train) as retried:
            self.assertEqual(model.train_routes(schedule, eta=0.001),
                             team(optimizer="adam").train_routes(schedule, eta=0.001))
        retried.assert_called_once()
        self.assertIs(model._flat_route_parameters, prepared)
        self.assertIs(model._records, prepared[0])
        self.assertIsNot(model._gradients, dirty)

    def test_flat_retry_rechecks_parameters_replaced_during_rejection(self) -> None:
        prepared, reference = team(optimizer="adam"), team(optimizer="adam")
        prepared.prepare_flat_routes()
        schedule = PackedTrainingRoutes(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, seed=2),
                                        [0], batch_size=ROWS)
        layer = prepared.experts[0].network.layers[0]

        def replace_weights(*arguments: object) -> bool:
            layer.weights = array("f", layer.weights)
            return False

        with patch.object(_cpu, "train_flat_routes_with_workspace", side_effect=replace_weights):
            with self.assertRaisesRegex(ValueError, "rejected"):
                prepared.train_routes(schedule, eta=0.001)
        with patch.object(_cpu, "train_flat_routes_with_workspace", side_effect=AssertionError("stale flat weights")):
            self.assertEqual(prepared.train_routes(schedule, eta=0.001),
                             reference.train_routes(schedule, eta=0.001))
        self.assertEqual(parameters(prepared), parameters(reference))

    def test_flat_workspace_rejects_unknown_activation_before_training(self) -> None:
        model, route = single_awake_route("adam")
        model.prepare_flat_routes()
        schedule = PackedTrainingRoutes(route.inputs, route.signals, [0], batch_size=ROWS)
        initial = [array("f", buffer) for buffer in parameters(model)]
        train = _cpu.train_flat_routes_with_workspace

        def corrupt(layers: dict[str, Any], activations: memoryview[int], *arguments: Any) -> bool:
            raw = memoryview(bytearray(activations)).cast("N")
            raw[-1] = 255
            return train(layers, raw, *arguments)

        with patch.object(_cpu, "train_flat_routes_with_workspace", side_effect=corrupt):
            with self.assertRaisesRegex(ValueError, "rejected"):
                model.train_routes(schedule, eta=0.001)
        self.assertEqual(parameters(model), initial)
        self.assertFalse(any(model.usage))
        self.assertEqual(model._step, 0)

    def test_flat_workspace_rejects_bad_router_activations_before_training(self) -> None:
        train = _cpu.train_flat_routes_with_workspace
        for name, corrupt_kinds in (("short", lambda kinds: kinds.tolist()[:-1]),
                                    ("unknown", lambda kinds: kinds.tolist()[:-1] + [255])):
            with self.subTest(name):
                model, route = single_awake_route("adam")
                model.prepare_flat_routes()
                schedule = PackedTrainingRoutes(route.inputs, route.signals, [0], batch_size=ROWS)
                initial = [array("f", buffer) for buffer in parameters(model)]

                def corrupt(layers: dict[str, Any], activations: memoryview[int], router: list[dict[str, Any]],
                            kinds: memoryview[int], *arguments: Any) -> bool:
                    values = corrupt_kinds(kinds)
                    changed = memoryview(pack(f"@{len(values)}P", *values)).cast("N")
                    return train(layers, activations, router, changed, *arguments)

                with patch.object(_cpu, "train_flat_routes_with_workspace", side_effect=corrupt):
                    with self.assertRaisesRegex(ValueError, "rejected"):
                        model.train_routes(schedule, eta=0.001)
                self.assertEqual(parameters(model), initial)
                self.assertFalse(any(model.usage))

    def test_flat_preparation_refuses_a_router_with_richer_layers(self) -> None:
        model = team(optimizer="adam")
        initial = [array("f", buffer) for buffer in parameters(model)]
        layer = model.router.network.layers[0]
        layer.tau_m = array("f", [2.0]) * len(layer.bias)
        with self.assertRaisesRegex(ValueError, "router with plain dense layers"):
            model.prepare_flat_routes()
        self.assertIsNone(model._flat_route_parameters)
        self.assertEqual(parameters(model), initial)

    def test_flat_preparation_rejects_aliases_before_moving_parameters(self) -> None:
        model = team(momentum=0.8)
        first, second = (expert.network.layers[0] for expert in model.experts[:2])
        first.weights = second.weights
        with self.assertRaisesRegex(ValueError, "independent"):
            model.prepare_flat_routes()
        self.assertIs(first.weights, second.weights)

    def test_layer_input_from_its_flat_slab_is_snapshotted(self) -> None:
        prepared, reference = team(momentum=0.8), team(momentum=0.8)
        prepared.prepare_flat_routes()
        packed = prepared.experts[0].network.layers[0]
        regular = reference.experts[0].network.layers[0]
        signals = noise(packed.batch * packed.outputs)
        options: dict[str, Any] = {"dt": 0.1, "tau_m": 1.0, "tau_r": 1.0, "eta": 0.001}
        packed.advance(packed.weights, signals, **options)
        regular.advance(regular.weights, signals, **options)
        self.assertEqual(packed.weights, regular.weights)
        self.assertEqual(packed.bias, regular.bias)
        self.assertEqual(packed.soma, regular.soma)

    def test_flat_native_parameters_validate_before_mutating(self) -> None:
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
