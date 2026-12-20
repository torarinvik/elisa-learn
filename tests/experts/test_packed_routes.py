"""Packed expert schedules use the same optimizer and route order as object batches."""

from array import array
from struct import pack
from unittest import TestCase
from unittest.mock import patch

from elisa_learn import _cpu
from elisa_learn.experts import ExpertNetwork, PackedTrainingRoutes, RouteFlags, TrainingRoute, _routes

from .test_network import INPUTS, OUTPUTS, ROWS, noise, parameters, team
from .test_routes import single_awake_route


class PackedRoutesTests(TestCase):
    def test_retained_routes_use_original_buffers_and_release_on_exit(self):
        schedule = PackedTrainingRoutes(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, seed=2),
                                        [0, 0], batch_size=ROWS,
                                        flags=[RouteFlags.INPUT_SIGNALS, RouteFlags.UPDATE])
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

    def test_retained_adam_publishes_once_and_preserves_large_clocks(self):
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

    def test_retained_routes_reject_replaced_buffers_and_release_on_error(self):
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

    def test_retained_parameters_cannot_also_supply_inputs(self):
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

    def test_prepared_columns_lend_native_storage_to_layers(self):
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

    def test_native_placement_rejects_incomplete_moment_columns(self):
        model = team()
        records, _, _ = model._bound((), defer_models=True)
        with self.assertRaises(_cpu.RouteParameterError):
            _cpu.pack_route_parameters(records, True, True)
        with self.assertRaises(_cpu.RouteParameterError):
            _cpu.pack_route_parameters(records, False, True)

    def test_scheduled_rates_match_separate_updates(self):
        values, signals = noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, seed=2)
        flags = [RouteFlags.INPUT_SIGNALS, RouteFlags.UPDATE | RouteFlags.EXPLORE,
                 RouteFlags.UPDATE | RouteFlags.INPUT_SIGNALS]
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

    def test_rejects_bad_rate_column_before_the_first_update(self):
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

    def test_public_flat_routes_track_live_buffers_and_checkpoint_replacement(self):
        schedule = PackedTrainingRoutes(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, seed=2),
                                        [0, 0], batch_size=ROWS,
                                        flags=[RouteFlags.INPUT_SIGNALS, RouteFlags.UPDATE])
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

    def test_flat_work_follows_changing_batch_sizes(self):
        values, signals = noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, seed=2)
        flags = [RouteFlags.INPUT_SIGNALS | RouteFlags.UPDATE]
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

    def test_first_flat_route_reuses_prepared_binding(self):
        model, route = single_awake_route("adam")
        schedule = PackedTrainingRoutes(route.inputs, route.signals, [0], batch_size=ROWS)
        with patch.object(_routes, "_compact_binding", wraps=_routes._compact_binding) as build_binding:
            model.prepare_flat_routes()
            model.train_routes(schedule, eta=0.001)
            # Once for the experts and once for the router's activation column.
            built = [call.args[0] for call in build_binding.call_args_list]
            self.assertEqual(len(built), 2)
            self.assertEqual(built.count((model.router.network,)), 1)

    def test_flat_storage_holds_optional_buffers_at_their_size(self):
        values, signals = noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, seed=2)
        schedule = PackedTrainingRoutes(values, signals, [0], batch_size=ROWS, flags=[RouteFlags.UPDATE])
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

    def test_flat_preparation_revalidates_tags_after_interleaved_edit(self):
        model, route = single_awake_route("adam")
        reference, _ = single_awake_route("adam")
        schedule = PackedTrainingRoutes(route.inputs, route.signals, [0], batch_size=ROWS)
        reference.experts[0].network.layers[0].activation = "relu"
        place_parameters = _routes.pack_route_parameters

        def place_then_edit(*args):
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

    def test_unrelated_layer_edits_keep_prepared_routes_bound(self):
        model, route = single_awake_route("adam")
        unrelated, _ = single_awake_route("adam")
        model.prepare_flat_routes()
        schedule = PackedTrainingRoutes(route.inputs, route.signals, [0], batch_size=ROWS)
        unrelated.experts[0].network.layers[0].activation = "relu"
        with patch.object(model, "_refresh_experts", wraps=model._refresh_experts) as refresh:
            model.train_routes(schedule, eta=0.001)
            refresh.assert_not_called()

    def test_shared_network_changes_refresh_every_team(self):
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

    def test_flat_adam_column_publishes_exact_live_clocks(self):
        model, route = single_awake_route("adam")
        network = model.experts[0].network
        network._adam_steps = 6
        model.prepare_flat_routes()
        column = model._flat_route_parameters[3]
        before = column.values
        native = _cpu.train_flat_routes_with_workspace

        def inspect(layers, activations, router, models, schedule, choice, state, work, *options):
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

    def test_flat_adam_keeps_idle_clock_changes_made_during_dispatch(self):
        model, route = single_awake_route("adam")
        model.prepare_flat_routes()
        schedule = PackedTrainingRoutes(route.inputs, route.signals, [0], batch_size=ROWS)
        native = _cpu.train_flat_routes_with_workspace

        def inspect(*args):
            done = native(*args)
            model.experts[1].network._adam_steps = 23
            self.assertFalse(any(model.usage))
            return done

        with patch.object(_cpu, "train_flat_routes_with_workspace", side_effect=inspect):
            model.train_routes(schedule, eta=0.001)
        self.assertEqual([expert.network._adam_steps for expert in model.experts], [1, 23, 0])
        self.assertEqual(model.usage, [ROWS, 0, 0])

    def test_flat_adam_clocks_survive_large_checkpoints_and_repreparation(self):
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

    def test_flat_adam_clock_owner_can_move_to_another_team(self):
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

    def test_flat_workspace_rejects_short_scratch_before_training(self):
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

        def truncate(layers, activations, router, models, routes, choice, state, work, *options):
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

    def test_flat_retry_rechecks_parameters_replaced_during_rejection(self):
        prepared, reference = team(optimizer="adam"), team(optimizer="adam")
        prepared.prepare_flat_routes()
        schedule = PackedTrainingRoutes(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, seed=2),
                                        [0], batch_size=ROWS)
        layer = prepared.experts[0].network.layers[0]

        def replace_weights(*arguments):
            layer.weights = array("f", layer.weights)
            return False

        with patch.object(_cpu, "train_flat_routes_with_workspace", side_effect=replace_weights):
            with self.assertRaisesRegex(ValueError, "rejected"):
                prepared.train_routes(schedule, eta=0.001)
        with patch.object(_cpu, "train_flat_routes_with_workspace", side_effect=AssertionError("stale flat weights")):
            self.assertEqual(prepared.train_routes(schedule, eta=0.001),
                             reference.train_routes(schedule, eta=0.001))
        self.assertEqual(parameters(prepared), parameters(reference))

    def test_flat_workspace_rejects_unknown_activation_before_training(self):
        model, route = single_awake_route("adam")
        model.prepare_flat_routes()
        schedule = PackedTrainingRoutes(route.inputs, route.signals, [0], batch_size=ROWS)
        initial = [array("f", buffer) for buffer in parameters(model)]
        train = _cpu.train_flat_routes_with_workspace

        def corrupt(layers, activations, *arguments):
            raw = memoryview(bytearray(activations)).cast("N")
            raw[-1] = 255
            return train(layers, raw, *arguments)

        with patch.object(_cpu, "train_flat_routes_with_workspace", side_effect=corrupt):
            with self.assertRaisesRegex(ValueError, "rejected"):
                model.train_routes(schedule, eta=0.001)
        self.assertEqual(parameters(model), initial)
        self.assertFalse(any(model.usage))
        self.assertEqual(model._step, 0)

    def test_flat_workspace_rejects_bad_router_activations_before_training(self):
        train = _cpu.train_flat_routes_with_workspace
        for name, corrupt_kinds in (("short", lambda kinds: kinds.tolist()[:-1]),
                                    ("unknown", lambda kinds: kinds.tolist()[:-1] + [255])):
            with self.subTest(name):
                model, route = single_awake_route("adam")
                model.prepare_flat_routes()
                schedule = PackedTrainingRoutes(route.inputs, route.signals, [0], batch_size=ROWS)
                initial = [array("f", buffer) for buffer in parameters(model)]

                def corrupt(layers, activations, router, kinds, *arguments):
                    values = corrupt_kinds(kinds)
                    changed = memoryview(pack(f"@{len(values)}P", *values)).cast("N")
                    return train(layers, activations, router, changed, *arguments)

                with patch.object(_cpu, "train_flat_routes_with_workspace", side_effect=corrupt):
                    with self.assertRaisesRegex(ValueError, "rejected"):
                        model.train_routes(schedule, eta=0.001)
                self.assertEqual(parameters(model), initial)
                self.assertFalse(any(model.usage))

    def test_flat_preparation_refuses_a_router_with_richer_layers(self):
        model = team(optimizer="adam")
        initial = [array("f", buffer) for buffer in parameters(model)]
        layer = model.router.network.layers[0]
        layer.tau_m = array("f", [2.0]) * len(layer.bias)
        with self.assertRaisesRegex(ValueError, "router with plain dense layers"):
            model.prepare_flat_routes()
        self.assertIsNone(model._flat_route_parameters)
        self.assertEqual(parameters(model), initial)

    def test_flat_preparation_rejects_aliases_before_moving_parameters(self):
        model = team(momentum=0.8)
        first, second = (expert.network.layers[0] for expert in model.experts[:2])
        first.weights = second.weights
        with self.assertRaisesRegex(ValueError, "independent"):
            model.prepare_flat_routes()
        self.assertIs(first.weights, second.weights)

    def test_layer_input_from_its_flat_slab_is_snapshotted(self):
        prepared, reference = team(momentum=0.8), team(momentum=0.8)
        prepared.prepare_flat_routes()
        packed = prepared.experts[0].network.layers[0]
        regular = reference.experts[0].network.layers[0]
        signals = noise(packed.batch * packed.outputs)
        options = {"dt": 0.1, "tau_m": 1.0, "tau_r": 1.0, "eta": 0.001}
        packed.advance(packed.weights, signals, **options)
        regular.advance(regular.weights, signals, **options)
        self.assertEqual(packed.weights, regular.weights)
        self.assertEqual(packed.bias, regular.bias)
        self.assertEqual(packed.soma, regular.soma)

    def test_foreign_parameter_views_are_still_rejected(self):
        model = team(momentum=0.8)
        layer = model.experts[0].network.layers[0]
        layer.weights = memoryview(layer.weights)
        with self.assertRaisesRegex(ValueError, "independent FP32"):
            model.prepare_flat_routes()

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
