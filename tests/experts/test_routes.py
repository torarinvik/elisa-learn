"""Compare one native sequence with individually scheduled training routes."""

import unittest
from unittest.mock import patch
from array import array

from elisa_latent_equilibrium import _cpu
from elisa_latent_equilibrium._credit._buffers import zeros
from elisa_latent_equilibrium.experts import ExpertNetwork, TrainingRoute

from .test_network import INPUTS, OUTPUTS, ROWS, network, noise, parameters, team


def indices(count):
    return array("I", [0]) * count


def single_awake_route(optimizer="sgd"):
    model = team(keep=1, optimizer=optimizer)
    model.sleep(1)
    model.sleep(2)
    return model, TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS))


class NativeRouteTests(unittest.TestCase):
    def exercise(self, count, keep, accumulate, *, independent=False, **options):
        native = team(keep, count, **options)
        reference = team(keep, count, **options)
        router = native.router
        router._make_room((1, ROWS))
        eta, weight_keep, momentum, nesterov, adam = router._pace(0.001)
        for expert in native.experts:
            expert._pace(0.001)
        update = {"eta": eta, "weight_keep": weight_keep, "momentum": momentum,
                  "nesterov": nesterov, "adam": adam}
        layers, models, layout = native._bound()
        router_layers, router_models = router.network._cpu_bindings(1.0)
        places = ROWS * keep
        choice = {**native._choice, "chosen": indices(places), "shares": zeros(places), "places": indices(places)}
        grouped = {"inputs": zeros(places * INPUTS), "answers": zeros(places * OUTPUTS),
                   "signals": zeros(places * OUTPUTS), "below": zeros(places * INPUTS), "worth": zeros(places)}
        experts = {"depths": layout["depths"], "awake": native._awake, "rates": zeros(places * max(native._widths)),
                   "gradients": native._gradients, "steps": indices(count), "usage": array("Q", [0]) * count, "pending": indices(count),
                   "active": indices(count), "nested": indices(count)}
        size = sum(len(layer["weights"]) + len(layer["bias"]) for layer in router_layers)
        work = {"timing": router._block, "normalization": router._batch, "rates": router._rates,
                "gradients": zeros(size), "credit": zeros(count * ROWS), "below": zeros(ROWS * INPUTS)}
        routes = []
        for index in range(6):
            explore = accumulate and bool(index % 2)
            routes.append({"inputs": noise(ROWS * INPUTS, index), "signals": noise(ROWS * OUTPUTS, index + 8),
                           "answers": zeros(ROWS * OUTPUTS), "below": zeros(0 if explore else ROWS * INPUTS),
                           "explore": explore, "update": explore or not accumulate})
        arguments = layers, models, router_layers, router_models
        buffers = choice, grouped, experts, work, update, native._seed, 0
        activations = [model["activation"] for model in models]
        if adam["stepping"] or momentum:
            self.assertFalse(_cpu.train_sgd_routes(
                layers, activations, router_layers, router_models, routes, *buffers))
        for wrong in (activations[:-1], activations + [0]):
            self.assertFalse(_cpu.train_activation_routes(
                layers, wrong, router_layers, router_models, routes, *buffers))
        self.assertFalse(_cpu.train_routes(*arguments, [{**routes[0], "update": False}], *buffers))
        initial = [array("f", values) for values in parameters(native)]
        # A member can be selected at most once per row, even with multiple choices.
        headroom = ROWS * len(routes)
        maximum = (1 << 64) - 1
        experts["usage"][-1] = maximum - headroom + 1
        self.assertFalse(_cpu.train_routes(*arguments, routes, *buffers))
        self.assertEqual(parameters(native), initial)
        self.assertEqual(experts["usage"][-1], maximum - headroom + 1)
        self.assertFalse(any(routes[0]["answers"]))
        experts["usage"][-1] = 0
        if adam["stepping"]:
            experts["steps"][0] = 2**32 - 1
            self.assertFalse(_cpu.train_routes(*arguments, routes, *buffers))
            self.assertEqual(parameters(native), initial)
            self.assertFalse(any(experts["usage"]))
            self.assertEqual(experts["steps"][0], 2**32 - 1)
            experts["steps"][0] = 0
        for role, records in (("expert", layers), ("router", router_layers)):
            if role == "router" and keep == 1:
                continue
            invalid = [("velocity", 1), ("second_moment", 1), ("plasticity", 1)]
            required = ("velocity", "second_moment") if adam["stepping"] else ("velocity",) if momentum else ()
            for field, size in invalid + [(name, 0) for name in required]:
                with self.subTest(role=role, malformed=field, size=size):
                    damaged = [*records[:-1], {**records[-1], field: zeros(size)}]
                    own = damaged if role == "expert" else layers
                    routing = damaged if role == "router" else router_layers
                    if independent:
                        accepted = _cpu.train_activation_routes(
                            own, activations, routing, router_models, routes, *buffers)
                    else:
                        accepted = _cpu.train_routes(own, models, routing, router_models, routes, *buffers)
                    self.assertFalse(accepted)
                    self.assertEqual(parameters(native), initial)
                    self.assertFalse(any(experts["usage"]))
                    self.assertFalse(any(experts["gradients"]))
                    self.assertFalse(any(work["gradients"]))
                    self.assertFalse(any(routes[0]["answers"]))
        for field in ("inputs", "answers", "signals", "below"):
            with self.subTest(short_buffer=field):
                malformed = [*routes[:-1], {**routes[-1], field: zeros(1)}]
                self.assertFalse(_cpu.train_routes(*arguments, malformed, *buffers))
                self.assertEqual(parameters(native), initial)
                self.assertFalse(any(experts["usage"]))
                self.assertFalse(any(experts["steps"]))
                self.assertFalse(any(routes[0]["answers"]))
        late_gradient = [{**route, "below": zeros(0)} for route in routes]
        late_gradient[-1]["below"] = zeros(ROWS * INPUTS)
        for workspace in ([grouped, work] if keep > 1 else [grouped]):
            with self.subTest(short_workspace="grouped" if workspace is grouped else "router"):
                saved = workspace["below"]
                workspace["below"] = zeros(len(saved) - 1)
                try:
                    self.assertFalse(_cpu.train_routes(*arguments, late_gradient, *buffers))
                    self.assertEqual(parameters(native), initial)
                    self.assertFalse(any(experts["usage"]))
                finally:
                    workspace["below"] = saved
        experts["usage"][:] = array("Q", [maximum - headroom]) * count
        if independent:
            fields = ("weights", "bias", "eta_scale", "velocity", "second_moment", "plasticity")
            parameters_only = [{key: layer[key] for key in fields} for layer in layers]
            self.assertTrue(_cpu.train_activation_routes(
                parameters_only, activations, router_layers, router_models, routes, *buffers))
        else:
            self.assertTrue(_cpu.train_routes(*arguments, routes, *buffers))
        for route in routes:
            answers = reference.rows(route["inputs"], explore=route["explore"])
            self.assertEqual(route["answers"], array("f", answers))
            below = reference.backward(route["signals"], input_signals=bool(route["below"]))
            if below is not None:
                self.assertEqual(route["below"], array("f", below))
            if route["update"]:
                reference.step(0.001)
        for name in ("chosen", "shares", "places", "starts"):
            self.assertEqual(choice[name], reference._choice[name])
        self.assertEqual(parameters(native), parameters(reference))
        self.assertEqual(list(experts["usage"]), [maximum - headroom + n for n in reference.usage])
        self.assertEqual(list(experts["steps"]), [expert.network._adam_steps for expert in reference.experts])
        self.assertFalse(any(experts["gradients"]))
        self.assertFalse(any(work["gradients"]))

    def test_adam_checkpoint_counts_survive_bias_saturation_and_idle_routes(self):
        model = team(optimizer="adam")
        model.sleep(2)
        initial = [2**31 - 1, 2**32 + 17, 2**32 + 51]
        for expert, count in zip(model.experts, initial, strict=True):
            expert.network._adam_steps = count
        route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS))
        accumulate = TrainingRoute(route.inputs, route.signals, update=False)
        model.train_routes([accumulate, route, route], eta=0.001)
        for updates in (2, 3):
            counts = [expert.network.state_dict()["adam_steps"] for expert in model.experts]
            self.assertEqual(counts, [initial[0] + updates, initial[1] + updates, initial[2]])
            if updates == 2:
                model.rows(route.inputs)
                model.backward(route.signals)
                model.step(0.001)

    def test_rejected_adam_sequence_reloads_checkpoint_clocks_on_retry(self):
        model, route = single_awake_route("adam")
        network = model.experts[0].network
        network._adam_steps = 2**31

        def reject(*args):
            args[7]["steps"][0] += 9
            args[7]["usage"][0] += 1
            return False

        with patch.object(_cpu, "train_moment_routes", side_effect=reject):
            with self.assertRaisesRegex(ValueError, "native route training rejected"):
                model.train_routes([route], eta=0.001)
        self.assertEqual(network._adam_steps, 2**31)
        self.assertEqual(model._route_usage.tolist(), [0, 0, 0])
        model.train_routes([route], eta=0.001)
        self.assertEqual(network._adam_steps, 2**31 + 1)
        network._adam_steps = 7
        model.train_routes([route], eta=0.001)
        self.assertEqual(network._adam_steps, 8)

    def test_repeated_route_snapshots_converted_inputs_and_counts_updates(self):
        model, reference = team(optimizer="adam"), team(optimizer="adam")
        inputs, signals = list(noise(ROWS * INPUTS)), list(noise(ROWS * OUTPUTS))
        route = TrainingRoute(inputs, signals, input_signals=True)
        first = TrainingRoute(inputs[:], signals[:], input_signals=True)

        def batches():
            yield route
            inputs[0] += 1
            signals[0] -= 1
            yield TrainingRoute(inputs, signals, update=False)
            yield route

        actual = model.train_routes(batches(), eta=0.001)
        expected = reference.train_routes([first, TrainingRoute(inputs, signals, update=False), route], eta=0.001)
        self.assertEqual(actual, expected)
        self.assertEqual(model.router.network._adam_steps, 2)

    def test_late_input_signal_requests_own_independent_results(self):
        model = team()
        inputs, signals = noise(ROWS * INPUTS), noise(ROWS * OUTPUTS)
        plain = TrainingRoute(inputs, signals)
        asked = TrainingRoute(inputs, signals, input_signals=True)
        results = model.train_routes(iter((plain, plain, asked, asked)), eta=0.001)
        self.assertEqual([len(answer) for answer, _ in results], [ROWS * OUTPUTS] * 4)
        self.assertEqual([None if below is None else len(below) for _, below in results],
                         [None, None, ROWS * INPUTS, ROWS * INPUTS])
        buffers = [part for result in results for part in result if part is not None]
        self.assertEqual(len({id(part) for part in buffers}), len(buffers))

    def test_public_sequence_across_interactive_updates(self):
        native, reference = (team(count=16, optimizer="adam") for _ in range(2))
        for model in (native, reference):
            model.sleep(3)
        for rows in (8, 11):
            routes = [TrainingRoute(noise(rows * INPUTS, i), noise(rows * OUTPUTS, i + 4),
                                    explore=bool(i % 2), update=bool(i % 2), input_signals=not i % 2)
                      for i in range(4)]
            results = native.train_routes(routes, eta=0.001)
            with self.assertRaises(RuntimeError):
                native.backward()
            for route, (answers, below) in zip(routes, results, strict=True):
                expected = reference.rows(route.inputs, explore=route.explore)
                self.assertEqual(answers, array("f", expected))
                asked = reference.backward(route.signals, input_signals=route.input_signals)
                self.assertEqual(below, None if asked is None else array("f", asked))
                if route.update:
                    reference.step(0.001)
            self.assertEqual(native.chosen, reference.chosen)
            self.assertEqual(native.usage, reference.usage)
            self.assertEqual(parameters(native), parameters(reference))
            for model in (native, reference):
                model.rows(routes[0].inputs, explore=True)
                model.backward(routes[0].signals)
                model.step(0.001)
            self.assertEqual(parameters(native), parameters(reference))

    def test_activation_only_routes_defer_full_models_until_interactive_use(self):
        model = team()
        route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS))
        network = model.experts[0].network
        layer = network.layers[0]
        layer.activation = "tanh"
        with patch.object(network, "_models", wraps=network._models) as build:
            model.train_routes([route], eta=0.001)
            layer.activation = "relu"
            model.train_routes([route], eta=0.001)
            build.assert_not_called()
            records = model._records
            model.rows(route.inputs)
            build.assert_called_once_with(1.0)
            self.assertIs(model._records, records)
            self.assertEqual(model._models[0]["activation"], layer._model(1.0)["activation"])
            self.assertIs(network._cpu_bindings(1.0)[0][0], records[0])
            build.assert_called_once_with(1.0)

    def test_invalid_late_time_constant_does_not_publish_partial_models(self):
        model = team()
        route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS))
        model.train_routes([route], eta=0.001)
        before = [buffer[:] for buffer in parameters(model)]
        layer = model.experts[-1].network.layers[-1]
        layer.tau_m = array("f", [0.5]) * layer.outputs
        with self.assertRaisesRegex(ValueError, "tau_m"):
            model.train_routes([route], eta=0.001)
        self.assertIsNone(model._models)
        self.assertEqual(parameters(model), before)
        layer.tau_m[:] = array("f", [2.0]) * layer.outputs
        _, models, _ = model._bound()
        self.assertIs(models[-1]["tau_m"], layer.tau_m)
        layer.tau_m = None
        model.train_routes([route], eta=0.001)
        self.assertTrue(model._route_binding[0])

    def test_route_binding_tracks_activation_and_feedback_changes(self):
        model = team()
        layer = model.experts[0].network.layers[0]
        route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS))
        model.train_routes([route], eta=0.001)
        self.assertTrue(model._route_binding[0])
        layer.activation = "logistic" if layer.activation != "logistic" else "tanh"
        model.rows(route.inputs)
        model.train_routes([route], eta=0.001)
        self.assertEqual(model._route_binding[1][0], layer._model(1.0)["activation"])
        layer.backward_weights = array("f", layer.weights)
        layer.error_slope = zeros(len(layer.rates))
        layer.aligned_weights = zeros(len(layer.weights))
        model.train_routes([route], eta=0.001)
        self.assertFalse(model._route_binding[0])
        self.assertIs(model._route_binding[1][0]["backward"], layer.backward_weights)

    def test_unrelated_changes_reuse_records_but_do_not_hide_expert_edits(self):
        model = team(optimizer="adam")
        other = team()
        route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS))
        model.train_routes([route], eta=0.001)
        records, binding, moments = model._records, model._route_binding, model._moment_buffers
        other.experts[0].network.layers[0].eta_scale = 0.25
        model.router.network.layers[0].eta_scale = 0.5
        model.train_routes([route], eta=0.001)
        self.assertIs(model._records, records)
        self.assertIs(model._route_binding, binding)
        self.assertIs(model._moment_buffers, moments)
        layer = model.experts[-1].network.layers[-1]
        layer.weights = array("f", layer.weights)
        other.experts[0].network.layers[0].eta_scale = 0.75
        model.train_routes([route], eta=0.001)
        self.assertIsNot(model._records, records)
        self.assertIs(model._records[-1]["weights"], layer.weights)
        self.assertIs(model._moment_buffers, moments)
        layer.velocity = array("f", layer.velocity)
        model.train_routes([route], eta=0.001)
        self.assertIsNot(model._moment_buffers, moments)
        self.assertTrue(any(buffer is layer.velocity for buffer in model._moment_buffers))

    def test_failed_refresh_keeps_records_until_all_experts_validate(self):
        model = team()
        records, _, layout = model._bound()
        first = model.experts[0].network.layers[0]
        last = model.experts[-1].network.layers[-1]
        first.weights = array("f", first.weights)
        saved = last.bias
        last.bias = zeros(0)
        with self.assertRaisesRegex(ValueError, "bias expects"):
            model._bound()
        self.assertIs(model._records, records)
        self.assertIs(model._parts[0][0][0], records[0])
        last.bias = saved
        refreshed, _, same_layout = model._bound()
        self.assertIs(same_layout, layout)
        self.assertIs(refreshed[0]["weights"], first.weights)
        self.assertIs(refreshed[-1]["bias"], saved)

    def test_new_hidden_width_rebuilds_gradient_offsets(self):
        model = team()
        _, _, layout = model._bound()
        offsets = list(model._offsets)
        # Exercise the internal layout change with the same input and output widths.
        model.experts[1].network._layers = network(INPUTS, 6, OUTPUTS).layers
        _, _, changed = model._bound()
        self.assertIsNot(changed, layout)
        extra = 2 * (INPUTS + 1 + OUTPUTS)
        self.assertEqual(list(model._offsets), offsets[:2] + [size + extra for size in offsets[2:]])
        self.assertEqual(len(model._gradients), offsets[-1] + extra)

    def test_compact_bindings_observe_in_place_plasticity_changes(self):
        for entry, options in (("train_sgd_routes", {}), ("train_moment_routes", {"optimizer": "adam"}),
                               ("train_moment_routes", {"momentum": 0.5})):
            with self.subTest(options=options):
                self.check_plasticity(entry, options)

    def check_plasticity(self, entry, options):
        model = team(keep=1, **options)
        model.sleep(1)
        model.sleep(2)
        route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS))
        layer = model.experts[0].network.layers[0]
        with patch.object(_cpu, entry, wraps=getattr(_cpu, entry)) as plain:
            model.train_routes([route], eta=0.001)
            self.assertEqual(plain.call_count, 1)
            before = layer.weights[:]
            layer.plasticity.extend(zeros(len(layer.weights) + len(layer.bias)))
            model.train_routes([route], eta=0.001)
            self.assertEqual(plain.call_count, 1)
            self.assertEqual(layer.weights, before)
            del layer.plasticity[:]
            model.train_routes([route], eta=0.001)
            self.assertEqual(plain.call_count, 2)
            self.assertNotEqual(layer.weights, before)

    def test_partial_refresh_preserves_mixed_depth_offsets_and_live_buffers(self):
        def mixed():
            return ExpertNetwork([network(INPUTS, 5, 4, OUTPUTS), network(INPUTS, OUTPUTS),
                                  network(INPUTS, 4, OUTPUTS)], network(INPUTS, 3), keep=2)

        model, reference = mixed(), mixed()
        route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS), input_signals=True)
        for current in (model, reference):
            current.train_routes([route], eta=0.001)
            current.experts[0].network.layers[1].activation = "tanh"
            last = current.experts[2].network.layers[0]
            last.activation = "relu"
            last.plasticity = zeros(0)
        reference._route_binding = None
        self.assertEqual(model.train_routes([route], eta=0.001), reference.train_routes([route], eta=0.001))
        self.assertEqual(model._route_binding[1], reference._route_binding[1])
        self.assertEqual(parameters(model), parameters(reference))
        for current in (model, reference):
            last = current.experts[2].network.layers[0]
            last.plasticity.extend(zeros(len(last.weights) + len(last.bias)))
        with patch.object(_cpu, "train_sgd_routes", wraps=_cpu.train_sgd_routes) as plain:
            model.train_routes([route], eta=0.001)
            plain.assert_not_called()
        reference.train_routes([route], eta=0.001)
        self.assertEqual(parameters(model), parameters(reference))

    def test_sgd_binding_checks_the_last_experts_optional_buffers(self):
        model = team()
        route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS))
        last = model.experts[-1].network.layers[-1]
        with patch.object(_cpu, "train_sgd_routes", wraps=_cpu.train_sgd_routes) as plain:
            model.train_routes([route], eta=0.001)
            self.assertEqual(plain.call_count, 1)
            for buffer in (last.velocity, last.second_moment, last.plasticity):
                buffer.extend(zeros(len(last.weights) + len(last.bias)))
                model.train_routes([route], eta=0.001)
                self.assertEqual(plain.call_count, 1)
                del buffer[:]
            model.train_routes([route], eta=0.001)
            self.assertEqual(plain.call_count, 2)

    def test_native_usage_accumulates_until_the_live_list_is_requested(self):
        model, route = single_awake_route()
        model.train_routes([route, route], eta=0.001)
        model.wake(1)
        model.sleep(0)
        model.train_routes([route], eta=0.001)
        self.assertEqual(model._route_usage.tolist(), [2 * ROWS, ROWS, 0])
        counts = model.usage
        counts[1] = 0
        model.train_routes([route], eta=0.001)
        self.assertIs(model.usage, counts)
        self.assertEqual(counts, [2 * ROWS, ROWS, 0])
        model.split(1)
        self.assertEqual(counts, [2 * ROWS, ROWS, 0, 0])

    def test_unobserved_usage_survives_interactive_training_and_growth(self):
        model, route = single_awake_route()
        model.train_routes([route], eta=0.001)
        model.rows(route.inputs)
        model.backward(route.signals)
        model.step(0.001)
        added = model.split(0)
        model.sleep(added)
        model.remove(1)
        model.train_routes([route], eta=0.001)
        self.assertEqual(model._route_usage.tolist(), [3 * ROWS, 0, 0])
        self.assertEqual(model.usage, [3 * ROWS, 0, 0])

    def test_usage_inspected_during_dispatch_sees_only_committed_counts(self):
        for optimizer, entry in (("sgd", "train_sgd_routes"), ("adam", "train_moment_routes")):
            model, route = single_awake_route(optimizer)
            model.train_routes([route], eta=0.001)
            train = getattr(_cpu, entry)

            def inspect(*args):
                result = train(*args)
                self.assertEqual(model.usage, [ROWS, 0, 0])
                return result

            with patch.object(_cpu, entry, side_effect=inspect):
                model.train_routes([route], eta=0.001)
            self.assertEqual(model.usage, [2 * ROWS, 0, 0])

    def test_native_usage_can_fill_the_last_slot_and_skip_saturated_sleepers(self):
        model = team(keep=2)
        model.sleep(2)
        route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS))
        maximum = (1 << 64) - 1
        train = _cpu.train_sgd_routes

        def near_limit(*args):
            usage = args[7]["usage"]
            usage[:] = array("Q", [maximum - ROWS, maximum - ROWS, maximum])
            self.assertTrue(train(*args))
            self.assertEqual(list(usage), [maximum] * 3)
            return True

        with patch.object(_cpu, "train_sgd_routes", side_effect=near_limit):
            model.train_routes([route], eta=0.001)

    def test_route_usage_rolls_over_to_unbounded_python_counts(self):
        for optimizer in ("sgd", "adam"):
            model, route = single_awake_route(optimizer)
            model._route_usage[0] = model._usage_bound = (1 << 64) - ROWS
            model.train_routes([route], eta=0.001)
            self.assertEqual(model.usage, [1 << 64, 0, 0])
            self.assertEqual(model.experts[0].network._adam_steps, int(optimizer == "adam"))

    def test_failed_sequence_does_not_publish_partial_usage(self):
        model = team(keep=1)
        route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS))

        def reject(*args):
            args[7]["usage"][0] += 1
            return False

        with patch.object(_cpu, "train_sgd_routes", side_effect=reject):
            with self.assertRaisesRegex(ValueError, "native route training rejected"):
                model.train_routes([route], eta=0.001)
        self.assertEqual(model.usage, [0, 0, 0])

    def test_reused_route_storage_resets_pending_experts(self):
        model = team(keep=1, optimizer="adam")
        route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS))
        model.sleep(1)
        model.sleep(2)
        first, = model.train_routes([route], eta=0.001)
        saved = first[0][:]
        places, pending = model._places, model._route_pending
        model.wake(1)
        model.sleep(0)
        model.train_routes([route], eta=0.001)
        self.assertIs(model._places, places)
        self.assertIs(model._route_pending, pending)
        self.assertEqual(first[0], saved)
        self.assertEqual(model._route_usage.tolist(), [ROWS, ROWS, 0])
        self.assertEqual(model.usage, [ROWS, ROWS, 0])
        self.assertEqual([expert.network._adam_steps for expert in model.experts], [1, 1, 0])
        model.rows(noise(INPUTS))
        self.assertEqual(model.chosen, [[1]])
        self.assertEqual(len(model._places), 1)

    def test_late_expert_shape_rejected_before_first_update(self):
        model = team(keep=1)
        routes = [TrainingRoute(noise(INPUTS, seed), noise(OUTPUTS)) for seed in (0, 1)]
        reference = team(keep=1)
        reference.train_routes(routes[:1], eta=0.001)
        early = reference.chosen[0][0]
        reference.train_routes(routes[1:], eta=0.001)
        late = reference.chosen[0][0]
        self.assertNotEqual(early, late)
        model._bound()
        # Keep the total parameter count unchanged while breaking both matrices.
        first, last = model.experts[late].network.layers
        last.weights.append(first.weights.pop())
        initial = [values[:] for values in parameters(model)]
        with self.assertRaises(ValueError):
            model.train_routes(routes, eta=0.001)
        self.assertEqual(parameters(model), initial)
        self.assertFalse(any(model.usage))

    def test_resized_adam_buffer_rejects_before_router_step(self):
        model = team(optimizer="adam")
        route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS))
        model.train_routes([route], eta=0.001)
        for expert in model.experts:
            expert.network.layers[-1].second_moment.pop()
        initial = [values[:] for values in parameters(model)]
        with self.assertRaises(ValueError):
            model.train_routes([route], eta=0.001)
        self.assertEqual(parameters(model), initial)
        self.assertFalse(any(model._gradients))

    def test_repeated_adam_routes_refresh_replaced_and_cleared_moments(self):
        model = team(optimizer="adam")
        route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS))
        model.train_routes([route], eta=0.001)
        layer = model.experts[0].network.layers[0]
        buffers = model._moment_buffers
        model.train_routes([route], eta=0.001)
        self.assertIs(model._moment_buffers, buffers)
        del layer.velocity[:]
        model.train_routes([route], eta=0.001)
        self.assertEqual(len(layer.velocity), len(layer.weights) + len(layer.bias))
        layer.second_moment = array("f")
        model._bound()
        model.train_routes([route], eta=0.001)
        self.assertEqual(len(layer.second_moment), len(layer.velocity))
        self.assertIs(model._records[0]["second_moment"], layer.second_moment)

    def test_public_validation_preserves_pending_gradients(self):
        model = team()
        route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS))
        with self.assertRaises(ValueError):
            model.train_routes([], eta=0.001)
        with self.assertRaises(ValueError):
            model.train_routes([route, TrainingRoute(route.inputs, [])], eta=0.001)
        model.rows(route.inputs)
        model.backward(route.signals)
        with self.assertRaises(RuntimeError):
            model.train_routes([route], eta=0.001)
        model.step(0.001)

    def test_independent_layers_need_no_recurrent_buffers(self):
        for options in ({}, {"optimizer": "adam"}, {"momentum": 0.8}):
            with self.subTest(**options):
                self.exercise(8, 2, True, independent=True, **options)

    def test_multiple_updates(self):
        self.exercise(3, 2, False)

    def test_sparse_accumulation(self):
        self.exercise(32, 2, True, optimizer="adam")

    def test_single_choice_skips_router_backward_storage(self):
        model = team(keep=1)
        route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS), input_signals=True)
        with patch.object(_cpu, "train_sgd_routes", wraps=_cpu.train_sgd_routes) as train:
            (_, below), = model.train_routes([route], eta=0.001)
        self.assertEqual(len(below), ROWS * INPUTS)
        router = train.call_args.args[8]
        self.assertEqual(len(router["gradients"]), 0)
        self.assertEqual(len(router["below"]), 0)

    def test_single_choice_leaves_router_unchanged(self):
        self.exercise(8, 1, True, momentum=0.8)
