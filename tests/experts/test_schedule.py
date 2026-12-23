"""Update scheduling across dense and nested expert routes."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, Any
import unittest
from unittest.mock import patch

from elisa_learn import _cpu
from elisa_learn.experts import PackedTrainingRoutes

if TYPE_CHECKING:
    from collections.abc import Iterator

    from elisa_learn.experts import TrainingRoute


class ScheduleTests(unittest.TestCase):
    def test_rate_snapshot_checks_fp32_encodings_before_dispatch(self) -> None:
        def schedule(last: int) -> PackedTrainingRoutes:
            rates = array("f")
            rates.frombytes(array("I", [0x3F800000, last]).tobytes())
            return PackedTrainingRoutes([0.0], [0.0], [0, 0], batch_size=1, rates=rates)

        for word in (0x7F800000, 0xFF800000, 0x7FC00000, 0x7F800001, 0xFFC00000):
            with self.subTest(word=word), self.assertRaisesRegex(ValueError, "one finite learning rate"):
                schedule(word)
        for word in (0, 1, 0x80000000, 0x7F7FFFFF):
            with self.subTest(word=word):
                self.assertEqual(schedule(word)._rates.tobytes(), array("I", [0x3F800000, word]).tobytes())

    def test_training_keeps_the_exact_snapshot_checked_by_elisa(self) -> None:
        rates = array("f", [0.25])
        validate = _cpu.finite_fp32_bits

        def check(words: memoryview[int]) -> bool:
            self.assertTrue(words.readonly)
            rates[0] = float("nan")
            return validate(words)

        with patch.object(_cpu, "finite_fp32_bits", side_effect=check) as checker:
            schedule = PackedTrainingRoutes([0.0], [0.0], [0], batch_size=1, rates=rates)
        checker.assert_called_once()
        self.assertIs(schedule._rates.obj, checker.call_args.args[0].obj)
        self.assertEqual(list(schedule._rates), [0.25])

    def test_prefix_and_mask_schedules_agree_across_routes_and_reset(self) -> None:
        depths = array("I", [1, 0, 2, 1, 0])
        mask, prefix = array("I", [0]) * 5, array("I", [0]) * 6
        active, nested = array("I", [0]) * 5, array("I", [0]) * 5
        for reset, rows, expected in (
            (True, [0, 0, 2, 2, 2, 3], [1, 4]),
            (False, [0, 1, 1, 1, 3, 3], [0, 1, 3, 4]),
            (False, [0, 1, 2, 2, 2, 2], [0, 1, 3, 4]),
            (True, [0, 0, 0, 3, 3, 3], [2]),
        ):
            for update, storage in ((_cpu.schedule_team, prefix), (_cpu.remember_team, mask)):
                counts = update(depths, array("I", rows), reset, storage, active, nested)
                self.assertEqual(list(active[:counts["active"]]), expected)
                self.assertEqual(list(nested[:counts["nested"]]), [i for i in expected if not depths[i]])
            self.assertEqual(list(mask), [b - a for a, b in zip(prefix, prefix[1:])])

    def test_reward_preserves_prior_gradients_and_only_adds_routers(self) -> None:
        depths = array("I", [1, 0, 2, 0])
        prefix = array("I", [0]) * 5
        active, nested = array("I", [0]) * 4, array("I", [0]) * 4
        for schedule, reset, rows, expected in (
            (_cpu.schedule_team, True, [0, 1, 1, 1, 1], [0]),
            (_cpu.schedule_routers, False, [0, 0, 2, 3, 3], [0, 1]),
            (_cpu.schedule_routers, False, [0, 0, 1, 2, 3], [0, 1, 3]),
            (_cpu.schedule_team, False, [0, 0, 1, 2, 2], [0, 1, 2, 3]),
            (_cpu.schedule_routers, True, [0, 2, 2, 3, 4], [3]),
            (_cpu.schedule_routers, True, [0, 2, 2, 3, 3], []),
        ):
            counts = schedule(depths, array("I", rows), reset, prefix, active, nested)
            self.assertEqual(list(active[:counts["active"]]), expected)
            self.assertEqual(list(nested[:counts["nested"]]), [i for i in expected if not depths[i]])
            self.assertEqual(list(prefix), [sum(i < end for i in expected) for end in range(5)])

    def test_short_buffers_leave_the_previous_schedule_intact(self) -> None:
        for index in (1, 3, 4, 5):
            args = [array("I", [0, 1]), array("I", [0, 2, 3]), True,
                    array("I", [0, 0, 1]), array("I", [1, 1]), array("I", [1, 1])]
            args[index] = args[index][:-1]
            before = [buffer[:] for buffer in args[3:]]
            self.assertEqual(_cpu.schedule_routers(*args), dict(active=0, nested=0))
            self.assertEqual(args[3:], before)

    def test_cold_route_binding_preserves_existing_adam_storage(self) -> None:
        from elisa_learn import MultilayerGLE
        from elisa_learn.experts import ExpertNetwork

        from .test_network import INPUTS, OUTPUTS, network

        names = ("velocity", "second_moment")
        for kept, missing in (names, names[::-1]):
            with self.subTest(kept=kept):
                layers = network(INPUTS, 4, OUTPUTS).layers
                layer = layers[0]
                size = len(layer.weights) + len(layer.bias)
                existing = array("f", [0.25]) * size
                setattr(layer, kept, existing)
                expert = MultilayerGLE(layers)
                team = ExpertNetwork([expert, network(INPUTS, OUTPUTS)], network(INPUTS, 2), keep=2)
                existing.pop()
                with self.assertRaisesRegex(ValueError, kept):
                    team._bound(names, defer_models=True)
                self.assertFalse(getattr(layer, missing))
                existing.append(0.25)
                expert = MultilayerGLE(layers)
                team = ExpertNetwork([expert, network(INPUTS, OUTPUTS)], network(INPUTS, 2), keep=2)
                records, _, _ = team._bound(names, defer_models=True)
                binding, _ = expert._cpu_bindings(1.0, defer_models=True)
                self.assertIs(records[0], binding[0])
                self.assertIs(records[0][kept], existing)
                self.assertEqual(records[0][missing], array("f", [0]) * size)

    def test_mixed_depth_moment_edits_publish_together_after_validation(self) -> None:
        from elisa_learn.experts import ExpertNetwork
        from .test_network import INPUTS, OUTPUTS, network

        for names in (("velocity",), ("velocity", "second_moment")):
            with self.subTest(names=names):
                experts = [network(INPUTS, 5, 4, OUTPUTS), network(INPUTS, OUTPUTS),
                           network(INPUTS, 4, OUTPUTS)]
                model = ExpertNetwork(experts, network(INPUTS, 3), keep=2)
                model._bound(names)
                before = model._moment_buffers
                original = tuple(before)
                first, last = experts[0].layers[1], experts[-1].layers[-1]
                first.velocity = array("f", first.velocity)
                setattr(last, names[-1], array("f", [1]))
                with self.assertRaisesRegex(ValueError, names[-1]):
                    model._bound(names)
                self.assertIs(model._moment_buffers, before)
                setattr(last, names[-1], array("f", original[-1]))
                model._bound()
                self.assertEqual(model._moment_names, names)
                expected = [getattr(layer, name) for expert in experts for layer in expert.layers for name in names]
                for old, saved, current, wanted in zip(before, original, model._moment_buffers, expected, strict=True):
                    self.assertIs(old, saved)
                    self.assertIs(current, wanted)

    def test_replacing_a_bound_network_repositions_later_experts(self) -> None:
        from .test_network import INPUTS, OUTPUTS, network, team

        model = team()
        replacement = network(INPUTS, 5, 4, OUTPUTS)
        model._bound(defer_models=True)
        model.experts[0].network._take_over(replacement)
        records, _, layout = model._bound(defer_models=True)
        self.assertEqual(list(layout["depths"]), [3, 2, 2])
        self.assertIs(records[0]["weights"], replacement.layers[0].weights)

        # Upgrading to full models must retain the new layer offsets.
        model._bound()
        last = model.experts[-1].network.layers[0]
        last.weights = array("f", last.weights)
        refreshed, _, _ = model._bound()
        self.assertIs(refreshed[5]["weights"], last.weights)
        self.assertIs(refreshed[4], records[4])

    def test_cleared_moments_only_restart_affected_experts(self) -> None:
        from unittest.mock import patch

        from elisa_learn.experts import ExpertNetwork
        from .test_network import INPUTS, OUTPUTS, network

        first = network(INPUTS, 5, 4, OUTPUTS)
        middle = network(INPUTS, OUTPUTS)
        last = network(INPUTS, 4, OUTPUTS)
        model = ExpertNetwork([first, middle, last], network(INPUTS, 3), keep=2)
        names = ("velocity", "second_moment")
        before, _, _ = model._bound(names)
        del first.layers[1].velocity[:]
        del first.layers[2].second_moment[:]
        del last.layers[-1].second_moment[:]
        with patch.object(middle, "_start_moments", side_effect=AssertionError("untouched expert")):
            records, _, _ = model._bound(names)
        self.assertIs(records[3], before[3])
        for index, name in ((1, "velocity"), (2, "second_moment"), (5, "second_moment")):
            self.assertTrue(records[index][name])
            self.assertFalse(any(records[index][name]))
            self.assertIsNot(records[index][name], before[index][name])
        self.assertIs(model._bound(names)[0], records)

    def test_reallocated_moments_do_not_invalidate_their_own_binding(self) -> None:
        from .test_network import team

        for names in (("velocity",), ("velocity", "second_moment")):
            with self.subTest(names=names):
                model = team()
                model._bound(names, defer_models=True)
                first = model.experts[0].network.layers[0]
                last = model.experts[-1].network.layers[-1]
                setattr(first, names[-1], array("f"))
                last.velocity = array("f")
                records, _, _ = model._bound(names, defer_models=True)
                self.assertTrue(records[0][names[-1]])
                self.assertIs(records[0][names[-1]], getattr(first, names[-1]))
                self.assertTrue(last.velocity)
                self.assertIs(records[-1]["velocity"], last.velocity)
                self.assertIs(model._bound(names, defer_models=True)[0], records)

                last.velocity = array("f", last.velocity)
                refreshed, _, _ = model._bound(names, defer_models=True)
                self.assertIs(refreshed[-1]["velocity"], last.velocity)

    def test_router_reuses_only_cleared_gradients_after_a_complete_sequence(self) -> None:
        from unittest.mock import patch

        from elisa_learn.experts import TrainingRoute

        from .test_network import INPUTS, OUTPUTS, ROWS, noise, team

        route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS))
        for failure in (False, RuntimeError("interrupted")):
            model, reference = team(), team()
            self.assertEqual(model.train_routes([route], eta=0.001), reference.train_routes([route], eta=0.001))
            first = model._router_gradients
            self.assertFalse(any(first))
            self.assertEqual(model.train_routes([route], eta=0.001), reference.train_routes([route], eta=0.001))
            self.assertIs(model._router_gradients, first)
            self.assertFalse(any(first))

            def interrupt(*args: object) -> bool:
                self.assertIs(args[8]["gradients"], first)
                first[0] = 42
                if failure:
                    raise failure
                return False

            with patch.object(_cpu, "train_sgd_routes", side_effect=interrupt):
                with self.assertRaises(RuntimeError if failure else ValueError):
                    model.train_routes([route], eta=0.001)
            self.assertIsNone(model._router_gradients)
            self.assertEqual(model.train_routes([route], eta=0.001), reference.train_routes([route], eta=0.001))
            self.assertIsNot(model._router_gradients, first)

    def test_failed_routes_discard_partial_expert_gradients_before_retry(self) -> None:
        from unittest.mock import patch

        from elisa_learn.experts import TrainingRoute

        from .test_network import INPUTS, OUTPUTS, ROWS, noise, parameters, team

        route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS))
        for optimizer, entry in (("sgd", "train_sgd_routes"), ("adam", "train_moment_routes")):
            for interrupted in (False, True):
                with self.subTest(optimizer=optimizer, interrupted=interrupted):
                    model, reference = team(keep=1, optimizer=optimizer), team(keep=1, optimizer=optimizer)
                    for trainer in (model, reference):
                        trainer.sleep(1)
                        trainer.sleep(2)
                        trainer.train_routes([route], eta=0.001)

                    def partial(*args: object) -> bool:
                        gradients = args[7]["gradients"]
                        gradients[0] = 42
                        gradients[-1] = 13
                        if interrupted:
                            raise KeyboardInterrupt
                        return False

                    with patch.object(_cpu, entry, side_effect=partial):
                        with self.assertRaises(KeyboardInterrupt if interrupted else ValueError):
                            model.train_routes([route], eta=0.001)
                    self.assertEqual(model.train_routes([route], eta=0.001),
                                     reference.train_routes([route], eta=0.001))
                    self.assertEqual(parameters(model), parameters(reference))
                    self.assertFalse(any(model._gradients))

    def test_native_adam_reserves_only_awake_update_slots(self) -> None:
        from unittest.mock import patch

        from elisa_learn.experts import TrainingRoute
        from .test_routes import single_awake_route

        model, route = single_awake_route("adam")
        accumulate = TrainingRoute(route.inputs, route.signals, update=False)
        train = _cpu.train_moment_routes
        maximum = 2**32 - 1

        def near_limit(*args: Any) -> bool:
            steps = args[7]["steps"]
            steps[:] = array("I", [maximum - 1, maximum, maximum])
            self.assertFalse(train(*args))
            self.assertFalse(any(args[7]["usage"]))
            self.assertFalse(any(args[4][0]["answers"]))
            steps[0] = maximum - 2
            # With enough clock space, a malformed final route must still
            # reject the whole sequence before the first optimizer update.
            routes = args[4]
            malformed = [*routes[:-1], {**routes[-1], "signals": array("f")}]
            self.assertFalse(train(*args[:4], malformed, *args[5:]))
            self.assertEqual(list(steps), [maximum - 2, maximum, maximum])
            self.assertFalse(any(args[7]["usage"]))
            self.assertFalse(any(routes[0]["answers"]))
            self.assertTrue(train(*args))
            self.assertEqual(list(steps), [maximum] * 3)
            return True

        with patch.object(_cpu, "train_moment_routes", side_effect=near_limit):
            model.train_routes([accumulate, route, route], eta=0.001)

    def test_rejected_sequence_preserves_published_adam_clocks(self) -> None:
        from unittest.mock import patch

        from .test_routes import single_awake_route

        model, route = single_awake_route("adam")
        model.train_routes([route], eta=0.001)
        committed = model._taken
        self.assertEqual(list(committed), [1, 0, 0])
        model.experts[1].network._adam_steps = 2**40

        def reject(*args: object) -> bool:
            steps = args[7]["steps"]
            self.assertEqual(list(steps), [1, 2**31, 0])
            steps[0] += 1
            return False

        with patch.object(_cpu, "train_moment_routes", side_effect=reject):
            with self.assertRaisesRegex(ValueError, "native route training rejected"):
                model.train_routes([route], eta=0.001)
        self.assertIs(model._taken, committed)
        self.assertEqual(list(committed), [1, 0, 0])
        model.wake(1)
        model.sleep(0)
        model.train_routes([route], eta=0.001)
        self.assertEqual([expert.network._adam_steps for expert in model.experts], [1, 2**40 + 1, 0])

    def test_sequence_reserves_rates_before_a_wider_expert_can_be_selected(self) -> None:
        from unittest.mock import patch

        from elisa_learn.experts import ExpertNetwork, TrainingRoute
        from .test_network import INPUTS, OUTPUTS, network, noise, parameters

        experts = [network(INPUTS, width, OUTPUTS, seed=index) for index, width in enumerate((8, 5, 4))]
        model = ExpertNetwork(experts, network(INPUTS, 5, 3, seed=55), keep=1, optimizer="adam")
        routes = [TrainingRoute(noise(INPUTS, seed), noise(OUTPUTS)) for seed in (0, 1)]
        train = _cpu.train_moment_routes

        def limited(*args: Any) -> bool:
            args[7]["rates"] = array("f", [0]) * (4 + OUTPUTS)
            return train(*args)

        initial = [values[:] for values in parameters(model)]
        with patch.object(_cpu, "train_moment_routes", side_effect=limited):
            with self.assertRaisesRegex(ValueError, "native route training rejected"):
                model.train_routes(routes, eta=0.001)
            self.assertEqual(parameters(model), initial)
            self.assertFalse(any(model._taken))
            model.sleep(0)
            model.sleep(1)
            model.train_routes(routes, eta=0.001)
            self.assertEqual(model.usage, [0, 0, 2])

    def test_compact_rate_capacity_uses_widest_distinct_awake_members(self) -> None:
        from unittest.mock import patch

        from elisa_learn.experts import ExpertNetwork, TrainingRoute
        from .test_network import INPUTS, OUTPUTS, ROWS, network, noise

        experts = [network(INPUTS, width, OUTPUTS) for width in (4, 9, 5, 12)]
        model = ExpertNetwork(experts, network(INPUTS, 5, 4), keep=2)
        model.sleep(3)
        route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS))
        train = _cpu.train_sgd_routes
        required = ROWS * (9 + 5 + 2 * OUTPUTS)

        def limited(*args: Any) -> bool:
            args[7]["rates"] = array("f", [0]) * size
            if short_gradients:
                args[8]["gradients"] = array("f")
            return train(*args)

        with patch.object(_cpu, "train_sgd_routes", side_effect=limited):
            for size, short_gradients in ((required - 1, False), (required, True)):
                with self.assertRaisesRegex(ValueError, "native route training rejected"):
                    model.train_routes([route, route], eta=0.001)
                self.assertFalse(any(model._choice["starts"]))
            size, short_gradients = required, False
            model.train_routes([route, route], eta=0.001)
            self.assertEqual(sum(model.usage), 4 * ROWS)

    def test_route_matrix_borrows_are_independent_of_strided_snapshots(self) -> None:
        from elisa_learn.experts._routes import TrainingRoute, _pack

        matrix = memoryview(array("f", range(6))).cast("B").cast("f", (2, 3))
        strided = memoryview(array("f", range(8)))[::2]
        route = TrainingRoute(matrix, strided)

        def repeated(inputs: memoryview[Any], signals: memoryview[Any]) -> Iterator[TrainingRoute]:
            yield TrainingRoute(inputs, signals)
            strided[0] += 1
            yield TrainingRoute(inputs, signals)

        for inputs, signals, widths, shared, copied in (
            (matrix, strided, (3, 2), "inputs", "signals"),
            (strided, matrix, (2, 3), "signals", "inputs"),
        ):
            before = strided[0]
            _, (first, last), _, _ = _pack(repeated(inputs, signals), *widths)
            self.assertIs(first[shared], last[shared])
            self.assertEqual(first[copied][0], before)
            self.assertEqual(last[copied][0], before + 1)

        def released() -> Iterator[TrainingRoute]:
            yield route
            matrix.release()
            yield route

        with self.assertRaises(ValueError):
            _pack(released(), 3, 2)

    def test_streamed_routes_pin_flat_arrays_before_optimizer_preparation(self) -> None:
        from elisa_learn.experts import TrainingRoute
        from .test_network import INPUTS, OUTPUTS, ROWS, noise, team

        def batches() -> Iterator[TrainingRoute]:
            yield route
            buffer.pop()

        for field in ("inputs", "signals"):
            with self.subTest(field=field):
                model = team(optimizer="adam")
                route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS))
                buffer = getattr(route, field)
                networks = [model.router.network, *(expert.network for expert in model.experts)]
                before = [network.state_dict() for network in networks]
                with self.assertRaises(BufferError):
                    model.train_routes(batches(), eta=0.001)
                self.assertEqual([network.state_dict() for network in networks], before)
                self.assertEqual(model._step, 0)
                buffer.append(0)

    def test_invalid_route_flags_do_not_prepare_adam_or_train_earlier_batches(self) -> None:
        from elisa_learn.experts import TrainingRoute
        from .test_network import INPUTS, OUTPUTS, ROWS, noise, team

        def batches(field: str, value: object) -> Iterator[TrainingRoute]:
            yield route
            yield TrainingRoute(route.inputs, route.signals, **{field: value})

        route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS))
        for field in ("explore", "update", "input_signals"):
            for value in (0, 1, None, "false"):
                with self.subTest(field=field, value=value):
                    model = team(optimizer="adam")
                    networks = [model.router.network, *(expert.network for expert in model.experts)]
                    before = [network.state_dict() for network in networks]
                    with self.assertRaisesRegex(TypeError, field):
                        model.train_routes(batches(field, value), eta=0.001)
                    self.assertEqual([network.state_dict() for network in networks], before)
                    self.assertEqual(model._step, 0)
