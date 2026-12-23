"""Individual stochastic outcomes train the same EVLE block path as feature targets."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, Any, NoReturn
import unittest

from backends.block_device import BLOCKS_BUILT, BLOCK_DEVICE, NOT_BUILT
from elisa_learn import ContingentSuccessorPlanner, OutcomeSuccessor, SuccessorEvent

if TYPE_CHECKING:
    from collections.abc import Iterator

    from elisa_learn._types import Device, Dynamics


DOWN = SuccessorEvent((0.0,), -1.0, True)
UP = SuccessorEvent((0.0,), 1.0, True)
OPEN = SuccessorEvent((1.0,), 0.0, False)
SCHEMA = ((DOWN, UP), (OPEN, UP))
TIMING: Dynamics = {"dt": 0.125, "tau_m": 0.5, "tau_r": 0.125}


def make(batch: int = 2, device: Device = "cpu", events: tuple[tuple[SuccessorEvent, ...], ...] = SCHEMA,
         descriptors: tuple[tuple[float], tuple[float]] | None = None) -> OutcomeSuccessor:
    return OutcomeSuccessor.from_widths(batch, 1, (5, 3), events, device=device, seed=19,
                                        action_descriptors=descriptors, **TIMING)


class OutcomeLearning(unittest.TestCase):
    def test_known_events_follow_the_sorted_schema_and_reread_mutated_rows(self) -> None:
        model = make()
        actions = [[0, 1], (None, 1)]
        events = [(DOWN, OPEN), [None, UP]]
        # The second action offers OPEN before UP, in reverse global code order.
        from elisa_learn import _cpu

        known = model._known_rows(actions, events, 2)
        if getattr(_cpu, "__elisa_stable_i64_rows__", False):
            self.assertEqual(known, (array("I", [1, 2, 0, 2]), array("I", [1, 3, 0, 2]), 2))
        else:
            self.assertIsNone(known)
        first = model.encode(actions, events)
        actions[0][0] = 1
        events[0] = (OPEN, UP)
        events[1][1] = OPEN
        later = model.encode(actions, events)
        self.assertEqual(list(first.events), [1, 3, 0, 2])
        self.assertEqual(list(later.events), [3, 2, 0, 3])
        self.assertEqual(list(later.actions), [2, 2, 0, 2])
        self.assertEqual(model.encode(iter(actions), iter(events)), later)

    def test_native_outcome_views_compare_identity_and_check_lengths(self) -> None:
        from elisa_learn import _cpu

        class Token:
            def __eq__(self, other: object) -> NoReturn:
                raise AssertionError("the native catalog must not invoke user equality")

        event = Token()
        actions = [(0,)]
        events = [(event,)]
        executed = array("I", [0])
        targets = array("I", [0])

        def match(rows: list[Any], catalog: list[Any]) -> bool:
            return _cpu.known_outcomes(actions, rows, catalog, array("Q", [0, 1]),
                                       array("I", [2]), None, list, tuple, int, 1, executed, targets)

        self.assertTrue(match(events, [event]))
        self.assertEqual((executed[0], targets[0]), (1, 2))
        self.assertFalse(match(events, [Token()]))
        self.assertFalse(match([], [event]))
        self.assertFalse(match(events, []))

    def test_unfamiliar_events_use_value_lookup_and_preserve_schema_errors(self) -> None:
        model = make()
        equivalent = SuccessorEvent((0.0,), -1.0, True)
        actions = [(0, 1)]
        events = [(equivalent, OPEN)]
        self.assertIsNone(model._known_rows(actions, events, 2))
        self.assertEqual(list(model.encode(actions, events).events), [1, 3])
        with self.assertRaisesRegex(ValueError, "outside the event schema"):
            model.encode([(2**100, 1)], events)
        observation = [0.0]
        mutable = SuccessorEvent(observation, -1.0, True)
        model = make(events=((mutable, UP), (OPEN, UP)))
        self.assertEqual(list(model.encode(actions, [(mutable, OPEN)]).events), [1, 3])
        observation[0] = 2.0
        with self.assertRaisesRegex(ValueError, "event schema"):
            model.encode(actions, [(mutable, OPEN)])

    def test_large_offerings_fall_back_to_value_lookup(self) -> None:
        offered = tuple(SuccessorEvent((float(i),)) for i in range(20))
        model = make(events=(offered,))
        actions = [(0, 0)]
        events = [(offered[-1], offered[-2])]
        self.assertIsNone(model._known_rows(actions, events, 2))
        self.assertEqual(list(model.encode(actions, events).events), [20, 19])

    def test_encoded_action_is_the_index_checked_against_the_schema(self) -> None:
        class Once:
            calls = 0

            def __index__(self) -> int:
                self.calls += 1
                return self.calls - 1

        action = Once()
        log = make().encode([(action, None)], [(DOWN, None)])
        self.assertEqual(action.calls, 1)
        self.assertEqual(list(log.actions), [1, 0])
        self.assertEqual(list(log.events), [1, 0])

    def test_streamed_rows_capture_each_action_and_event_before_advancing(self) -> None:
        class Cursor:
            def __index__(self) -> int:
                return self.value

        def actions() -> Iterator[object]:
            cursor = Cursor()
            for cursor.value in (0, 1):
                yield cursor

        def events() -> Iterator[object]:
            observation = [0.0]
            event = SuccessorEvent(observation, 0.0, False)
            for observation[0] in (0.0, 1.0):
                yield event

        model = make(events=((SuccessorEvent((0.0,)),), (OPEN,)))
        log = model.encode([actions()], [events()])
        self.assertEqual(list(log.actions), [1, 2])
        self.assertEqual(list(log.events), [1, 2])

    def test_raw_transitions_check_membership_and_shape(self) -> None:
        model = make()
        for invalid in ((OPEN, OPEN), (DOWN, DOWN)):
            with self.assertRaisesRegex(ValueError, "event schema"):
                model.encode([(0, 1)], [invalid])
        for actions, events in [((0,), (DOWN, UP)), ((0, 1), (DOWN,)), ((0,), (DOWN,))]:
            with self.assertRaises(ValueError):
                model.encode([iter(actions)], [iter(events)])

    def test_index_conversion_cannot_replace_remaining_list_entries(self) -> None:
        class MutatingIndex:
            def __index__(self) -> int:
                actions.clear()
                events.clear()
                return 0

        actions, events = [MutatingIndex(), 1], [DOWN, OPEN]
        log = make().encode([actions], [events])
        self.assertEqual(list(log.actions), [1, 2])
        self.assertEqual(list(log.events), [1, 3])

    def test_direct_event_targets_validate_before_writing(self) -> None:
        from elisa_learn import _cpu

        values = array("f", [-1]) * 12
        row = array("f", [-1]) * 3
        for action, event in ((0, 1), (1, 0), (3, 2), (1, 4)):
            with self.assertRaises(_cpu.ReplayTargetError):
                _cpu.prediction_outcomes(array("I", [1, action]), array("I", [2, event]), 2,
                                         array("f"), row, values)
            self.assertEqual(list(values), [-1] * 12)
            self.assertEqual(list(row), [-1] * 3)

    def test_direct_and_replay_events_match_dense_bytes_with_dirty_scratch(self) -> None:
        from elisa_learn import _cpu

        actions = array("I", [1, 0, 2, 2, 1, 1])
        events = array("I", [1, 0, 3, 2, 2, 1])
        features = array("f", (float(event == column) for event in events for column in range(1, 4)))
        for coefficients in ([], [1, 2, 3, 4]):
            catalog = array("f", coefficients)
            size = 30 if coefficients else 36
            dense = array("f", [-1]) * size
            packed = array("f", [-1]) * size
            row = array("f", [-1]) * 3
            expected = _cpu.expand_prediction_targets(actions, features, 2, catalog, dense)
            actual = _cpu.prediction_outcomes(actions, events, 2, catalog, row, packed)
            self.assertEqual(actual, expected)
            self.assertEqual(actual, 5)
            self.assertEqual(dense.tobytes(), packed.tobytes())
            self.assertEqual(list(row), [0.] * 3)
            packed = array("f", [-2]) * size
            self.assertEqual(_cpu.prediction_event_codes(actions, events, 2, catalog, 3, packed), expected)
            self.assertEqual(dense.tobytes(), packed.tobytes())

            size = 30 if coefficients else 25
            dense = array("f", [-1]) * size
            packed = array("f", [-1]) * size
            counts = array("I", [0, 0])
            observed = array("I", [0, 0])
            row = array("f", [-1]) * 3
            _cpu.replay_targets(actions, features, 2, catalog, dense, counts)
            _cpu.replay_outcomes(actions, events, 2, catalog, row, packed, observed)
            self.assertEqual(dense.tobytes(), packed.tobytes())
            self.assertEqual(observed, counts)
            self.assertEqual(list(observed), [2, 3])
            self.assertEqual(list(row), [0.] * 3)
            packed = array("f", [-2]) * size
            observed = array("I", [7, 7])
            _cpu.replay_event_codes(actions, events, 2, catalog, 3, packed, observed)
            self.assertEqual(dense.tobytes(), packed.tobytes())
            self.assertEqual(observed, counts)

    def test_schema_target_writers_reject_valid_codes_for_the_wrong_action(self) -> None:
        from elisa_learn import _cpu

        actions, events = array("I", [1, 2]), array("I", [1, 2])
        offsets, allowed = array("Q", [0, 1, 2]), array("I", [1, 2])
        catalog = array("f", [1, 1])
        for writer, outputs in ((_cpu.schema_prediction_event_codes, ()),
                                (_cpu.schema_replay_event_codes, (array("I", [7]),))):
            packed = array("f", [-1]) * 6
            checked = (actions, events, 2, catalog, 2, offsets, allowed, packed, *outputs)
            self.assertEqual(writer(*checked), None if outputs else 2)
            previous = packed.tobytes()
            self.assertEqual(list(outputs[0]) if outputs else [], [2] if outputs else [])
            events[1] = 1
            with self.assertRaises(_cpu.ReplayTargetError) as failure:
                writer(*checked)
            self.assertEqual(failure.exception.variant, "Schema")
            self.assertEqual(packed.tobytes(), previous)
            self.assertEqual(list(outputs[0]) if outputs else [], [2] if outputs else [])
            events[1] = 2

    def test_event_width_is_checked_before_writing(self) -> None:
        from elisa_learn import _cpu

        for width in (0, 2, 4, (1 << 64) - 1):
            packed = array("f", [-1]) * 5
            observed = array("I", [7])
            args = array("I", [1]), array("I", [1]), 1, array("f", [1, 2]), width, packed
            for operation, outputs in ((_cpu.prediction_event_codes, ()), (_cpu.replay_event_codes, (observed,))):
                with self.assertRaises(_cpu.ReplayTargetError) as failure:
                    operation(*args, *outputs)
                self.assertEqual(failure.exception.variant, "Shape")
                self.assertEqual(list(packed), [-1] * 5)
                self.assertEqual(list(observed), [7])

    def test_invalid_event_replay_leaves_outputs_untouched(self) -> None:
        from elisa_learn import _cpu

        for action, event in ((0, 1), (1, 0), (3, 2), (1, 4)):
            packed = array("f", [-1]) * 9
            observed = array("I", [7])
            row = array("f", [-1]) * 3
            with self.assertRaises(_cpu.ReplayTargetError):
                _cpu.replay_outcomes(array("I", [1, action]), array("I", [2, event]), 2,
                                     array("f"), row, packed, observed)
            self.assertEqual(list(packed), [-1] * 9)
            self.assertEqual(list(observed), [7])
            self.assertEqual(list(row), [-1] * 3)

    def test_observation_reward_and_terminal_stay_coupled(self) -> None:
        model = make()
        distribution = model.distribution(0, (0.3, 0.7, 100))
        self.assertEqual([item.observation for item in distribution], [DOWN.observation, UP.observation])
        self.assertEqual([item.reward for item in distribution], [-1.0, 1.0])
        self.assertAlmostEqual(distribution[1].probability, 0.7)
        self.assertTrue(all(item.terminal for item in distribution))
        self.assertEqual(model.distribution(0, (1e308, -1e308, 0))[0].probability, 1)
        self.assertEqual(model.distribution(0, (1e308, 1e308, 0))[0].probability, 0.5)
        with self.assertRaisesRegex(ValueError, "finite"):
            model.distribution(0, (0.0, 1.0, float("nan")))

    def test_unaggregated_draws_train_evle_and_feed_contingent_planning(self) -> None:
        model = make(4)
        before = tuple(model.predictor.network.layers[0].weights)
        action_log = [(0, 0, 0, 0), (1, 1, 1, 1)]
        outcomes = [(DOWN, UP, UP, UP), (OPEN, OPEN, OPEN, UP)]
        observations = [[(0.5,)] * 4, [(-0.7,)] * 4]
        for _ in range(100):
            model.train_blocks(observations, action_log, outcomes, block=2, eta=0.035, start=True)
        self.assertNotEqual(tuple(model.predictor.network.layers[0].weights), before)
        actor = model.with_batch(1)
        actor.predictor.observe([(0.5,)])
        state = actor.predictor.network.state_dict()
        planner = ContingentSuccessorPlanner((actor.predictor,), max_outcomes=actor.max_outcomes)
        result = planner.plan((0.5,), (1.0,), (0,), lambda _, action, raw: actor.distribution(action, raw),
                              horizon=1, max_evaluations=2)
        self.assertAlmostEqual(result.decision.expected_reward, 0.5, delta=0.025)
        self.assertEqual(result.decision.after((0.0,), terminal=True).probability, 1)
        self.assertEqual(actor.predictor.network.state_dict(), state)

    def test_invalid_mapping_leaves_state_unchanged_and_unobserved_frames_train(self) -> None:
        model = make()
        frames = [[(0.0,), (0.0,)], [(0.1,), (0.0,)]]
        actions = [(None, None), (0, 1)]
        initial = model.predictor.network.state_dict()
        for invalid in ([(None, None), (OPEN, UP)], [(DOWN, None), (DOWN, UP)], [(None, None), (None, UP)]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                model.train_blocks(frames, actions, invalid, block=2, eta=0.03, start=True)
            self.assertEqual(model.predictor.network.state_dict(), initial)
        self.assertGreater(model.train_blocks(frames, actions, [(None, None), (DOWN, UP)],
                                              block=2, eta=0.03, start=True), 0)

    def test_earlier_cue_changes_the_distribution_at_the_same_observation(self) -> None:
        model = OutcomeSuccessor.from_widths(8, 1, (8,), ((DOWN, UP),), seed=37,
                                             dt=0.125, tau_m=0.75, tau_r=0.125)
        initial = [(1.0,)] * 4 + [(-1.0,)] * 4
        frames = [initial, *([[(0.0,)] * 8] * 5)]
        actions = [(None,) * 8] * 5 + [(0,) * 8]
        events = [(None,) * 8] * 5 + [(UP, UP, UP, DOWN, UP, DOWN, DOWN, DOWN)]
        for _ in range(150):
            model.train_blocks(frames, actions, events, block=6, eta=0.035, start=True)
        actor = model.with_batch(1)
        for cue, expected in ((1.0, 0.75), (-1.0, 0.25)):
            actor.predictor.reset_state()
            rates = actor.predictor.encode([(cue,), *([(0.0,)] * 5)])
            hidden = tuple(rates[-1, 0, neuron] for neuron in range(rates.shape[2]))
            raw, = actor.predictor.predict(hidden)
            positive = next(outcome for outcome in actor.distribution(0, raw) if outcome.reward == 1)
            self.assertAlmostEqual(positive.probability, expected, delta=0.03)

    def test_cpu_event_schedule_matches_individual_fresh_batches(self) -> None:
        frames = [[(0.6,), (-0.4,)], [(0.0,), (0.0,)], [(-0.1,), (0.2,)]]
        actions = [(0, None), (1, 1), (1, 0)]
        events = [(DOWN, None), (OPEN, UP), (UP, DOWN)]
        for descriptors in (None, ((-1.0,), (1.0,))):
            with self.subTest(descriptors=descriptors):
                combined, separate = make(descriptors=descriptors), make(descriptors=descriptors)
                combined.train_blocks(frames, actions, events, block=1, eta=0.015, reset_each_block=True, passes=3)
                for _ in range(3):
                    for frame, chosen, observed in zip(frames, actions, events):
                        separate.train_blocks([frame], [chosen], [observed], block=1, eta=0.015, start=True)
                self.assertEqual(combined.predictor.network.state_dict(), separate.predictor.network.state_dict())

    def test_encoded_transitions_train_like_events_and_keep_their_schema(self) -> None:
        frames = [[(0.6,), (-0.4,)], [(0.0,), (0.0,)], [(-0.1,), (0.2,)]]
        actions = [(0, None), (1, 1), (1, 0)]
        events = [(DOWN, None), (OPEN, UP), (UP, DOWN)]
        direct, encoded = make(), make()
        codes = encoded.encode(actions, events)
        for _ in range(2):
            expected = direct.train_blocks(frames, actions, events, block=1, eta=0.015, reset_each_block=True)
            self.assertEqual(encoded.train_blocks(frames, codes, block=1, eta=0.015, reset_each_block=True), expected)
        self.assertEqual(encoded.predictor.network.state_dict(), direct.predictor.network.state_dict())
        with self.assertRaisesRegex(ValueError, "event schema"):
            make(events=((UP, DOWN), (OPEN, UP))).train_blocks(frames, codes, block=1, eta=0.015)
        with self.assertRaisesRegex(ValueError, "event schema"):
            encoded.train_blocks(frames, codes, events, block=1, eta=0.015)

    def test_encoded_events_must_belong_to_their_executed_action(self) -> None:
        model = make()
        log = model.encode([(0, 1)], [(DOWN, OPEN)])
        before = model.predictor.network.state_dict()
        for values in ([3, 3], [1, 1], [0, 3], [1], [1, 0xffffffff]):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "event schema"):
                changed = log._replace(events=memoryview(array("I", values)).toreadonly())
                model.train_blocks([[(0.0,), (0.1,)]], changed, block=1, eta=0.03)
        self.assertEqual(before, model.predictor.network.state_dict())

    def test_cpu_trainer_checks_late_events_before_updating_earlier_blocks(self) -> None:
        from unittest.mock import patch
        from elisa_learn import _cpu

        model = make()
        frames = [[(0.0,), (0.1,)]] * 3
        log = model.encode([(0, 1)] * 3, [(DOWN, OPEN)] * 3)
        values = array("I", log.events)
        values[-1] = values[0]
        changed = log._replace(events=memoryview(values).toreadonly())
        before = model.predictor.network.state_dict()
        with patch.object(_cpu, "valid_outcomes", side_effect=AssertionError("extra schema validation call")):
            with self.assertRaisesRegex(ValueError, "event schema"):
                model.train_blocks(frames, changed, block=1, eta=.03)
            self.assertEqual(before, model.predictor.network.state_dict())
            model.train_blocks(frames, log, block=1, eta=.03)
        self.assertNotEqual(before, model.predictor.network.state_dict())

    def test_replay_encoding_preserves_history_boundaries(self) -> None:
        model = make()
        log = model.encode([(0, 1, None)] * 2, [(DOWN, OPEN, None)] * 2, example_major=True)
        self.assertEqual(log.actions.shape, (2, 3))
        self.assertEqual(log.events.tolist(), [[1, 3, 0]] * 2)
        self.assertTrue(log.events.readonly)
        with self.assertRaisesRegex(ValueError, "layout"):
            model.train_blocks([], log, block=1, eta=0.03)
        with self.assertRaisesRegex(ValueError, "layout"):
            model.keep_replay([], model.encode([(0, 1)], [(DOWN, OPEN)]))
        with self.assertRaisesRegex(ValueError, "same shape"):
            model.keep_replay([], log._replace(events=log.events.cast("B").cast("I", (3, 2))))
        with self.assertRaisesRegex(ValueError, "event schema"):
            model.keep_replay([], log._replace(events=memoryview(array("I", [3, 1, 0] * 2)).cast("B").cast("I", (2, 3))))
        with self.assertRaisesRegex(ValueError, "at least one example"):
            model.encode([], [], example_major=True)

    def test_replaced_state_buffers_are_checked_again(self) -> None:
        model = make()
        frames, actions, events = [[(0.0,), (0.1,)]], [(0, 1)], [(DOWN, UP)]
        model.train_blocks(frames, actions, events, block=1, eta=0.03, start=True)
        layer = model.predictor.network._layers[0]
        layer.rates = layer.soma
        with self.assertRaisesRegex(ValueError, "independent FP32 arrays"):
            model.train_blocks(frames, actions, events, block=1, eta=0.03, start=True)

    @unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
    def test_flat_replay_checks_both_history_dimensions(self) -> None:
        model = make(device=BLOCK_DEVICE)
        actions, events = [(0, 1, None)] * 2, [(DOWN, OPEN, None)] * 2
        log = model.encode(actions, events, example_major=True)
        for inputs in ((log,), (actions, events)):
            with self.assertRaisesRegex(ValueError, "same examples and steps"):
                model.keep_replay([[(0.0,)] * 2] * 3, *inputs)
            with self.assertRaisesRegex(ValueError, "align with the observed histories"):
                model.keep_replay([[(0.0,)] * 3] * 3, *inputs)
            replay = model.keep_replay([[(0.0,)] * 3] * 2, *inputs)
            self.assertEqual(replay.replay.shape[:2], (2, 3))

    @unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
    def test_gpu_replay_matches_direct_and_preserves_event_schema(self) -> None:
        observations = [[(0.0,), (0.1,)], [(0.2,), (0.3,)]]
        actions, outcomes = [(None, None), (0, 1)], [(None, None), (DOWN, UP)]
        for descriptors in (None, ((-1.0,), (1.0,))):
            with self.subTest(descriptors=descriptors):
                direct = make(device=BLOCK_DEVICE, descriptors=descriptors)
                kept = make(device=BLOCK_DEVICE, descriptors=descriptors)
                replay = kept.keep_replay(*(tuple(zip(*data)) for data in (observations, actions, outcomes)))
                expected = direct.train_blocks(observations, actions, outcomes, block=2, eta=0.03, start=True)
                encoded = make(device=BLOCK_DEVICE, descriptors=descriptors)
                log = encoded.encode(actions, outcomes)
                loss = encoded.train_blocks(observations, log, block=2, eta=0.03, start=True)
                self.assertAlmostEqual(loss, expected, places=6)
                self.assertEqual(encoded.predictor.network.state_dict(), direct.predictor.network.state_dict())
                actual, = kept.train_replay(replay, ((0, 1),), eta=0.03)
                self.assertGreater(replay.device_bytes, 0)
                self.assertAlmostEqual(actual, expected, places=6)
                self.assertEqual(kept.predictor.network.state_dict(), direct.predictor.network.state_dict())
                again, plain = (make(device=BLOCK_DEVICE, descriptors=descriptors) for _ in range(2))
                histories = again.encode(zip(*actions), zip(*outcomes), example_major=True)
                kept_again = again.keep_replay(tuple(zip(*observations)), histories)
                self.assertEqual(kept_again.device_bytes, replay.device_bytes)
                self.assertAlmostEqual(again.train_replay(kept_again, ((0, 1),), eta=0.03)[0], expected, places=6)
                self.assertEqual(again.predictor.network.state_dict(), direct.predictor.network.state_dict())
                again = make(device=BLOCK_DEVICE, descriptors=descriptors)
                prepared = again.replay_batches(kept_again, ((0, 1),))
                self.assertEqual(again.train_replay(kept_again, prepared, eta=0.03),
                                 plain.train_replay(kept_again, ((0, 1),), eta=0.03))
                with self.assertRaisesRegex(ValueError, "this replay"):
                    again.train_replay(replay, prepared, eta=0.03)
                changed = make(device=BLOCK_DEVICE, events=((UP, DOWN), (OPEN, UP)), descriptors=descriptors)
                with self.assertRaisesRegex(ValueError, "ordered event schema"):
                    changed.train_replay(replay, ((0, 1),), eta=0.03)
