"""Action selection masks and exact credit for successor prediction."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, Any, NoReturn
import unittest
from unittest.mock import patch

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT
from elisa_learn import ActorCritic, BlockPause, SuccessorPredictor
from elisa_learn._gpu_training import _blocks
from elisa_learn._prediction._indexed_training import _executed_actions

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    from elisa_learn._types import Device, Dynamics

TIMING: Dynamics = {"dt": 0.125, "tau_m": 0.5, "tau_r": 0.125}


def model(device: Device) -> SuccessorPredictor:
    return SuccessorPredictor(1, 1, (2,), 2, 1, device=device, seed=12, **TIMING)


class ActionEncoding(unittest.TestCase):
    def test_action_count_is_checked_before_allocating_storage(self) -> None:
        for rows in ([], ()):
            with self.assertRaisesRegex(ValueError, "one batch"):
                _executed_actions(rows, 2**63, 2, 1)

    def test_native_action_rows_match_streaming_and_reject_invalid_entries(self) -> None:
        class Action:
            def __index__(self) -> int:
                return 1

        rows = [(None, Action()), [0, None]]
        expected = array("I", [0, 2, 1, 0])
        for actions in (rows, tuple(rows), iter(rows)):
            self.assertEqual(_executed_actions(actions, 2, 2, 2), expected)
        for actions in ([[0]], [[0], [0, 1]], [[0, 1], [0, 1, None]]):
            with self.assertRaisesRegex(ValueError, "one batch"):
                _executed_actions(actions, 2, 2, 2)
        for action in (-1, 2, 2**80):
            with self.assertRaisesRegex(ValueError, "outside the predictor"):
                _executed_actions([[action]], 1, 1, 2)
            with self.assertRaisesRegex(ValueError, "outside the predictor"):
                _executed_actions(iter([[action]]), 1, 1, 2)
        with self.assertRaises(TypeError):
            _executed_actions([[1.5]], 1, 1, 2)

    def test_action_conversion_keeps_the_block_stable_across_index_callbacks(self) -> None:
        from elisa_learn import _cpu

        class ClearingIndex:
            def __index__(self) -> int:
                first.clear()
                last.clear()
                rows.clear()
                return 0

        for stable in (getattr(_cpu, "__elisa_stable_i64_rows__", 0), 0):
            first, last = [ClearingIndex(), None], [1, 0]
            rows = [first, last]
            with patch.object(_cpu, "__elisa_stable_i64_rows__", stable, create=True):
                self.assertEqual(_executed_actions(rows, 2, 2, 2), array("I", [1, 0, 2, 1]))
            self.assertFalse(rows)
        first = [ClearingIndex()] + [1] * 31
        self.assertEqual(_executed_actions(iter([first]), 1, 32, 2), array("I", [1] + [2] * 31))

    def test_row_dispatch_does_not_call_user_defined_type_equality(self) -> None:
        class RowType(type):
            def __eq__(self, other: object) -> NoReturn:
                raise AssertionError("row dispatch must use type identity")

        class Row(list, metaclass=RowType):
            def __iter__(self) -> Iterator[Any]:
                return iter([0] * 32)

        self.assertEqual(_executed_actions([Row()], 1, 32, 1), array("I", [1]) * 32)

    def test_action_blocks_write_the_tail_and_validate_late_rows(self) -> None:
        with self.assertRaisesRegex(ValueError, "one batch"):
            _executed_actions([[]], 1, 0, 3)
        for steps, width in ((1025, 2), (257, 128), (2, 32769)):
            rows = [[None] * width for _ in range(steps)]
            for step, row in enumerate(rows):
                row[0] = step % 3
                row[-1] = (step + 1) % 3
            expected = _executed_actions(iter(rows), steps, width, 3)
            self.assertEqual(_executed_actions(rows, steps, width, 3), expected)
            rows[-1][-1] = 3
            with self.assertRaisesRegex(ValueError, "outside the predictor"):
                _executed_actions(rows, steps, width, 3)
            rows[-1].pop()
            with self.assertRaisesRegex(ValueError, "one batch"):
                _executed_actions(rows, steps, width, 3)

    def test_streaming_distinguishes_missing_actions_without_comparing_indices(self) -> None:
        from elisa_learn import _cpu

        class Zero:
            def __index__(self) -> int:
                return 0

            def __eq__(self, other: object) -> NoReturn:
                raise AssertionError("an action is missing only when it is None")

            def __bool__(self) -> None:
                raise AssertionError("zero is a valid action")

        def rows() -> Iterator[Sequence[int | None]]:
            row = [None] * 32
            yield row
            row[-1] = Zero()
            yield row
            row[-1] = None
            yield row
            yield (0,) + (None,) * 31

        with patch.object(_cpu, "stream_actions", wraps=_cpu.stream_actions) as encode:
            codes = _executed_actions(rows(), 4, 32, 2)
            self.assertEqual(encode.call_count, 1)
        expected = array("I", [0]) * 128
        expected[63] = expected[96] = 1
        self.assertEqual(codes, expected)

    def test_streamed_action_rows_are_consumed_before_the_next_yield(self) -> None:
        def rows() -> Iterator[Iterable[int | None]]:
            row = [None] * 32
            row[0] = 1
            yield row
            row[:] = [0] * 32
            yield row
            yield iter([None] * 32)
            yield tuple([1] * 32)

        self.assertEqual(_executed_actions(rows(), 4, 32, 2),
                         array("I", [2] + [0] * 31 + [1] * 32 + [0] * 32 + [2] * 32))

        def broken() -> Iterator[int]:
            yield 0
            raise LookupError("producer failed")
        with self.assertRaisesRegex(LookupError, "producer failed"):
            _executed_actions(iter([broken()]), 1, 2, 2)
        def invalid(row: Sequence[int | None]) -> Iterator[Sequence[int | None]]:
            yield row
            self.fail("advanced after an invalid streamed action row")

        for row, message in (([None] * 33, "one batch"), ([None] * 31 + [2], "outside the predictor")):
            with self.assertRaisesRegex(ValueError, message):
                _executed_actions(invalid(row), 2, 32, 2)


class SuccessorInference(unittest.TestCase):
    def test_seeds_that_the_library_has_no_room_for_are_refused(self) -> None:
        SuccessorPredictor(1, 1, (2,), 1, 1, seed=2**64 - 1, **TIMING)
        for seed in (-1, 2**64):
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "seed"):
                SuccessorPredictor(1, 1, (2,), 1, 1, seed=seed, **TIMING)

    def test_actor_and_prediction_share_one_forward(self) -> None:
        predictor = model("cpu")
        learner = ActorCritic(predictor.network, 2, **TIMING, actor_learning_rate=0.1, critic_learning_rate=0.1)
        with patch.object(predictor.network, "run", wraps=predictor.network.run) as forward:
            learner.select_action([(1.0,)])
            features = learner.decision_features()
            scores = predictor.predict(features)
            self.assertNotEqual(scores[0], scores[1])
            self.assertEqual(predictor.predict(features, actions=(1, 0)), scores[::-1])
            self.assertEqual(forward.call_count, 1)
            learner.report_reward(0.0, [(0.0,)])
            learner.select_action()
            self.assertEqual(forward.call_count, 2)
        copy = predictor.with_batch(2)
        self.assertEqual(copy.predict(features), scores)
        self.assertEqual(copy.encode([[(1.0,), (0.0,)]]).shape, (1, 2, 2))


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class SuccessorTraining(unittest.TestCase):
    def test_one_call_leaves_no_targets_for_the_next(self) -> None:
        for descriptors in (None, ((0.,), (1.,))):
            def predictor() -> SuccessorPredictor:
                return SuccessorPredictor(1, 1, (2,), 2, 1, device=BLOCK_DEVICE, seed=12,
                                          action_descriptors=descriptors, **TIMING)

            here, there = predictor().with_batch(1, device="cpu"), predictor()
            for actions in ([(0,), (1,), (0,)], [(None,), (0,)], [(1,), (None,), (1,)]):
                history = [(1.,)] * len(actions), actions, [(2.,)] * len(actions)
                self.assertAlmostEqual(there.train_blocks(*history, block=2, eta=.01, start=True),
                                       here.train_blocks(*history, block=2, eta=.01, start=True), places=5)

    def test_a_gpu_cuts_histories_into_updates_as_the_processor_does(self) -> None:
        frames = [(0.75,), (0.0,), (-0.3,), (0.1,), (0.1,), (0.4,)]
        actions = [(None,), (0,), (None,), (1,), (0,), (1,)]
        targets = [(0.0,), (0.3,), (0.0,), (-0.4,), (0.25,), (0.1,)]
        for options in (dict(reset_each_block=True, passes=3), dict(passes=2), dict(passes=2, start=True)):
            for optimizer in ("sgd", "adam"):
                with self.subTest(optimizer=optimizer, **options):
                    here, there = model("cpu"), model(BLOCK_DEVICE)
                    given: dict[str, Any] = dict(block=2, eta=0.015, optimizer=optimizer, **options)
                    for _ in range(2):
                        self.assertAlmostEqual(there.train_blocks(frames, actions, targets, **given),
                                               here.train_blocks(frames, actions, targets, **given), places=5)
                    self.assertEqual(there.network._steps, here.network._steps)
                    self.assertEqual(there.network._adam_steps, here.network._adam_steps)
                    for learned, wanted in zip(there.network.state_dict()["layers"], here.network.state_dict()["layers"]):
                        for name in ("weights", "bias"):
                            for value, expected in zip(learned[name], wanted[name]):
                                self.assertAlmostEqual(value, expected, places=5)
        there, untaught = model(BLOCK_DEVICE), model(BLOCK_DEVICE)
        with self.assertRaisesRegex(ValueError, "equally long"):
            there.train_blocks(frames, actions, targets, block=4, eta=0.015, reset_each_block=True)
        for layer, before in zip(there.network.state_dict()["layers"], untaught.network.state_dict()["layers"]):
            self.assertEqual((layer["weights"], layer["bias"]), (before["weights"], before["bias"]))

    def test_device_encoded_actions_match_lists_and_reject_invalid_late_codes(self) -> None:
        for descriptors in (None, ((0.,), (1.,))):
            def predictor() -> SuccessorPredictor:
                return SuccessorPredictor(1, 1, (2,), 2, 1, device=BLOCK_DEVICE, seed=12,
                                          action_descriptors=descriptors, **TIMING)

            plain, encoded = predictor(), predictor()
            frames = [(1.,), (.5,), (0.,)]
            features = [(2.,), (float("nan"),), (-1.,)]
            codes = memoryview(array("I", [1, 0, 2])).cast("B").cast("I", (3, 1))
            options: dict[str, Any] = dict(block=2, eta=.01, start=True)
            expected = plain.train_blocks(frames, [(0,), (None,), (1,)], features, **options)
            actual = encoded.train_blocks(frames, codes, features, encoded_actions=True, **options)
            self.assertAlmostEqual(actual, expected, places=6)
            state = encoded.network.state_dict()
            self.assertEqual(state, plain.network.state_dict())
            codes[-1, 0] = 3
            with self.assertRaisesRegex(ValueError, "outside the predictor"):
                encoded.train_blocks(frames, codes, features, encoded_actions=True, **options)
            self.assertEqual(encoded.network.state_dict(), state)

    def test_missing_actions_leave_no_direct_gradient_on_every_block_path(self) -> None:
        for passes, steps in ((_blocks._LAYER_PASSES, 3), (_blocks._WAVEFRONT_PASSES, 3),
                              (_blocks._SPAN_PASSES, 64)):
            with self.subTest(passes=passes):
                predictor = model(BLOCK_DEVICE)
                before = predictor.network.state_dict()["layers"]
                observed = [(0.0,)] * (steps - 3) + [(1.0,), (0.0,), (0.0,)]
                actions = [(None,)] * (steps - 1) + [(1,)]
                features = [(0.0,)] * (steps - 1) + [(2.0,)]
                with patch.object(_blocks, "_PASSES", passes):
                    loss = predictor.train_blocks(observed, actions, features, block=steps, eta=0.05,
                                                  optimizer="sgd", start=True)
                after = predictor.network.state_dict()["layers"]
                self.assertGreater(loss, 1.0)
                self.assertLess(loss, 10.0)
                self.assertNotEqual(after[0]["weights"], before[0]["weights"])
                self.assertEqual(after[-1]["weights"][:2], before[-1]["weights"][:2])
                self.assertEqual(after[-1]["bias"][0], before[-1]["bias"][0])
                self.assertNotEqual(after[-1]["bias"][1], before[-1]["bias"][1])

    def test_fit_learns_opposing_successors_from_the_same_input(self) -> None:
        predictor = model(BLOCK_DEVICE)
        prefix = [(1.0,), (0.0,), (0.0,)]
        for _ in range(25):
            for action, target in ((0, -1.0), (1, 1.0)):
                predictor.train_blocks(prefix, [(None,), (None,), (action,)], [(0.0,), (0.0,), (target,)],
                                       block=3, eta=0.05, start=True)
        predictor.reset_state()
        hidden = predictor.encode(prefix)
        predictions = predictor.predict(tuple(hidden[-1, 0, unit] for unit in range(2)))
        self.assertLess(predictions[0][0], -0.8)
        self.assertGreater(predictions[1][0], 0.8)

    def test_selected_nonfinite_targets_are_rejected(self) -> None:
        predictor = model(BLOCK_DEVICE)
        with self.assertRaisesRegex(ValueError, "finite"):
            predictor.train_blocks([(0.0,)], [(0,)], [(float("nan"),)], block=1, eta=0.1, start=True)


class CPUSuccessorTraining(unittest.TestCase):
    def test_device_target_expansion_rejects_invalid_rows_before_writing(self) -> None:
        from elisa_learn import _cpu

        for catalog, stride in ((array("f"), 2), (array("f", [1, 2, 1, 3]), 3)):
            for codes, features, choices, reason in (
                    ([1, 3], [1., 2.], 2, "Action"),
                    ([1, 2], [1., float("nan")], 2, "Feature"),
                    ([0, 0], [1., 2.], 2, "Empty"),
                    ([1, 2], [1.], 2, "Shape"),
                    ([1, 2], [1., 2.], 0, "Shape")):
                output = array("f", [-7.]) * (stride * 2)
                with self.assertRaises(_cpu.ReplayTargetError) as caught:
                    _cpu.expand_prediction_targets(array("I", codes), array("f", features), choices,
                                                   catalog, output)
                self.assertEqual(caught.exception.variant, reason)
                self.assertEqual(list(output), [-7.] * len(output))

    def test_native_block_schedule_matches_separately_reset_calls(self) -> None:
        frames = [(0.75,), (0.0,), (-0.3,), (0.1,), (0.1,)]
        actions = [(None,), (0,), (None,), (1,), (0,)]
        targets = [(0.0,), (0.3,), (0.0,), (-0.4,), (0.25,)]
        for optimizer in ("sgd", "adam"):
            with self.subTest(optimizer=optimizer):
                scheduled, separate = model("cpu"), model("cpu")
                options: dict[str, Any] = dict(block=2, eta=0.015, optimizer=optimizer)
                loss = scheduled.train_blocks(frames, actions, targets, reset_each_block=True, passes=3, **options)
                reference = [separate.train_blocks(frames[i:i + 2], actions[i:i + 2], targets[i:i + 2], start=True,
                                                   **options) for _ in range(3) for i in range(0, len(frames), 2)]
                self.assertAlmostEqual(loss, sum(reference) / len(reference))
                self.assertEqual(scheduled.network.state_dict(), separate.network.state_dict())

    def test_native_passes_match_repeated_calls_with_carried_activity(self) -> None:
        frames, actions, targets = [(0.4,), (0.0,), (0.2,)], [(None,), (1,), (0,)], [(0.0,), (-0.1,), (0.4,)]
        combined, separate = model("cpu"), model("cpu")
        options: dict[str, Any] = dict(block=2, eta=0.02)
        for network in (combined, separate):
            network.train_blocks(frames, actions, targets, start=True, **options)
        loss = combined.train_blocks(frames, actions, targets, passes=4, **options)
        reference = [separate.train_blocks(frames, actions, targets, **options) for _ in range(4)]
        self.assertAlmostEqual(loss, sum(reference) / len(reference))
        self.assertEqual(combined.network.state_dict(), separate.network.state_dict())

    def test_what_is_learned_after_a_refused_first_call_shows_in_the_moments(self) -> None:
        refused, plain = (SuccessorPredictor(1, 1, (3,), 2, 1, seed=5, dt=0.125, tau_m=0.625, tau_r=0.25) for _ in range(2))
        with self.assertRaisesRegex(ValueError, "finite"):
            refused.train_blocks([[(0.5,)]], [(1,)], [[(float("nan"),)]], block=1, eta=0.01)
        for predictor in (refused, plain):
            predictor.train_blocks([[(0.5,)]] * 2, [(1,), (0,)], [[(1.0,)]] * 2, block=1, eta=0.01)
        self.assertTrue(any(plain.network.layers[-1].second_moment))
        self.assertEqual(refused.network.state_dict(), plain.network.state_dict())

    def test_invalid_later_target_does_not_change_weights_or_create_moments(self) -> None:
        predictor = model("cpu")
        before = predictor.network.state_dict()
        with self.assertRaisesRegex(ValueError, "finite"):
            predictor.train_blocks([(1.0,), (0.0,)], [(0,), (1,)], [(0.7,), (float("nan"),)],
                                   block=1, eta=0.02, start=True)
        self.assertEqual(predictor.network.state_dict(), before)

    def test_readonly_packed_targets_match_nested_targets(self) -> None:
        frames = [[(0.9,), (-0.3,)], [(0.2,), (0.4,)], [(0.0,), (0.0,)]]
        actions = [(None, None), (None, 1), (0, None)]
        targets = [[(0.0, 0.0), (0.0, 0.0)], [(0.0, 0.0), (-0.4, 0.8)], [(-0.2, 0.9), (0.0, 0.0)]]
        values = array("f", (value for step in targets for row in step for value in row))
        packed = memoryview(values.tobytes()).cast("f", (3, 2, 2))
        devices = ("cpu", BLOCK_DEVICE) if BLOCKS_BUILT else ("cpu",)
        for device in devices:
            for descriptors in (None, ((-1.0,), (1.0,))):
                with self.subTest(device=device, descriptors=descriptors):
                    plain, buffered = [SuccessorPredictor(2, 1, (3,), 2, 2, seed=17, device=device,
                                                          action_descriptors=descriptors, **TIMING) for _ in range(2)]
                    options: dict[str, Any] = dict(block=2, eta=0.03, start=True)
                    self.assertEqual(plain.train_blocks(frames, actions, targets, **options),
                                     buffered.train_blocks(frames, actions, packed, **options))
                    self.assertEqual(plain.network.state_dict(), buffered.network.state_dict())

    def test_masked_reverse_matches_finite_difference_across_frames(self) -> None:
        frames = [(0.9,), (0.1,), (-0.2,), (0.0,)]
        actions = [(None,), (None,), (None,), (1,)]
        targets = [(0.0,), (0.0,), (0.0,), (0.8,)]

        def loss_after_perturbation(change: float) -> float:
            trial = model("cpu")
            trial.network.layers[0].weights[0] += change
            return trial.train_blocks(frames, actions, targets, block=4, eta=0.0, optimizer="sgd", start=True)

        epsilon, eta = 0.002, 0.1
        gradient = (loss_after_perturbation(epsilon) - loss_after_perturbation(-epsilon)) / (2 * epsilon)
        predictor = model("cpu")
        before = predictor.network.layers[0].weights[0]
        unused_bias = predictor.network.layers[-1].bias[0]
        predictor.train_blocks(frames, actions, targets, block=4, eta=eta, optimizer="sgd", start=True)
        self.assertGreater(abs(gradient), 0.0001)
        self.assertAlmostEqual(predictor.network.layers[0].weights[0] - before, -eta * gradient / 2, places=5)
        self.assertEqual(predictor.network.layers[-1].bias[0], unused_bias)

    @unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
    def test_adam_matches_gpu_across_batches_and_blocks(self) -> None:
        cpu = SuccessorPredictor(2, 2, (3, 2), 2, 2, device="cpu", seed=14, **TIMING)
        gpu = cpu.with_batch(2, device=BLOCK_DEVICE)
        frames = [[(step * 0.125, 0.5), (-0.4, step * -0.05)] for step in range(5)]
        actions = [(None, 1), (0, None), (1, 1), (None, 0), (1, 0)]
        targets = [[(0.3, step * -0.12), (step * 0.06, 0.7)] for step in range(5)]
        for fresh in (True, False, True):
            losses = [candidate.train_blocks(frames, actions, targets, block=2, eta=0.03, start=fresh)
                      for candidate in (cpu, gpu)]
            self.assertAlmostEqual(*losses, places=5)
            cpu_state, gpu_state = (candidate.network.state_dict() for candidate in (cpu, gpu))
            self.assertEqual(cpu_state["adam_steps"], gpu_state["adam_steps"])
            for local, remote in zip(cpu_state["layers"], gpu_state["layers"]):
                for field in ("weights", "bias", "soma", "rates", "velocity", "second_moment"):
                    for actual, expected in zip(local[field], remote[field]):
                        self.assertAlmostEqual(actual, expected, places=5, msg=field)


class LessonsInsideACall(unittest.TestCase):
    """A predictor may be taught by a function that a call on its network runs, where that call allows it."""

    FRAMES, SIGNALS = [[[0.5]], [[-0.25]]], [[[0.1, 0.2]], [[0.3, -0.1]]]

    def teach(self, predictor: SuccessorPredictor) -> float:
        return predictor.train_blocks(self.FRAMES, [[1], [0]], [[[0.4]], [[-0.2]]], block=2, eta=0.02, start=True)

    def test_what_it_learns_between_two_passes_of_a_fit_counts(self) -> None:
        fitted, stepped = model("cpu"), model("cpu")
        fitted.network.fit(self.FRAMES, self.SIGNALS, epochs=3, eta=0.01, callback=lambda *_: self.teach(fitted) and None, **TIMING)
        for _ in range(3):
            stepped.network.reset_state()
            stepped.network.train(self.FRAMES, self.SIGNALS, eta=0.01, **TIMING)
            self.teach(stepped)
        self.assertEqual(fitted.network.state_dict(), stepped.network.state_dict())

    @unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
    def test_blocks_that_learn_on_a_device_refuse_it(self) -> None:
        predictor, undisturbed, refused = model(BLOCK_DEVICE), model(BLOCK_DEVICE), []

        def meddle(_: BlockPause) -> None:
            with self.assertRaisesRegex(RuntimeError, "device_network_train is still running"):
                self.teach(predictor)
            refused.append(True)

        for trained, pause in ((predictor, meddle), (undisturbed, lambda _: None)):
            trained.network.train_blocks(self.FRAMES, self.SIGNALS, block=1, eta=0.01, before_step=pause, **TIMING)
        self.assertEqual(len(refused), 2)
        for changed, expected in zip(predictor.network.layers, undisturbed.network.layers):
            self.assertEqual(list(changed.weights), list(expected.weights))


class CompositionalSuccessor(unittest.TestCase):
    def predictor(self, batch: int = 1) -> SuccessorPredictor:
        return SuccessorPredictor(batch, 1, (3,), 3, 2, seed=17, **TIMING,
                                  action_descriptors=((0.0, 0.0), (-0.75, 0.0), (0.0, 1.5)))

    def test_composes_a_descriptor_outside_the_training_catalog(self) -> None:
        predictor = self.predictor()
        observations = [(0.8,), (0.0,)]
        outcome = ((0.25, 0.15), (-0.6, 0.25), (0.2, 0.9))
        for _ in range(60):
            for action, target in enumerate(outcome):
                predictor.train_blocks(observations, [(None,), (action,)], [(0.0, 0.0), target],
                                       block=2, eta=0.025, start=True)
        predictor.reset_state()
        rates = predictor.encode(observations)
        hidden = tuple(rates[-1, 0, index] for index in range(rates.shape[2]))
        expected = tuple(left + right - start for start, left, right in zip(*outcome))
        composed, = predictor.predict_descriptors(hidden, ((-0.75, 1.5),))
        for result, target in zip(composed, expected):
            self.assertAlmostEqual(result, target, delta=0.12)
        copy = predictor.with_batch(2)
        self.assertEqual(copy.action_descriptors, predictor.action_descriptors)
        self.assertEqual(copy.predict_descriptors(hidden, ((-0.75, 1.5),)), (composed,))
        self.assertEqual(predictor.network.layers[-1].outputs, 6)

    def test_projected_credit_matches_finite_difference_for_hidden_and_output_weights(self) -> None:
        inputs = [[(0.9,), (-0.3,)], [(0.2,), (0.4,)], [(0.0,), (0.0,)]]
        actions = [(None, None), (None, 2), (1, None)]
        targets = [[(0.0, 0.0), (0.0, 0.0)], [(0.0, 0.0), (-0.4, 0.8)], [(-0.2, 0.9), (0.0, 0.0)]]
        epsilon, eta = 0.002, 0.1
        for layer, parameter in ((0, 0), (-1, 9)):
            with self.subTest(layer=layer):
                def loss(change: float) -> float:
                    trial = self.predictor(batch=2)
                    trial.network.layers[layer].weights[parameter] += change
                    return trial.train_blocks(inputs, actions, targets, block=3, eta=0.0,
                                              optimizer="sgd", start=True)

                gradient = (loss(epsilon) - loss(-epsilon)) / (2 * epsilon)
                predictor = self.predictor(batch=2)
                weights = predictor.network.layers[layer].weights
                before = weights[parameter]
                predictor.train_blocks(inputs, actions, targets, block=3, eta=eta, optimizer="sgd", start=True)
                self.assertGreater(abs(gradient), 0.0001)
                # There are two observed rows and two target features, divided by a batch of two.
                self.assertAlmostEqual(weights[parameter] - before, -eta * gradient, places=5)

    def test_nonfinite_descriptors_and_inconsistent_widths_are_rejected(self) -> None:
        predictor = self.predictor()
        with self.assertRaisesRegex(ValueError, "finite FP32"):
            predictor.predict_descriptors((0.0, 0.0, 0.0), ((0.0, float("nan")),))
        with self.assertRaisesRegex(ValueError, "same positive width"):
            predictor.predict_descriptors((0.0, 0.0, 0.0), ((0.0,),))
