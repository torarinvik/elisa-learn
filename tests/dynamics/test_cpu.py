from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, Any, NoReturn
import unittest
from elisa_learn import DenseGLE, MultilayerGLE, TwoLayerGLE

if TYPE_CHECKING:
    from collections.abc import Iterator


class DenseTrajectory(unittest.TestCase):
    def test_sequence_releases_frame_before_requesting_next(self) -> None:
        from elisa_learn._layers import _sequence_buffer

        def frames() -> Iterator[memoryview[int] | array[float] | list[list[int]]]:
            scratch = array("f", [1, 2])
            yield memoryview(scratch)
            scratch.append(3)
            yield scratch[1:]
            yield [[4, 5]]

        self.assertEqual(_sequence_buffer(frames(), 1, 2, "inputs"), array("f", [1, 2, 2, 3, 4, 5]))
        with self.assertRaisesRegex(ValueError, r"inputs\[2\]"):
            _sequence_buffer([array("f", [1, 2]), [3, 4], [5]], 1, 2, "inputs")

    def test_sequence_snapshots_reused_matrix_views_and_checks_each_shape(self) -> None:
        from elisa_learn._layers import _sequence_buffer

        storage = bytearray(array("f", range(8)))

        def frames() -> Iterator[memoryview[int] | memoryview[float]]:
            yield memoryview(storage).cast("f", (2, 4)).toreadonly()
            storage[:] = array("f", reversed(range(8))).tobytes()
            yield memoryview(storage).cast("f")
            storage.clear()

        packed = _sequence_buffer(frames(), 2, 4, "inputs")
        self.assertEqual(packed, array("f", [*range(8), *reversed(range(8))]))
        self.assertFalse(storage)
        data = memoryview(array("f", range(16)))
        self.assertEqual(_sequence_buffer([data[::2]], 2, 4, "inputs"), array("f", range(0, 16, 2)))
        with self.assertRaisesRegex(ValueError, r"inputs\[1\]"):
            _sequence_buffer([data[:8], data[:8].cast("B").cast("f", (4, 2))], 2, 4, "inputs")

    def test_frozen_rates_preserves_immutable_slice_and_snapshots_mutable_input(self) -> None:
        from unittest.mock import Mock
        from elisa_learn._layers import _frozen_rates

        model = Mock()
        model._layers = [Mock(batch=1, inputs=2, outputs=1)]
        data = array("f", range(8))
        immutable = data.tobytes()
        for source in (immutable, bytearray(immutable)):
            frames = memoryview(source).cast("f", (4, 1, 2))[1:3]
            _frozen_rates(model, frames, -1)
            packed = model.run.call_args.args[0]
            if source is immutable:
                self.assertIs(packed.obj, immutable)
            else:
                source[:] = bytes(len(source))
            self.assertEqual(packed.tolist(), [[[2, 3]], [[4, 5]]])

    def test_replacement_releases_previous_cpu_buffers_before_rebinding(self) -> None:
        from weakref import ref

        for bound in (False, True):
            for restore in (False, True):
                with self.subTest(bound=bound, restore=restore):
                    network = MultilayerGLE.from_widths(2, (3, 4, 2))
                    network._start_moments(("velocity", "second_moment"))
                    if bound:
                        network._cpu_bindings(1.0)
                    previous = [ref(getattr(network.layers[0], field))
                                for field in ("weights", "velocity", "second_moment")]
                    if restore:
                        network.load_state_dict(network.state_dict())
                    else:
                        network._take_over(MultilayerGLE.from_widths(2, (3, 5, 2)))
                    self.assertTrue(all(owner() is None for owner in previous))
                    network.layers[1].weights.pop()
                    with self.assertRaisesRegex(ValueError, r"layers\[1\].weights expects"):
                        network._cpu_bindings(1.0)

    def test_rejected_restore_keeps_current_binding(self) -> None:
        network = MultilayerGLE.from_widths(2, (3, 4, 2))
        binding = network._cpu_bindings(1.0)
        replacement = MultilayerGLE.from_widths(2, (3, 5, 2))
        with self.assertRaisesRegex(ValueError, "differ"):
            network.load_state_dict(replacement.state_dict())
        self.assertIs(network._cpu_bindings(1.0), binding)

    def test_velocity_allocation_preserves_layout_and_existing_second_moment(self) -> None:
        for bind_first in (False, True):
            with self.subTest(bind_first=bind_first):
                network = MultilayerGLE.from_widths(2, (3, 3, 3))
                layer = network.layers[0]
                if bind_first:
                    network._cpu_bindings(1.0)
                revision = layer._layout_revision
                network._start_moments(("velocity",))
                self.assertEqual(layer._layout_revision, revision)
                self.assertFalse(layer.second_moment)
                self.assertIs(network._cpu_bindings(1.0)[0][0]["velocity"], layer.velocity)
                layer.velocity[0] = 2.0
                network._start_moments(("velocity", "second_moment"))
                self.assertEqual(layer.velocity[0], 2.0)
                second = layer.second_moment
                second[0] = 3.0
                del layer.velocity[:]
                network._start_moments(("velocity",))
                self.assertIs(layer.second_moment, second)
                self.assertEqual(second[0], 3.0)
                self.assertFalse(any(layer.velocity))

    def test_adam_allocation_preserves_layout_checks_and_refreshes_records(self) -> None:
        names = ("velocity", "second_moment")
        for bind_first in (False, True):
            with self.subTest(bind_first=bind_first):
                network = MultilayerGLE.from_widths(2, (3, 3, 3))
                if bind_first:
                    network._cpu_bindings(1.0)
                layer = network.layers[0]
                revision = layer._layout_revision
                network._start_moments(names)
                self.assertEqual(layer._layout_revision, revision)
                record = network._cpu_bindings(1.0)[0][0]
                self.assertIs(record["velocity"], layer.velocity)
                self.assertIs(record["second_moment"], layer.second_moment)
                layer.velocity[0] = 1.0
                self.assertEqual(layer.second_moment[0], 0.0)

        network = MultilayerGLE.from_widths(2, (3, 3, 3))
        network.layers[1].rates = network.layers[0].soma
        network._start_moments(names)
        with self.assertRaisesRegex(ValueError, "independent storage"):
            network._cpu_bindings(1.0)

        network = MultilayerGLE.from_widths(2, (3, 3, 3))
        network._start_moments(names)
        network.layers[1].second_moment.pop()
        with self.assertRaisesRegex(ValueError, "second_moment expects"):
            network._cpu_bindings(1.0)

    def test_first_binding_rechecks_edits_since_construction(self) -> None:
        fields = ("weights", "bias", "rates", "soma", "errors", "error_state", "feedback")
        network = MultilayerGLE.from_widths(2, (3, 4, 5))
        records, _ = network._cpu_bindings(1.0)
        for layer, record in zip(network.layers, records, strict=True):
            for field in fields:
                self.assertIs(record[field], getattr(layer, field))
        for field in fields:
            with self.subTest(field=field):
                network = MultilayerGLE.from_widths(2, (3, 4, 5))
                values = getattr(network.layers[1], field)
                last = values.pop()
                with self.assertRaisesRegex(ValueError, rf"layers\[1\]\.{field} expects"):
                    network._cpu_bindings(1.0)
                values.append(last)
                self.assertIs(network._cpu_bindings(1.0)[0][1][field], values)

        network = MultilayerGLE.from_widths(2, (3, 3, 3))
        network.layers[1].rates = network.layers[0].soma
        with self.assertRaisesRegex(ValueError, "independent storage"):
            network._cpu_bindings(1.0)

    def test_first_binding_rejects_replaced_empty_moment_after_valid_prefix(self) -> None:
        for name in ("velocity", "second_moment"):
            with self.subTest(name=name):
                network = MultilayerGLE.from_widths(2, (3, 3, 3))
                setattr(network.layers[1], name, array("d"))
                with self.assertRaisesRegex(ValueError, rf"layers\[1\].{name} expects"):
                    network._cpu_bindings(1.0, defer_models=True)
                self.assertNotIn("_bound", vars(network))
                replacement = array("f")
                setattr(network.layers[1], name, replacement)
                records, _ = network._cpu_bindings(1.0)
                self.assertIs(records[1][name], replacement)

    def test_first_binding_validates_moments_and_changed_dimensions(self) -> None:
        for name in ("velocity", "second_moment"):
            with self.subTest(name=name):
                network = MultilayerGLE.from_widths(2, (3, 3, 3))
                moment = getattr(network.layers[1], name)
                moment.append(1.0)
                with self.assertRaisesRegex(ValueError, rf"layers\[1\]\.{name} expects"):
                    network._cpu_bindings(1.0)
                moment.extend([0.0] * 11)
                self.assertIs(network._cpu_bindings(1.0)[0][1][name], moment)

        network = MultilayerGLE.from_widths(2, (3, 3, 3))
        network.layers[1].inputs = 4
        with self.assertRaisesRegex(ValueError, "dimensions must match"):
            network._cpu_bindings(1.0)

    def test_binding_rechecks_shared_state_within_and_across_layers(self) -> None:
        for source in (0, 1):
            with self.subTest(source=source):
                network = MultilayerGLE.from_widths(2, (3, 3, 3), seed=5)
                network._cpu_bindings(1.0)
                network.layers[1].rates = network.layers[source].soma
                message = "independent FP32 arrays" if source == 1 else r"layers\[1\]\.rates must have independent storage"
                with self.assertRaisesRegex(ValueError, message):
                    network._cpu_bindings(1.0)

    def test_shared_layer_rebinds_in_every_network_after_an_unrelated_edit(self) -> None:
        network = MultilayerGLE.from_widths(2, (3, 3, 3), seed=5)
        shared = MultilayerGLE(network.layers)
        other = MultilayerGLE.from_widths(2, (3, 3), seed=7)
        bindings = [model._cpu_bindings(1.0) for model in (network, shared)]
        other.layers[0].eta_scale = 0.5
        for model, previous in zip((network, shared), bindings):
            self.assertIs(model._cpu_bindings(1.0), previous)
        layer = network.layers[1]
        layer.weights = array("f", layer.weights)
        layer.eta_scale = 0.25
        other.layers[0].eta_scale = 0.75
        for model, previous in zip((network, shared), bindings):
            current = model._cpu_bindings(1.0)
            self.assertIsNot(current, previous)
            self.assertIs(current[0][1]["weights"], layer.weights)
            self.assertEqual(current[0][1]["eta_scale"], 0.25)

    def test_new_time_step_reuses_records_only_after_validation(self) -> None:
        network = MultilayerGLE.from_widths(2, (3, 3, 3))
        last = network.layers[-1]
        last.tau_m = array("f", [1.0]) * last.outputs
        records, models = network._cpu_bindings(0.5)
        with self.assertRaisesRegex(ValueError, "tau_m"):
            network._cpu_bindings(2.0)
        self.assertIs(network._cpu_bindings(0.5)[1], models)
        for buffer in (last.rates, last.velocity):
            buffer.append(0.0)
            with self.assertRaisesRegex(ValueError, r"layers\[1\]"):
                network._cpu_bindings(1.0)
            buffer.pop()
        retimed, configuration = network._cpu_bindings(1.0)
        self.assertIs(retimed, records)
        self.assertIs(configuration, models)
        self.assertIsNone(network._cpu_bindings(2.0, defer_models=True)[1])
        with self.assertRaisesRegex(ValueError, "tau_m"):
            network._cpu_bindings(2.0)
        last.eta_scale = 0.25
        updated, _ = network._cpu_bindings(0.5)
        self.assertIsNot(updated, records)
        self.assertEqual(updated[-1]["eta_scale"], 0.25)

    def test_two_steps(self) -> None:
        for chunks in ((2,), (1, 1)):
            layer = DenseGLE(2, 2, 1, [1, -1])
            for n in chunks:
                layer.advance([2, 1, 1, 3], [1, -1], steps=n,
                              dt=.5, tau_m=2, tau_r=1, eta=.25)
            expected = dict(weights=[1.4375, -1.875], bias=[0],
                            soma=[.4375, -1.1875], rates=[.625, -1.875],
                            errors=[1.5, -1.5], error_state=[.75, -.75],
                            feedback=[1.875, -2.25, -1.875, 2.25])
            for name, values in expected.items():
                self.assertEqual(list(getattr(layer, name)), values, name)

    def test_fixed_parameters_survive_overflowing_gradient(self) -> None:
        for eta in (0., -0.):
            with self.subTest(eta=eta):
                layer = DenseGLE(1, 1, 1, [0.], bias=[-0.])
                parameters = (layer.weights.tobytes(), layer.bias.tobytes())
                layer.advance([1e30], [1e30], dt=1, tau_m=1, tau_r=1, eta=eta)
                self.assertEqual((layer.weights.tobytes(), layer.bias.tobytes()), parameters)
                self.assertGreater(layer.errors[0], 1e29)

    def test_weight_updates_across_full_and_partial_feature_blocks(self) -> None:
        for width in (31, 32, 33, 63, 64, 65, 127, 128, 129, 257):
            with self.subTest(width=width):
                layer = DenseGLE(2, width, 2, [0.] * (2 * width))
                left = list(range(width))
                right = [3 - feature for feature in left]
                layer.advance([left, right], [[1., 2.], [-1., 0.]],
                              dt=1., tau_m=1., tau_r=1., eta=1.)
                expected = [(a - b) / 2 for a, b in zip(left, right)] + left
                self.assertEqual(layer.weights.tolist(), expected)
                self.assertEqual(layer.bias.tolist(), [0., 1.])

    def test_two_outputs(self) -> None:
        layer = DenseGLE(1, 1, 2, [3, -2], bias=[1, 2])
        layer.advance([2], [1, 3], dt=1, tau_m=1, tau_r=1, eta=.5)
        self.assertEqual(list(layer.rates), [7, -2])
        self.assertEqual(list(layer.feedback), [-3])
        self.assertEqual(list(layer.weights), [4, 1])
        self.assertEqual(list(layer.bias), [1.5, 3.5])

    def test_reject_bad_input_before_writing(self) -> None:
        layer = DenseGLE(2, 1, 1, [1])
        with self.assertRaises(ValueError):
            layer.advance([0], [1, 1], dt=1, tau_m=1, tau_r=1, eta=1)
        self.assertEqual(list(layer.weights), [1])

    def test_disabled_options_preserve_fp32_conversion_and_sign(self) -> None:
        from math import copysign
        from elisa_learn._arguments import _alignment, _finite_fp32, _weight_keep

        class Numeric:
            def __eq__(self, other: object) -> NoReturn:
                raise AssertionError("convert numeric inputs before comparing")

            def __float__(self) -> float:
                return 0.25

        self.assertEqual(_finite_fp32(Numeric(), "rate"), 0.25)
        self.assertEqual(_weight_keep(0.5, Numeric()), 0.875)
        self.assertEqual(_weight_keep(0.5, 1e-100), 1.0)
        with self.assertRaises(ValueError):
            _weight_keep(float("inf"), 0.0)
        for noise in (-0.0, -1e-100):
            alignment = _alignment(noise, 0.0, None, 0, 0)
            self.assertEqual(copysign(1.0, alignment["deviation"]), -1.0)
            self.assertEqual(copysign(1.0, alignment["decay"]), 1.0)

    def test_step_conversion_preserves_fp32_rounding_and_callback_order(self) -> None:
        from elisa_learn._arguments import _step_parameters

        calls = []

        class Number:
            def __init__(self, value: float) -> None:
                self.value = value

            def __float__(self) -> float:
                calls.append(self.value)
                return self.value

        values = (0.1, 0.1 - 1e-12, 0.3, -0.0)
        plain = _step_parameters(1, *values)
        custom = _step_parameters(1, *map(Number, values))
        self.assertEqual(calls, list(values))
        for result in (plain, custom):
            self.assertEqual(array("f", result[1:]).tobytes(), array("f", values).tobytes())
            self.assertEqual(result[1], result[2])
        calls.clear()
        with self.assertRaisesRegex(ValueError, "^tau_m "):
            _step_parameters(1, Number(0.1), Number(1e100), Number(0.2), Number(0.1))
        self.assertEqual(calls, [0.1, 1e100])

    def test_invalid_step_parameters_identify_the_argument_before_mutation(self) -> None:
        for model in (DenseGLE(1, 1, 1, [1.]), TwoLayerGLE(1, 1, 1, 1, [1.], [1.])):
            layers = (model,) if isinstance(model, DenseGLE) else (model.hidden, model.output)

            def snapshot() -> tuple[bytes, ...]:
                return tuple(buffer.tobytes() for layer in layers for buffer in layer._state_buffers())

            valid: dict[str, Any] = dict(steps=1, dt=1., tau_m=2., tau_r=1., eta=.1)
            model.advance([2.], [1.], **valid)
            before = snapshot()
            for name, value, error in (
                ("steps", 1.5, TypeError), ("steps", -1, ValueError),
                ("dt", 1e-100, ValueError), ("tau_m", None, TypeError),
                ("tau_m", .5, ValueError), ("tau_r", float("nan"), ValueError),
                ("tau_r", .5, ValueError), ("eta", 1e100, ValueError),
                ("eta", 10**500, OverflowError),
            ):
                with self.subTest(model=type(model).__name__, name=name, value=value):
                    with self.assertRaisesRegex(error, "^" + name + " "):
                        model.advance([2.], [1.], **{**valid, name: value})
                    self.assertEqual(snapshot(), before)

    def test_conversion_errors_name_the_argument_before_updating_state(self) -> None:
        with self.assertRaisesRegex(TypeError, "bias expects numeric FP32 input of length 1"):
            DenseGLE(2, 1, 1, [1.], bias=[object()])
        layer = DenseGLE(2, 1, 1, [1.])
        options: dict[str, Any] = dict(dt=1., tau_m=1., tau_r=1., eta=.5)
        with self.assertRaisesRegex(TypeError, "inputs expects numeric FP32 input of length 2"):
            layer.advance(iter([2., None]), [1., 1.], **options)
        with self.assertRaisesRegex(TypeError, "signals row 1 expects numeric FP32 input of length 1"):
            layer.advance([[2.], [3.]], [[1.], [None]], **options)
        self.assertEqual(layer.weights.tolist(), [1.])
        self.assertEqual(layer.rates.tolist(), [0., 0.])

    def test_byte_inputs_convert_each_element_to_fp32(self) -> None:
        for exporter in (bytes, bytearray, memoryview):
            with self.subTest(exporter=exporter):
                weights = exporter(bytes([1, 2, 3, 4]))
                layer = DenseGLE(1, 4, 1, weights, bias=bytes([2]))
                layer.advance(weights, bytes([1]), dt=1, tau_m=1, tau_r=1, eta=0)
                self.assertEqual(layer.rates.tolist(), [32.])
                with self.assertRaisesRegex(ValueError, "weights expects 1 values, received 4"):
                    DenseGLE(1, 1, 1, weights)

        packed = memoryview(array("f", [1.25, -2.5]).tobytes()).cast("f")
        self.assertEqual(DenseGLE(1, 2, 1, packed).weights.tolist(), [1.25, -2.5])

    def test_typed_numeric_rows_match_flat_inputs(self) -> None:
        layer = DenseGLE(1, 2, 1, [array("d", [2, 3])])
        layer.advance([array("i", [1, 4])], [array("f", [1])],
                      dt=1, tau_m=1, tau_r=1, eta=0)
        self.assertEqual(layer.rates.tolist(), [14.])

    def test_matrix_buffers_match_flat_trajectory(self) -> None:
        def matrix(values: list[int], rows: int, columns: int) -> memoryview[float]:
            return memoryview(array("f", values)).cast("B").cast("f", (rows, columns))

        weights = matrix([1, -1, 2, 3], 2, 2)
        inputs = matrix([2, 1, 1, 3], 2, 2)
        signals = matrix([1, 2, -1, 3], 2, 2).toreadonly()
        layer = DenseGLE(2, 2, 2, weights)
        reference = DenseGLE(2, 2, 2, [1, -1, 2, 3])
        options: dict[str, Any] = dict(steps=3, dt=.5, tau_m=2, tau_r=1, eta=.25)
        layer.advance(inputs, signals, **options)
        reference.advance([2, 1, 1, 3], [1, 2, -1, 3], **options)
        self.assertEqual(vars(layer), vars(reference))
        self.assertEqual(weights.tolist(), [[1, -1], [2, 3]])

    def test_input_overlapping_state_is_snapshotted(self) -> None:
        layer = DenseGLE(1, 1, 1, [2])
        reference = DenseGLE(1, 1, 1, [2])
        options: dict[str, Any] = dict(steps=3, dt=1, tau_m=1, tau_r=1, eta=.5)
        layer.advance(memoryview(layer.weights), [1], **options)
        reference.advance([2], [1], **options)
        self.assertEqual(vars(layer), vars(reference))

    def test_wrong_matrix_shape_rejected_before_update(self) -> None:
        layer = DenseGLE(1, 2, 2, [1, 2, 3, 4])
        transposed = memoryview(array("f", [1, 2])).cast("B").cast("f", (2, 1))
        with self.assertRaisesRegex(ValueError, "signals expects 1 by 2"):
            layer.advance([1, 2], transposed, dt=1, tau_m=1, tau_r=1, eta=1)
        self.assertEqual(list(layer.soma), [0, 0])

    def test_strided_input_matches_flat_values(self) -> None:
        layer = DenseGLE(1, 2, 1, [2, 3])
        values = memoryview(array("f", [1, 99, 4, 99]))[::2]
        layer.advance(values, [0], dt=1, tau_m=1, tau_r=1, eta=0)
        self.assertEqual(list(layer.rates), [14])

    def test_reset_preserves_learned_parameters_and_live_output_views(self) -> None:
        layer = DenseGLE(2, 1, 2, [2, 3])
        rates, feedback = layer.rates_view, layer.feedback_view
        layer.advance([1, 2], [1, 0, 0, 1], dt=1, tau_m=1, tau_r=1, eta=1)
        self.assertEqual(rates.tolist(), [[2, 3], [4, 6]])
        self.assertEqual(feedback.tolist(), [[2], [3]])
        with self.assertRaises(TypeError):
            rates[0, 0] = 5
        fresh = DenseGLE(2, 1, 2, layer.weights, bias=layer.bias)
        layer.reset_state()
        self.assertEqual(vars(layer), vars(fresh))
        self.assertEqual(rates.tolist(), [[0, 0], [0, 0]])
        self.assertEqual(feedback.tolist(), [[0], [0]])
