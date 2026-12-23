"""Adam: every forward weight and bias moves by its averaged gradient over the root of its averaged square."""

from __future__ import annotations

from math import isclose, sqrt
import os
from pathlib import Path
from random import Random
import struct
import tempfile
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import DenseGLE, GLEPopulation, MultilayerGLE

import reference_model
from training.test_momentum import BATCH, DT, OPTIONS, STEPS, WIDTHS, build, flat, frames, matrix

if TYPE_CHECKING:
    from collections.abc import Iterator

    from elisa_learn._types import Dynamics


DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
BETAS = (.8, .99)
ADAM: dict[str, Any] = dict(optimizer="adam", betas=BETAS, epsilon=1e-6)
LEARNING: dict[str, Any] = dict(OPTIONS, eta=.01)


def f32(value: float) -> float:
    """`value` rounded to the nearest f32; one rounding after an exact f64 sum, product, quotient or root is the f32 result."""
    return struct.unpack("f", struct.pack("f", value))[0]


def corrected(decay: float, steps: int) -> float:
    """Adam's bias correction as the library works it out in f32: the decay's power by repeated squaring."""
    power, square = 1., f32(decay)
    for bit in range(32):
        power = f32(power * square) if steps >> bit & 1 else power
        square = f32(square * square)
    return f32(1. / f32(1. - power))


class AdamTests(unittest.TestCase):
    def assert_close(self, actual: list[float], expected: list[float], label: tuple[int, str]) -> None:
        self.assertEqual(len(actual), len(expected), label)
        for position, (x, y) in enumerate(zip(actual, expected)):
            self.assertTrue(isclose(x, y, rel_tol=2e-3, abs_tol=2e-5), (label, position, x, y))

    def test_single_neuron_state_and_adam_moments_own_their_zeros(self) -> None:
        for _ in range(2):
            network = MultilayerGLE.from_widths(1, (1, 1, 1), seed=1)
            network._start_moments(("velocity", "second_moment"))
            for layer in network.layers:
                for buffer in (layer.bias, layer.soma, layer.error_state, layer.rates, layer.errors,
                               layer.feedback, layer.velocity, layer.second_moment):
                    self.assertFalse(any(buffer))
                    buffer[0] = 1.0

    def test_moment_checks_on_first_binding_and_retiming(self) -> None:
        from array import array

        for name in ("velocity", "second_moment"):
            for retime in (False, True):
                for replace in (False, True):
                    with self.subTest(name=name, retime=retime, replace=replace):
                        network = MultilayerGLE.from_widths(2, (3, 4), seed=17)
                        network._start_moments(("velocity", "second_moment"))
                        if retime:
                            network._cpu_bindings(1.0)
                        layer, = network.layers
                        if replace:
                            setattr(layer, name, array("d", getattr(layer, name)))
                        else:
                            getattr(layer, name).pop()
                        with self.assertRaisesRegex(ValueError, name):
                            network._cpu_bindings(0.5)

    def test_rejected_sequences_leave_optimizer_buffers_unallocated(self) -> None:
        cases = (
            ([[1.]], [], {}, ValueError),
            ([], [], {}, ValueError),
            ([[1.]], [[0.]], {"record_layer": 2}, IndexError),
            ([[1.]], [[0.]], {"threads": 0}, ValueError),
        )
        optimizer: dict[str, Any]
        for optimizer in (ADAM, {"momentum": .9}):
            options: dict[str, Any]
            for inputs, targets, options, error in cases:
                with self.subTest(optimizer=optimizer, inputs=inputs, options=options):
                    model = MultilayerGLE.from_widths(1, (1, 2, 1))
                    before = model.state_dict()
                    with self.assertRaises(error):
                        model.train(inputs, targets, **OPTIONS, **optimizer, **options)
                    self.assertEqual(model.state_dict(), before)
                    model.run([], [], **OPTIONS, **optimizer)
                    self.assertEqual(model.state_dict(), before)
                    model.train([[1.]], [[0.]], **OPTIONS, **optimizer)
                    self.assertEqual(model._steps, 1)

    def test_late_invalid_layer_leaves_all_moments_untouched(self) -> None:
        optimizer: dict[str, Any]
        for optimizer in (ADAM, {"momentum": .9}):
            for cached in (False, True):
                for field in ("bias", "velocity", "second_moment", "plasticity"):
                    with self.subTest(optimizer=optimizer, cached=cached, field=field):
                        model = MultilayerGLE.from_widths(1, (1, 2, 1), seed=17)
                        reference = MultilayerGLE.from_widths(1, (1, 2, 1), seed=17)
                        if cached:
                            model._cpu_bindings(OPTIONS["dt"])
                        original = [(layer.velocity, layer.second_moment) for layer in model.layers]
                        malformed = getattr(model.layers[-1], field)
                        malformed.append(1.)
                        message = "layer dimensions" if field == "plasticity" else field
                        with self.assertRaisesRegex(ValueError, message):
                            model.train([[1.]], [[0.]], **OPTIONS, **optimizer)
                        malformed.pop()
                        for layer, (velocity, second) in zip(model.layers, original):
                            self.assertIs(layer.velocity, velocity)
                            self.assertIs(layer.second_moment, second)
                        self.assertEqual(model.state_dict(), reference.state_dict())
                        for network in (model, reference):
                            network.train([[1.]], [[0.]], **OPTIONS, **optimizer)
                        self.assertEqual(model.state_dict(), reference.state_dict())

    def test_starting_adam_refreshes_other_networks_sharing_layers(self) -> None:
        model = MultilayerGLE.from_widths(1, (1, 2, 1), seed=17)
        shared = MultilayerGLE(model.layers)
        prior = shared._cpu_bindings(OPTIONS["dt"])
        model.train([[1.]], [[0.]], **OPTIONS, **ADAM)
        current = shared._cpu_bindings(OPTIONS["dt"])
        self.assertIsNot(current, prior)
        for layer, record in zip(model.layers, current[0]):
            self.assertIs(record["velocity"], layer.velocity)
            self.assertIs(record["second_moment"], layer.second_moment)

    def test_partial_adam_restart_validates_retained_moment_before_allocating(self) -> None:
        for retained, cleared in (("velocity", "second_moment"), ("second_moment", "velocity")):
            with self.subTest(retained=retained):
                model = MultilayerGLE.from_widths(1, (1, 1))
                layer, = model.layers
                partial = getattr(layer, retained)
                partial.append(1.)
                empty = getattr(layer, cleared)
                with self.assertRaisesRegex(ValueError, retained):
                    model.train([[1.]], [[0.]], dt=.25, tau_m=1., tau_r=1., eta=.01, **ADAM)
                self.assertIs(getattr(layer, cleared), empty)
                self.assertFalse(empty)
                self.assertEqual(list(partial), [1.])
                self.assertEqual(model._steps, 0)
                partial.append(0.)
                model.train([[1.]], [[0.]], dt=.25, tau_m=1., tau_r=1., eta=.01, **ADAM)
                self.assertEqual(model._adam_steps, 1)

    def test_empty_non_fp32_moment_is_not_a_request_to_restart(self) -> None:
        from array import array

        for optimizer, name in (("momentum", "velocity"), ("adam", "velocity"), ("adam", "second_moment")):
            with self.subTest(optimizer=optimizer, name=name):
                model = MultilayerGLE.from_widths(1, (1, 1))
                layer, = model.layers
                invalid = array("d")
                setattr(layer, name, invalid)
                options: dict[str, Any] = dict(momentum=.9) if optimizer == "momentum" else ADAM
                with self.assertRaisesRegex(ValueError, name):
                    model.train([[1.]], [[0.]], dt=.25, tau_m=1., tau_r=1., eta=.01, **options)
                self.assertIs(getattr(layer, name), invalid)
                self.assertFalse(layer.velocity)
                self.assertFalse(layer.second_moment)
                self.assertEqual(model._steps, 0)

    def test_cached_sequences_recheck_sizes_and_time_constants_and_isolate_rates(self) -> None:
        layer = DenseGLE(1, 1, 1, [[1.]], tau_m=[1.], tau_r=[1.], learns_time_constants=True)
        model = MultilayerGLE([layer])
        options: dict[str, Any] = dict(dt=.25, tau_m=1., tau_r=1., eta=.01, optimizer="adam")
        model.train([[1.]], [[0.]], **options)
        records, models = model._bound.arguments
        model.run([[1.]], [[0.]], **options)
        self.assertIs(model._bound.arguments[0], records)
        self.assertIs(model._bound.arguments[1], models)

        def edited_frames() -> Iterator[list[float]]:
            layer.tau_m[0] = .125
            yield [1.]

        with self.assertRaisesRegex(ValueError, "tau_m"):
            model.train(edited_frames(), [[0.]], **options)
        layer.tau_m[0] = 1.
        layer.second_moment.pop()
        with self.assertRaisesRegex(ValueError, "second_moment"):
            model.train([[1.]], [[0.]], **options)
        self.assertEqual(model._adam_steps, 2)
        layer.second_moment.append(0.)
        model.train([[1.]], [[0.]], eta_tau=.01, **options)
        saved = model.state_dict()
        reference = MultilayerGLE.from_state_dict(saved)
        self.assertEqual(model.train([[1.]], [[0.]], **options), reference.train([[1.]], [[0.]], **options))
        self.assertEqual(model.state_dict(), reference.state_dict())

    def test_adam_matches_the_reference(self) -> None:
        network, reference = build(71)
        for step, (frame, target) in enumerate(zip(frames(72, WIDTHS[0]), frames(73, WIDTHS[-1], .5))):
            network.train([frame], [target], eta_backward=.001, weight_decay=.1, **ADAM, **LEARNING)
            reference_model.step_network(reference, frame, target, True, DT, LEARNING["eta"], .001,
                                         weight_decay=.1, adam=dict(betas=BETAS, epsilon=1e-6, step=step + 1))
        for position, (layer, wanted) in enumerate(zip(network.state_dict()["layers"], reference)):
            self.assert_close(layer["weights"], flat(wanted["weights"]), (position, "weights"))
            self.assert_close(layer["bias"], wanted["bias"], (position, "bias"))
            self.assert_close(layer["velocity"], flat(wanted["velocity"]) + wanted["bias_velocity"],
                              (position, "velocity"))
            self.assert_close(layer["second_moment"], flat(wanted["second_moment"]) + wanted["bias_second_moment"],
                              (position, "second_moment"))

    def test_the_first_step_moves_every_parameter_by_eta(self) -> None:
        # Corrected, the first averages are the gradient and its square, so each step is eta long.
        random = Random(74)
        network = MultilayerGLE([DenseGLE(BATCH, 5, 3, matrix(random, 3, 5, .5), activation="tanh")], device=DEVICE)
        before = network.state_dict()["layers"][0]
        network.train(frames(75, 5)[:1], frames(76, 3)[:1], dt=1., tau_m=1., tau_r=1., eta=.01, optimizer="adam")
        after = network.state_dict()["layers"][0]
        for field in ("weights", "bias"):
            for old, new in zip(before[field], after[field]):
                self.assertTrue(isclose(abs(new - old), .01, rel_tol=1e-3), (field, old, new))

    def test_checkpoints_count_adam_steps_and_resume_them(self) -> None:
        inputs, targets = frames(77, WIDTHS[0]), frames(78, WIDTHS[-1], .5)
        half = STEPS // 2
        whole, _ = build(79)
        whole.train(inputs, targets, **ADAM, **LEARNING)
        self.assertEqual(whole.state_dict()["adam_steps"], STEPS)
        stepped, _ = build(79)
        stepped.train(inputs[:half], targets[:half], **ADAM, **LEARNING)
        with tempfile.TemporaryDirectory() as folder:
            stepped.save(Path(folder) / "network.json")
            loaded = MultilayerGLE.load(Path(folder) / "network.json", device=DEVICE)
        resumed = [MultilayerGLE.from_state_dict(stepped.state_dict(), device=DEVICE), stepped.copy(), loaded]
        for position, network in enumerate(resumed):
            network.train(inputs[half:], targets[half:], **ADAM, **LEARNING)
            self.assertEqual(network.state_dict(), whole.state_dict(), position)
        moved = stepped.with_batch(BATCH)
        self.assertEqual(moved.state_dict()["adam_steps"], half)
        self.assertEqual([layer["second_moment"] for layer in moved.state_dict()["layers"]],
                         [layer["second_moment"] for layer in stepped.state_dict()["layers"]])

    def test_plain_steps_neither_count_nor_keep_adam_moments(self) -> None:
        network, _ = build(80)
        inputs, targets = frames(81, WIDTHS[0]), frames(82, WIDTHS[-1], .5)
        network.train(inputs, targets, momentum=.5, **LEARNING)
        checkpoint = network.state_dict()
        self.assertNotIn("adam_steps", checkpoint)
        self.assertTrue(all("second_moment" not in layer for layer in checkpoint["layers"]))
        network.train(inputs[:3], targets[:3], **ADAM, **LEARNING)
        network.train(inputs[3:], targets[3:], **LEARNING)
        self.assertEqual(network.state_dict()["adam_steps"], 3)

    def test_a_frozen_layer_keeps_its_weights_and_moments(self) -> None:
        network, _ = build(83)
        inputs, targets = frames(84, WIDTHS[0]), frames(85, WIDTHS[-1], .5)
        network.train(inputs[:2], targets[:2], **ADAM, **LEARNING)
        network.set_eta_scale(1, 0.)
        before = network.state_dict()["layers"][1]
        network.train(inputs[2:], targets[2:], **ADAM, **LEARNING)
        after = network.state_dict()["layers"][1]
        self.assertEqual((after["weights"], after["bias"]), (before["weights"], before["bias"]))

    def test_population_networks_with_adam_train_as_they_would_alone(self) -> None:
        alone = [build(86 + network, device="cpu", backward=False)[0] for network in range(3)]
        population = GLEPopulation([network.copy() for network in alone], device=DEVICE)
        inputs = [frames(89 + network, WIDTHS[0]) for network in range(3)]
        targets = [frames(92 + network, WIDTHS[-1], .5) for network in range(3)]
        halves = (slice(0, STEPS // 2), slice(STEPS // 2, STEPS))
        for half in halves:
            losses = population.train([chunk[half] for chunk in inputs], [chunk[half] for chunk in targets],
                                      **ADAM, **LEARNING)
        moved = [network.copy(device=DEVICE) for network in alone]
        for network, chunk, wanted in zip(moved, inputs, targets):
            for half in halves:
                loss = network.train(chunk[half], wanted[half], **ADAM, **LEARNING)
        self.assertEqual(losses[-1], loss)
        self.assertEqual(population.state_dicts(), [network.state_dict() for network in moved])

    def test_adam_gives_the_same_bits_on_any_number_of_threads(self) -> None:
        # A network of small layers is swept by the threads together; a wide one is shared layer by layer.
        for batch, widths in ((40, (3, 24, 20, 5)), (64, (70, 160, 48, 10))):
            with self.subTest(widths=widths):
                random = Random(sum(widths))
                inputs = [matrix(random, batch, widths[0], 1.) for _ in range(4)]
                targets = [matrix(random, batch, widths[-1], .5) for _ in range(4)]
                states = []
                for threads in (1, 3, 10):
                    network = MultilayerGLE.from_widths(batch, widths, seed=61, device=DEVICE)
                    network.train(inputs, targets, threads=threads, **ADAM, **LEARNING)
                    network.run(inputs, targets, threads=threads, **ADAM, **LEARNING)
                    states.append(network.state_dict())
                self.assertEqual(states[1], states[0])
                self.assertEqual(states[2], states[0])

    def test_a_cpu_step_takes_adam_roots_and_quotients_rounded_once(self) -> None:
        # Rows of 37 features learn in two pieces of sixteen and an overlapping last piece, whose roots and quotients
        # the processor takes side by side; the layer of five outputs learns four together and the fifth alone. Each
        # root and quotient is the f32 nearest the exact one. The step is added to the parameter rounded or fused into
        # one multiply-add, as Elisa lets a product written in a sum fuse.
        random = Random(99)
        widths = (37, 20, 5)
        layers = [DenseGLE(BATCH, inputs, outputs, [random.uniform(-.5, .5) for _ in range(inputs * outputs)])
                  for inputs, outputs in zip(widths, widths[1:])]
        network = MultilayerGLE(layers, device="cpu")
        inputs, targets = frames(100, widths[0])[:2], frames(101, widths[-1], .5)[:2]
        # The second step, by which the hidden layer has errors too, moves each parameter by the moments it stores.
        network.train(inputs[:1], targets[:1], **ADAM, **LEARNING)
        before = network.state_dict()["layers"]
        network.train(inputs[1:], targets[1:], **ADAM, **LEARNING)
        eta, epsilon = f32(LEARNING["eta"]), f32(ADAM["epsilon"])
        first_correction, second_correction = (corrected(decay, 2) for decay in BETAS)
        for position, (old, new) in enumerate(zip(before, network.state_dict()["layers"])):
            self.assertTrue(any(new["velocity"]), position)
            moments = zip(old["weights"] + old["bias"], new["velocity"], new["second_moment"], new["weights"] + new["bias"])
            for index, (parameter, first, second, moved) in enumerate(moments):
                root = f32(sqrt(f32(second * second_correction)))
                quotient = f32(f32(first * first_correction) / f32(root + epsilon))
                self.assertIn(moved, (f32(parameter + f32(eta * quotient)), f32(parameter + eta * quotient)),
                              (position, index))

    def test_adam_learns_a_linear_teacher(self) -> None:
        random = Random(95)
        teacher = [random.uniform(-1., 1.) for _ in range(4)]
        samples = [[random.uniform(-1., 1.) for _ in range(4)] for _ in range(BATCH * 300)]
        inputs = [samples[step * BATCH:(step + 1) * BATCH] for step in range(300)]
        targets = [[[sum(w * x for w, x in zip(teacher, row))] for row in frame] for frame in inputs]
        network = MultilayerGLE([DenseGLE(BATCH, 4, 1, [0.] * 4)], device=DEVICE)
        timing: Dynamics = {"dt": 1., "tau_m": 1., "tau_r": 1.}
        before = network.evaluate(inputs[250:], targets[250:], **timing)
        network.train(inputs[:250], targets[:250], eta=.02, optimizer="adam", **timing)
        self.assertLess(network.evaluate(inputs[250:], targets[250:], **timing), before / 20)

    def test_settings_outside_their_ranges_are_refused(self) -> None:
        network, _ = build(96)
        inputs, targets = frames(97, WIDTHS[0])[:1], frames(98, WIDTHS[-1])[:1]
        refused = (dict(optimizer="rmsprop"), dict(optimizer="adam", betas=(1., .9)),
                   dict(optimizer="adam", betas=(.9, -.1)), dict(optimizer="adam", betas=(.9,)),
                   dict(optimizer="adam", epsilon=0.), dict(optimizer="adam", momentum=.9),
                   dict(betas=(.9, .999)), dict(epsilon=1e-8))
        settings: dict[str, Any]
        for settings in refused:
            with self.subTest(**settings), self.assertRaises(ValueError):
                network.train(inputs, targets, **settings, **OPTIONS)
        self.assertNotIn("adam_steps", network.state_dict())


if __name__ == "__main__":
    unittest.main()
