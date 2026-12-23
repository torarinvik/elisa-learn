"""Teaching a network from signals at its output, a block at a time."""

from __future__ import annotations

from array import array
from random import Random
from typing import TYPE_CHECKING, Any
import unittest
from unittest.mock import patch

from elisa_learn import DenseGLE, LoopTrainer, MultilayerGLE, RowTrainer, SignalTrainer, SlowCopy
from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT

if TYPE_CHECKING:
    from collections.abc import Callable

    from elisa_learn._types import Activation, Dynamics, Floats

TIMING: Dynamics = {"dt": 0.1, "tau_m": 0.5, "tau_r": 0.3}
BATCH, STEPS = 3, 6
WIDTHS = 4, 5, 6, 2


def network(activations: tuple[Activation, ...] = ("tanh", "softplus", "linear"), times: bool = False,
            batch: int = BATCH, seed: int = 3) -> MultilayerGLE:
    generator = Random(seed)
    layers = []
    for inputs, outputs, activation in zip(WIDTHS, WIDTHS[1:], activations):
        own = [generator.uniform(0.2, 0.9) for _ in range(outputs)] if times else None
        layers.append(DenseGLE(batch, inputs, outputs, [generator.uniform(-0.6, 0.6) for _ in range(inputs * outputs)],
                               bias=[generator.uniform(-0.3, 0.3) for _ in range(outputs)], activation=activation,
                               tau_m=own, tau_r=own and own[::-1]))
    return MultilayerGLE(layers)


def noise(count: int, seed: int = 1) -> array[float]:
    generator = Random(seed)
    return array("f", (generator.gauss(0, 1) for _ in range(count)))


def frames(values: array[float], width: int, batch: int = BATCH) -> memoryview[float]:
    return memoryview(values).cast("B").cast("f", (len(values) // (batch * width), batch, width))


INPUTS = frames(noise(STEPS * BATCH * WIDTHS[0]), WIDTHS[0])
SIGNALS = noise(STEPS * BATCH * WIDTHS[-1], 2)


def parameters(model: MultilayerGLE) -> list[Floats]:
    return [buffer for layer in model.layers for buffer in (layer.weights, layer.bias)]


class ForwardTests(unittest.TestCase):
    def test_a_block_has_the_rates_of_a_run(self) -> None:
        for times in (False, True):
            networks: tuple[tuple[Activation, ...], ...] = (
                ("tanh", "logistic", "softmax"), ("elu", "leaky_relu", "linear"), ("relu", "softplus", "tanh"))
            for activations in networks:
                with self.subTest(times=times, activations=activations):
                    model, reference = network(activations, times), network(activations, times)
                    trainer = SignalTrainer(model, **TIMING)
                    silence = frames(array("f", bytes(4 * len(SIGNALS))), WIDTHS[-1])
                    for again in range(2):
                        rates = trainer.forward(INPUTS, fresh=not again)
                        expected = reference.run(INPUTS, silence, eta=0.0, record_layer=-1, **TIMING)
                        for own, other in zip(rates.cast("B").cast("f"), expected.cast("B").cast("f")):
                            self.assertAlmostEqual(own, other, places=5)
                    for layer in (0, 1):
                        self.assertEqual(trainer.rates(layer).shape, (STEPS, BATCH, WIDTHS[layer + 1]))
                    self.assertAlmostEqual(model.layers[0].soma[0], reference.layers[0].soma[0], places=5)

    def test_what_is_remembered_nowhere_need_not_be_forgotten(self) -> None:
        instant: Dynamics = {"dt": 0.5, "tau_m": 0.5, "tau_r": 0.5}
        trainer, reference = SignalTrainer(network(), **instant), network()
        trainer.forward(array("f", [float("nan")]) * len(INPUTS.cast("B").cast("f")))
        rates = trainer.forward(INPUTS).cast("B").cast("f")
        silence = frames(array("f", bytes(4 * len(SIGNALS))), WIDTHS[-1])
        expected = reference.run(INPUTS, silence, eta=0.0, record_layer=-1, **instant).cast("B").cast("f")
        for own, other in zip(rates, expected):
            self.assertAlmostEqual(own, other, places=5)

    def test_steps_may_last_different_times(self) -> None:
        model = network()
        rates = SignalTrainer(model, **TIMING).forward(INPUTS, elapsed=[0.1] * STEPS).tolist()
        self.assertEqual(SignalTrainer(network(), **TIMING).forward(INPUTS).tolist(), rates)
        late = SignalTrainer(network(), **TIMING).forward(INPUTS, elapsed=[0.1, 9.0, 0.1, 0.2, 0.1, 0.1])
        self.assertEqual(late.tolist()[1], rates[1])
        self.assertNotEqual(late.tolist()[2], rates[2])
        for lengths in ([0.1], [0.0] * STEPS):
            with self.assertRaisesRegex(ValueError, "elapsed"):
                SignalTrainer(model, **TIMING).forward(INPUTS, elapsed=lengths)


class ReverseTests(unittest.TestCase):
    def value(self, model: MultilayerGLE, inputs: memoryview[float] = INPUTS, **options: Any) -> float:
        rates = SignalTrainer(model, **TIMING).forward(inputs, **options)
        return sum(rate * signal for rate, signal in zip(rates.cast("B").cast("f"), SIGNALS))

    def check(self: unittest.TestCase, value: Callable[[], float], buffer: Floats, slopes: Floats | list[float] | None,
              nudge: float = 2e-2) -> None:
        """Each slope against the change in `value` as one number of `buffer` moves both ways."""
        for position in range(0, len(buffer), max(1, len(buffer) // 8)):
            before = buffer[position]
            buffer[position] = before + nudge
            up = value()
            buffer[position] = before - nudge
            down = value()
            buffer[position] = before
            self.assertAlmostEqual(slopes[position], (up - down) / (2 * nudge), delta=2e-2)

    def test_cleared_optimizer_buffer_restarts_only_that_moment(self) -> None:
        options: dict[str, Any]
        for options, name in (({"momentum": 0.7}, "velocity"), ({"optimizer": "adam"}, "velocity"),
                              ({"optimizer": "adam"}, "second_moment")):
            with self.subTest(options=options, name=name):
                actual, expected = (SignalTrainer(network(), **TIMING, **options) for _ in range(2))
                for trainer in (expected, actual):
                    trainer.forward(INPUTS)
                    trainer.learn(0.001, SIGNALS)
                cleared = getattr(actual.network.layers[-1], name)
                reference = getattr(expected.network.layers[-1], name)
                self.assertTrue(any(cleared))
                del cleared[:]
                reference[:] = array("f", [0]) * len(reference)
                for trainer in (actual, expected):
                    trainer.forward(INPUTS)
                    trainer.learn(0.001, SIGNALS)
                self.assertEqual(actual.network.state_dict(), expected.network.state_dict())

    def test_only_local_changes_revalidate_optimizer_buffers(self) -> None:
        model, unrelated = network(), network()
        trainer = SignalTrainer(model, **TIMING, optimizer="adam")
        trainer._pace(0.001)
        layer = model.layers[0]
        with patch.object(model, "_start_moments", wraps=model._start_moments) as start:
            unrelated.layers[0].activation = "relu"
            trainer._pace(0.001)
            start.assert_not_called()
            layer.velocity = array("f")
            trainer._pace(0.001)
            start.assert_called_once()
            self.assertEqual(len(layer.velocity), len(layer.weights) + len(layer.bias))

    def test_the_gradient_is_the_slope_of_the_signalled_rates(self) -> None:
        for times, elapsed in ((False, None), (True, None), (False, [0.1, 0.4, 0.2, 0.7, 0.1, 0.3])):
            networks: tuple[tuple[Activation, ...], ...] = (("tanh", "logistic", "linear"), ("softplus", "elu", "tanh"))
            for activations in networks:
                with self.subTest(times=times, activations=activations, elapsed=elapsed):
                    model = network(activations, times)
                    trainer = SignalTrainer(model, **TIMING)
                    trainer.forward(INPUTS, elapsed=elapsed)
                    trainer.signals[:] = SIGNALS
                    inward = trainer.backward(input_signals=True)
                    first = 0
                    for buffer in parameters(model):
                        slopes = trainer._gradients[first:first + len(buffer)]
                        self.check(lambda: self.value(model, elapsed=elapsed), buffer, slopes)
                        first += len(buffer)
                    self.assertEqual(first, len(trainer._gradients))
                    inputs = array("f", INPUTS.cast("B").cast("f"))
                    self.check(lambda: self.value(model, frames(inputs, WIDTHS[0]), elapsed=elapsed), inputs, inward)

    def test_learning_moves_weights_along_the_batch_mean(self) -> None:
        model, reference = network(), network()
        trainer = SignalTrainer(model, **TIMING)
        trainer.forward(INPUTS)
        trainer.backward(frames(SIGNALS, WIDTHS[-1]))
        gradients = trainer._gradients[:]
        trainer.step(0.3)
        self.assertEqual(set(trainer._gradients), {0.0})
        moved = [value for buffer in parameters(model) for value in buffer]
        started = [value for buffer in parameters(reference) for value in buffer]
        for new, old, slope in zip(moved, started, gradients):
            self.assertAlmostEqual(new, old + 0.3 * slope / BATCH, places=5)

    def test_every_optimizer_lowers_the_error(self) -> None:
        target = [0.3, -0.2]
        options: dict[str, Any]
        for options in (dict(), dict(momentum=0.8), dict(momentum=0.8, nesterov=True),
                        dict(optimizer="adam", weight_decay=1e-4)):
            with self.subTest(**options):
                trainer = SignalTrainer(network(), **TIMING, **options)
                errors = []
                for _ in range(60):
                    rates = trainer.forward(INPUTS).cast("B").cast("f")
                    errors.append(0.0)
                    for position, rate in enumerate(rates):
                        trainer.signals[position] = target[position % 2] - rate
                        errors[-1] += trainer.signals[position] ** 2
                    trainer.learn(0.02)
                self.assertLess(errors[-1], 0.2 * errors[0])
        self.assertGreater(trainer.network._adam_steps, 0)

    def test_traces_give_the_exact_credit_where_nothing_fades_or_lingers(self) -> None:
        """With no decay and no memory in the membranes, a trace is one step's slope, so it equals the reverse."""
        timing: Dynamics = {"dt": 0.1, "tau_m": 0.1, "tau_r": 0.1}
        gradients = []
        for credit in ("reverse", "traces"):
            trainer = SignalTrainer(network(("tanh", "elu", "linear")), **timing, credit=credit, trace_decay=0.0)
            trainer.forward(INPUTS)
            trainer.backward(frames(SIGNALS, WIDTHS[-1]))
            gradients.append(trainer._gradients)
        for exact, traced in zip(*gradients):
            self.assertAlmostEqual(exact, traced, places=4)

    def test_fading_traces_learn_what_mattered_earlier(self) -> None:
        """A cue at the first step is rewarded at the last: only traces that last connect the two."""
        timing: Dynamics = {"dt": 0.1, "tau_m": 0.1, "tau_r": 0.1}
        cue = [[[1.0] * 4] * BATCH, *[[[0.0] * 4] * BATCH] * 4]
        late = array("f", bytes(4 * 4 * BATCH * 2)) + array("f", [1.0] * (BATCH * 2))
        sizes = []
        for decay in (0.0, 0.9):
            trainer = SignalTrainer(network(("linear",) * 3), **timing, credit="traces", trace_decay=decay)
            trainer.forward([[value for row in frame for value in row] for frame in cue])
            trainer.backward(frames(late, 2))
            sizes.append(max(map(abs, trainer._gradients[:20])))
        self.assertEqual(sizes[0], 0.0)
        self.assertGreater(sizes[1], 0.0)


class LoopTests(unittest.TestCase):
    """The first two outputs come back as the last two inputs; the first input is sometimes missing."""

    FEEDBACK = {2: 0, 3: 1, 0: 1}

    def inputs(self) -> array[float]:
        values = array("f", INPUTS.cast("B").cast("f"))
        for row in range(STEPS * BATCH):
            values[4 * row + 2] = values[4 * row + 3] = float("nan")
            if row % 3 == 1:
                values[4 * row] = float("nan")
        return values

    def trainer(self, model: MultilayerGLE) -> LoopTrainer:
        return LoopTrainer(model, self.FEEDBACK, **TIMING)

    def test_missing_inputs_come_from_the_outputs_before(self) -> None:
        trainer = self.trainer(network())
        rates = trainer.forward(self.inputs()).cast("B").cast("f")
        for row in range(STEPS * BATCH):
            before = rates[2 * (row - BATCH):2 * (row - BATCH) + 2] if row >= BATCH else array("f", [0.0, 0.0])
            self.assertEqual(list(trainer.inputs[4 * row + 2:4 * row + 4]), list(before))
            if row % 3 == 1:
                self.assertEqual(trainer.inputs[4 * row], before[1])
            else:
                self.assertEqual(trainer.inputs[4 * row], INPUTS.cast("B").cast("f")[4 * row])
        plain = SignalTrainer(network(), **TIMING)
        for own, other in zip(rates, plain.forward(trainer.inputs).cast("B").cast("f")):
            self.assertAlmostEqual(own, other, places=5)

    def test_a_block_may_go_on_from_the_last(self) -> None:
        whole, halves = self.trainer(network()), self.trainer(network())
        expected = whole.forward(self.inputs()).tolist()
        half = STEPS * BATCH * 2
        got = [step for part in range(2)
               for step in halves.forward(self.inputs()[part * half:(part + 1) * half], fresh=not part).tolist()]
        for own, other in zip(sum(sum(got, []), []), sum(sum(expected, []), [])):
            self.assertAlmostEqual(own, other, places=5)

    def test_a_fresh_block_starts_from_rest(self) -> None:
        timings: tuple[Dynamics, ...] = (TIMING, {"dt": 0.5, "tau_m": 0.5, "tau_r": 0.5})
        for timing in timings:
            trainer = LoopTrainer(network(), self.FEEDBACK, **timing)
            first = trainer.forward(self.inputs()).tolist()
            self.assertEqual(trainer.forward(self.inputs()).tolist(), first)
            self.assertNotEqual(trainer.forward(self.inputs(), fresh=False).tolist(), first)

    def test_credit_goes_back_through_the_loop(self) -> None:
        for times, elapsed in ((False, None), (True, None), (False, [0.1, 0.4, 0.2, 0.7, 0.1, 0.3])):
            with self.subTest(times=times, elapsed=elapsed):
                model = network(("tanh", "logistic", "tanh"), times)

                def value() -> float:
                    rates = self.trainer(model).forward(self.inputs(), elapsed=elapsed).cast("B").cast("f")
                    return sum(map(float.__mul__, rates, SIGNALS))

                trainer = self.trainer(model)
                trainer.forward(self.inputs(), elapsed=elapsed)
                trainer.backward(frames(SIGNALS, 2))
                first = 0
                for buffer in parameters(model):
                    ReverseTests.check(self, value, buffer, trainer._gradients[first:first + len(buffer)])
                    first += len(buffer)

    def test_bad_feedback_is_refused(self) -> None:
        for feedback in ({9: 0}, {0: 2}):
            with self.assertRaisesRegex(ValueError, "feedback"):
                LoopTrainer(network(), feedback, **TIMING)


class RowTests(unittest.TestCase):
    def test_a_network_that_remembers_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "time constants"):
            RowTrainer(network(times=True))

    def test_rows_need_not_fill_the_batch(self) -> None:
        model = network()
        trainer = RowTrainer(model, optimizer="sgd")
        rows = noise(4 * WIDTHS[0], 5)
        answers = trainer.rows(rows)
        self.assertEqual((len(answers), len(trainer.signals)), (8, 8))
        wanted = noise(8, 6)
        trainer.signals[:] = wanted
        below = trainer.backward(input_signals=True)
        slopes = trainer._gradients[:]

        def value() -> float:
            return sum(map(float.__mul__, RowTrainer(model).rows(rows), wanted))

        first = 0
        for buffer in parameters(model):
            # The gradient is the mean over the four rows, as step() divides it by the batch.
            ReverseTests.check(self, value, buffer, [slope / BATCH * 4 for slope in slopes[first:first + len(buffer)]])
            first += len(buffer)
        ReverseTests.check(self, value, rows, below)


class SlowCopyTests(unittest.TestCase):
    def test_it_goes_a_share_of_the_way(self) -> None:
        model = network()
        slow = SlowCopy(model, rate=0.25)
        before = model.layers[0].weights[0]
        model.layers[0].weights[0] = before + 1.0
        slow.follow()
        self.assertAlmostEqual(slow.network.layers[0].weights[0], before + 0.25, places=6)
        self.assertEqual(slow.network.layers[0].weights[1], model.layers[0].weights[1])


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class GPUTests(unittest.TestCase):
    def test_a_gpu_learns_what_the_cpu_learns(self) -> None:
        own = network()
        other = MultilayerGLE.from_state_dict(own.state_dict(), device=BLOCK_DEVICE)
        for model in (own, other):
            trainer = SignalTrainer(model, **TIMING)
            rates = trainer.forward(INPUTS)
            for position, rate in enumerate(rates.cast("B").cast("f")):
                trainer.signals[position] = 0.2 - rate
            trainer.learn(0.05)
        for mine, theirs in zip(parameters(own), parameters(other)):
            for left, right in zip(mine, theirs):
                self.assertAlmostEqual(left, right, places=4)


if __name__ == "__main__":
    unittest.main()
