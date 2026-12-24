"""Block learning on a GPU: the block's loss, its exact gradient, the boundary and the optimizers."""

from __future__ import annotations

from array import array
from math import sin
from typing import TYPE_CHECKING, Any
import unittest
from unittest import mock

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT, held_afterwards
from elisa_learn import MultilayerGLE, _sequence_buffer
from elisa_learn._gpu_training import _blocks

if TYPE_CHECKING:
    from elisa_learn._gpu_training._gpu import GPUTraining
    from elisa_learn._types import Dynamics

BATCH, WIDTHS, STEPS = 3, (2, 7, 3), 12
INTEGRATION: Dynamics = {"dt": .1, "tau_m": .4, "tau_r": .3}
INPUTS = [[[sin(.7 * step + sample + feature) for feature in range(WIDTHS[0])] for sample in range(BATCH)]
          for step in range(STEPS)]
TARGETS = [[[.5 * sin(.3 * step + 2 * sample + output) for output in range(WIDTHS[-1])] for sample in range(BATCH)]
           for step in range(STEPS)]


def network(seed: int = 0, **options: Any) -> MultilayerGLE:
    return MultilayerGLE.from_widths(BATCH, WIDTHS, seed=seed, device=BLOCK_DEVICE, **options)


def parameters(model: MultilayerGLE) -> list[tuple[int, str, int, float]]:
    """Every weight and bias of the network, as (layer, name, position, value)."""
    return [(position, name, place, value) for position, layer in enumerate(model.state_dict()["layers"])
            for name in ("weights", "bias") for place, value in enumerate(layer[name])]


def moved(model: MultilayerGLE, layer: int, name: str, place: int, change: float) -> MultilayerGLE:
    """A copy of the network at rest with one parameter changed."""
    checkpoint = model.state_dict()
    checkpoint["layers"][layer][name][place] += change
    return MultilayerGLE.from_state_dict(checkpoint, device=BLOCK_DEVICE)


def kept_values(gpu: GPUTraining | None) -> array[float]:
    """What every network keeps in the block buffer from call to call: its gradient, then its sums and gains."""
    assert gpu is not None
    values = array("f", [0.]) * (gpu.networks * gpu._block_kept)
    gpu._copy(gpu._library.elisa_gpu_read_blocks, values, 0)
    return values


def block_loss(model: MultilayerGLE, steps: int = STEPS) -> float:
    """The loss of the first `steps` steps as one block, with the weights left still."""
    model.reset_state()
    return model.train_blocks(INPUTS[:steps], TARGETS[:steps], block=steps, eta=0.0, boundary="zero", **INTEGRATION)


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class BlockLearning(unittest.TestCase):
    def test_a_block_reports_the_loss_its_steps_have_with_still_weights(self) -> None:
        model = network()
        for steps in (1, 2, STEPS):
            model.reset_state()
            stepwise = model.train(INPUTS[:steps], TARGETS[:steps], eta=0.0, **INTEGRATION)
            self.assertAlmostEqual(block_loss(model, steps), stepwise, places=6)

    def test_a_step_descends_the_blocks_loss_exactly(self) -> None:
        """A plain step moves each parameter down the slope of the block's summed loss, found here by differences."""
        model, eta, nudge = network(), .01, .01
        before = parameters(model)
        model.reset_state()
        model.train_blocks(INPUTS, TARGETS, block=STEPS, eta=eta, boundary="zero", **INTEGRATION)
        after = parameters(model)
        scale = STEPS * WIDTHS[-1] / 2
        largest = max(abs(new[3] - old[3]) for old, new in zip(before, after))
        self.assertGreater(largest, 1e-4)
        start = network()
        for (layer, name, place, old), (_, _, _, new) in zip(before, after):
            slope = (block_loss(moved(start, layer, name, place, nudge))
                     - block_loss(moved(start, layer, name, place, -nudge))) / (2 * nudge)
            self.assertAlmostEqual(new - old, -eta * scale * slope, delta=.02 * largest,
                                   msg=f"layer {layer} {name}[{place}]")

    def test_blocks_of_one_chunk_step_one_after_another(self) -> None:
        whole, split = network(), network()
        whole.reset_state()
        whole.train_blocks(INPUTS, TARGETS, block=4, eta=.01, boundary="zero", **INTEGRATION)
        split.reset_state()
        for first in range(0, STEPS, 4):
            split.train_blocks(INPUTS[first:first + 4], TARGETS[first:first + 4], block=4, eta=.01, boundary="zero",
                               **INTEGRATION)
        for one, other in zip(parameters(whole), parameters(split)):
            self.assertAlmostEqual(one[3], other[3], places=6)

    def test_the_calibrated_boundary_changes_what_later_blocks_learn(self) -> None:
        results = []
        for boundary in ("zero", "calibrated"):
            model = network()
            model.reset_state()
            model.train_blocks(INPUTS, TARGETS, block=3, eta=.02, boundary=boundary, **INTEGRATION)
            results.append([value for *_, value in parameters(model)])
        self.assertGreater(max(abs(one - other) for one, other in zip(*results)), 1e-5)
        self.assertTrue(all(value == value for value in results[1]))

    def test_blocks_go_on_as_they_would_have_without_a_question_between_them(self) -> None:
        """predict and evaluate leave the trajectory, the boundary and the curvature as they are."""
        def trained(asks: bool, from_rest: bool = False) -> tuple[list[float], list[float]]:
            model, losses = network(), []
            for _ in range(3):
                losses.append(model.train_blocks(INPUTS, TARGETS, block=4, eta=1.0, optimizer="gauss_newton", trust=True,
                                                 boundary="calibrated", **INTEGRATION))
                if asks:
                    before = model.state_dict()
                    model.predict(INPUTS, from_rest=from_rest, **INTEGRATION)
                    model.evaluate(INPUTS, TARGETS, from_rest=from_rest, repeat=2, **INTEGRATION)
                    self.assertEqual(model.state_dict(), before)
            return losses, [value for *_, value in parameters(model)]
        plain = trained(False)
        self.assertEqual(trained(True), plain)
        self.assertEqual(trained(True, from_rest=True), plain)

    def test_whitening_changes_the_step_and_leaves_it_finite(self) -> None:
        results = []
        whitening: dict[str, Any]
        for whitening in ({}, dict(whiten=1.0, whiten_cut=.2), dict(whiten=1.0), dict(whiten_band=.2)):
            model = network()
            model.reset_state()
            model.train_blocks(INPUTS, TARGETS, block=STEPS, eta=.01, boundary="zero", **whitening, **INTEGRATION)
            results.append([value for *_, value in parameters(model)])
        for changed in results[1:]:
            self.assertTrue(all(value == value for value in changed))
            self.assertGreater(max(abs(one - other) for one, other in zip(results[0], changed)), 1e-6)

    def test_a_gauss_newton_step_divides_the_whitened_gradient_by_the_plain_curvature(self) -> None:
        """Whitening changes the gradient the curvature divides, not the probes the curvature comes from."""
        steps, curvatures = [], []
        whitening: dict[str, Any]
        for whitening in ({}, dict(whiten=1.0, whiten_band=.2)):
            model = network()
            model.reset_state()
            model.train_blocks(INPUTS, TARGETS, block=STEPS, eta=1.0, optimizer="gauss_newton", trust=False,
                               damping=.01, step_bound=.05, **whitening, **INTEGRATION)
            steps.append([value for *_, value in parameters(model)])
            curvatures.append([factor.tolist() for factor in model._block_learner.curvature.left])
        self.assertTrue(all(value == value for value in steps[1]))
        self.assertGreater(max(abs(one - other) for one, other in zip(*steps)), 1e-6)
        self.assertEqual(curvatures[0], curvatures[1])

    def test_every_optimizer_lowers_the_loss(self) -> None:
        """Gauss-Newton steps take the whole sequence as one block: a step from four steps' probes is too noisy to
        lower this loss reliably, whatever the probe noise."""
        whole = dict(optimizer="gauss_newton", eta=1.0, block=STEPS)
        trusting = dict(whole, trust=True, damping=1.0, damping_floor=0.0, probe_every=1, step_bound=None)
        choices = [dict(optimizer="sgd", eta=.02), dict(optimizer="sgd", eta=.01, momentum=.9),
                   dict(optimizer="adam", eta=.01), trusting, dict(trusting, damping_floor=.01, step_bound=.5),
                   dict(trusting, damping_floor=.01, step_bound=.5, probe_every=3),
                   dict(whole, step_bound=.05, probe_every=1), dict(whole, eta=10.0)]
        for choice in choices:
            model, losses = network(), []
            for _ in range(40):
                model.reset_state()
                losses.append(model.train_blocks(INPUTS, TARGETS, **{"block": 4, **choice}, **INTEGRATION))
            self.assertLess(losses[-1], .7 * losses[0], msg=str(choice))

    def test_gauss_newton_probes_every_probe_every_blocks(self) -> None:
        """The first block probes, then every probe_every-th, counted across calls."""
        model = network()
        for _ in range(3):
            model.train_blocks(INPUTS, TARGETS, block=4, eta=1.0, optimizer="gauss_newton", probe_every=3,
                               **INTEGRATION)
        blocks = 3 * -(-STEPS // 4)
        self.assertEqual(model._block_learner.curvature.probes, -(-blocks // 3))

    def test_a_shown_curvature_refuses_to_be_set_or_written(self) -> None:
        model = network()
        model.train_blocks(INPUTS, TARGETS, block=4, eta=1.0, optimizer="gauss_newton", **INTEGRATION)
        learner = model._block_learner
        shown = learner.curvature
        assert shown is not None
        for name in ("damping", "decay", "probes", "damping_floor", "step_bound", "invert_every", "block", "shapes", "left"):
            with self.assertRaisesRegex(AttributeError, f"Curvature.{name} cannot be set.*first train_blocks"):
                setattr(shown, name, 1.0)
        for factor in (*shown.left, *shown.right):
            with self.assertRaises(TypeError):
                factor[0, 0] = 1.0
        with self.assertRaisesRegex(TypeError, "changes nothing"):
            shown.factors[0] = 1.0
        for name in ("curvatures", "accepted", "rejected"):
            with self.assertRaisesRegex(AttributeError, f"BlockLearner.{name} is gone"):
                setattr(learner, name, 0)
        with self.assertRaisesRegex(AttributeError, "would not heed it"):
            learner.probes = 0  # type: ignore[attr-defined]

    def test_the_wavefronts_give_the_bits_of_the_passes_a_layer_at_a_time(self) -> None:
        """The zero boundary takes both wavefronts, the calibrated one the reverse's, and a Gauss-Newton probe the
        reverse's on noise; taking the layers one at a time gives the same losses and parameters."""
        choices = [dict(boundary="zero", optimizer="adam", eta=.05), dict(boundary="calibrated", optimizer="adam", eta=.05),
                   dict(boundary="zero", optimizer="gauss_newton", eta=1.0, probe_every=1)]
        for choice in choices:
            self.assert_both_passes_agree(WIDTHS, choice)

    def test_a_network_of_more_than_512_neurons_takes_the_wavefronts_with_the_same_bits(self) -> None:
        """The wavefronts keep one value of each neuron in shared memory, so a network of up to 1,024 neurons fits."""
        self.assert_both_passes_agree((2, 500, 30, 3), dict(boundary="zero", optimizer="adam", eta=.05))

    def assert_both_passes_agree(self, widths: tuple[int, ...], choice: dict[str, Any]) -> None:
        """Trains a network of `widths` with the wavefronts allowed and with the layers taken one at a time, from the
        same start, and checks that every loss and parameter is the same."""
        results = []
        for passes in (_blocks._WAVEFRONT_PASSES, _blocks._LAYER_PASSES):
            with mock.patch.object(_blocks, "_PASSES", passes):
                model, losses = MultilayerGLE.from_widths(BATCH, widths, seed=0, device=BLOCK_DEVICE), []
                for _ in range(3):
                    model.reset_state()
                    losses.append(model.train_blocks(INPUTS, TARGETS, block=5, **choice, **INTEGRATION))
                results.append((losses, parameters(model)))
        self.assertEqual(results[0], results[1], msg=f"{widths} {choice}")

    def test_a_softmax_output_learns_in_blocks(self) -> None:
        """Each sample holds its own steady input, and the network learns to name the sample."""
        model = MultilayerGLE.from_widths(BATCH, WIDTHS, output_activation="softmax", device=BLOCK_DEVICE)
        steady = [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]]
        targets = [[[1.0 if output == sample else 0.0 for output in range(WIDTHS[-1])] for sample in range(BATCH)]
                   for _ in range(STEPS)]
        losses = []
        for _ in range(40):
            model.reset_state()
            losses.append(model.train_blocks([steady] * STEPS, targets, block=6, eta=.05, optimizer="adam",
                                             **INTEGRATION))
        self.assertLess(losses[-1], .5 * losses[0])

    def test_a_chunk_that_leaves_the_weights_still_runs_forward_in_blocks(self) -> None:
        """Its loss, recorded rates and end state match running it step by step, as a chunk whose phases are timed runs.
        Metal runs such a chunk in blocks; the other backends take steps either way."""
        results = []
        for timed in (True, False):
            model = MultilayerGLE.from_widths(BATCH, WIDTHS, output_activation="softmax", device=BLOCK_DEVICE)
            loss, rates = model.train(INPUTS, TARGETS, eta=0.0, record_layer=-1, timed=timed, **INTEGRATION)
            hidden = model.run(INPUTS, TARGETS, eta=0.0, record_layer=0, timed=timed, **INTEGRATION)
            # CUDA and ROCm cannot take the phases of a softmax layer apart.
            self.assertEqual(model.device_metrics["phase_seconds"] is not None, timed and BLOCK_DEVICE == "metal")
            state = [value for layer in model.state_dict()["layers"] for name in ("soma", "rates", "errors")
                     for value in layer[name]]
            results.append((loss, list(rates.cast("B").cast("f")), list(hidden.cast("B").cast("f")), state))
        (loss, *values), (blocked_loss, *blocked_values) = results
        self.assertAlmostEqual(loss, blocked_loss, places=6)
        for one, other in zip(values, blocked_values):
            self.assertEqual(len(one), len(other))
            self.assertLess(max(abs(a - b) for a, b in zip(one, other)), 1e-5)

    def test_a_longer_block_keeps_what_each_network_kept_from_the_last_call(self) -> None:
        """A longer block needs a larger block buffer, which takes over every gradient, sum and gain the networks keep
        from call to call; a call that only tapes leaves them as they were."""
        model = network()
        model.reset_state()
        model.train_blocks(INPUTS[:4], TARGETS[:4], block=2, eta=.01, **INTEGRATION)
        before = kept_values(model._gpu)
        self.assertTrue(any(before[model._gpu.parameter_count:]), "the second block fits gains")
        settings = _blocks._settings(STEPS, "calibrated", .99, 0.0, None, 0.0, INTEGRATION["dt"], "single")
        model._gpu.run_blocks(_sequence_buffer(INPUTS, BATCH, WIDTHS[0], "inputs"),
                              _sequence_buffer(TARGETS, BATCH, WIDTHS[-1], "targets"), BATCH, STEPS,
                              (*INTEGRATION.values(), 0.0, 1.0), _blocks._plan(settings, _blocks._TAPE, True))
        self.assertEqual(kept_values(model._gpu), before)

    def test_a_reverse_in_a_call_of_its_own_reads_what_the_call_before_taped(self) -> None:
        """A call that only tapes needs fewer tapes than one that reverses, so the reverse's call may need a larger
        block buffer; that buffer keeps the tapes, and the gradient is the one a call that tapes and reverses
        leaves."""
        settings = _blocks._settings(STEPS, "zero", .99, 0.0, None, 0.0, INTEGRATION["dt"], "single")
        chunk = (_sequence_buffer(INPUTS, BATCH, WIDTHS[0], "inputs"), _sequence_buffer(TARGETS, BATCH, WIDTHS[-1], "targets"),
                 BATCH, STEPS, (*INTEGRATION.values(), 0.0, 1.0))
        credit = _blocks._REVERSE | _blocks._GRADIENT
        gradients = []
        for calls in ((_blocks._TAPE | credit,), (_blocks._TAPE, credit)):
            model = network()
            for phases in calls:
                model._gpu.run_blocks(*chunk, _blocks._plan(settings, phases, False))
            gradients.append(list(model._gpu.gradient(0)))
        self.assertTrue(any(gradients[0]))
        self.assertEqual(gradients[1], gradients[0])

    def test_a_trainer_takes_the_block_kernels_when_it_first_learns_in_blocks(self) -> None:
        """CUDA and ROCm load them apart, so that a network that never learns in blocks never pays for them."""
        model = network()
        loads_apart = hasattr(model._gpu._library, "elisa_gpu_load_blocks")
        self.assertEqual(model._gpu._holds_blocks, not loads_apart)
        model.train_blocks(INPUTS[:4], TARGETS[:4], block=2, eta=.01, **INTEGRATION)
        self.assertTrue(model._gpu._holds_blocks)

    def test_adams_first_call_lets_go_of_the_state_from_before_its_moments(self) -> None:
        model = network()
        model.train_blocks(INPUTS, TARGETS, block=4, eta=.01, **INTEGRATION)
        held, fresh = held_afterwards(model, lambda one: one.train_blocks(
            INPUTS, TARGETS, block=4, eta=.01, optimizer="adam", **INTEGRATION))
        self.assertEqual(held, fresh)

    def test_what_block_learning_cannot_do_is_refused(self) -> None:
        model = network()
        with self.assertRaisesRegex(ValueError, "boundary"):
            model.train_blocks(INPUTS, TARGETS, block=4, eta=.01, boundary="open", **INTEGRATION)
        with self.assertRaisesRegex(ValueError, "block"):
            model.train_blocks(INPUTS, TARGETS, block=0, eta=.01, **INTEGRATION)
        with self.assertRaisesRegex(ValueError, "whiten"):
            model.train_blocks(INPUTS, TARGETS, block=4, eta=.01, whiten=-1.0, **INTEGRATION)
        with self.assertRaisesRegex(ValueError, "damping_floor"):
            model.train_blocks(INPUTS, TARGETS, block=4, eta=1.0, optimizer="gauss_newton", damping_floor=-.1,
                               **INTEGRATION)
        with self.assertRaisesRegex(ValueError, "step_bound"):
            model.train_blocks(INPUTS, TARGETS, block=4, eta=1.0, optimizer="gauss_newton", step_bound=0.0,
                               **INTEGRATION)
        with self.assertRaisesRegex(ValueError, "probe_every"):
            model.train_blocks(INPUTS, TARGETS, block=4, eta=1.0, optimizer="gauss_newton", probe_every=0,
                               **INTEGRATION)
        for invert_every in (0, 2.0, True):
            with self.assertRaisesRegex(ValueError, "invert_every"):
                model.train_blocks(INPUTS, TARGETS, block=4, eta=1.0, optimizer="gauss_newton",
                                   invert_every=invert_every, **INTEGRATION)
        with self.assertRaisesRegex(RuntimeError, "GPU"):
            MultilayerGLE.from_widths(BATCH, WIDTHS).train_blocks(INPUTS, TARGETS, block=4, eta=.01, **INTEGRATION)


if __name__ == "__main__":
    unittest.main()
