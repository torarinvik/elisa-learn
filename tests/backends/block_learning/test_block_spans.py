"""Block passes as spans: each layer over all of a block's steps, to rounding as a layer at a time."""
from array import array
import importlib.util
from math import sin
import unittest
from unittest import mock

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT
from elisa_learn import GLEPopulation, MultilayerGLE
from elisa_learn._gpu_training import _blocks

HAS_SPANS = BLOCK_DEVICE in ("cuda", "rocm", "metal")
# Left to itself, Metal takes the wavefronts wherever the network fits them, since a wavefront takes each pass of a
# block in one launch, with no matrix products.
SPANS_PAST_WAVEFRONTS = BLOCK_DEVICE == "metal"
# Forty steps are enough for a scan to share a neuron's steps out among four segments.
NETWORKS, BATCH, WIDTHS, STEPS = 2, 3, (2, 7, 5, 3), 40
# A network of more neurons than a wavefront holds, with the same inputs and outputs.
WIDE = (2, 600, 500, 3)
# Five layers of unequal widths with the same inputs and outputs. Where a span takes each layer's gradient inside the
# reverse, their credits take turns at two stretches of the tape of credits, so a layer that wrote its credits there
# before the gradient of the layer two above had read that layer's would overwrite credits of another width.
DEEP = (2, 9, 4, 7, 5, 3)
INTEGRATION = dict(dt=.1, tau_m=.4, tau_r=.3)
CHOICES = [dict(optimizer="sgd", eta=.05, momentum=.5), dict(optimizer="adam", eta=.01),
           dict(optimizer="sgd", eta=.05, whiten=1.0, whiten_cut=.2, whiten_band=.2)]
if importlib.util.find_spec("numpy") is not None:
    CHOICES.append(dict(optimizer="gauss_newton", eta=1.0, probe_every=2))
# How blocks/block_layout.elisa sums a gradient: a span's parts take about PART_ROWS rows of steps and samples each,
# and its partial gradients at most PART_VALUES values; a tile's come in TILE_PARTS parts. Every tape starts on a
# multiple of TAPE_ALIGNMENT values.
PART_ROWS, PART_VALUES, TILE_PARTS, TAPE_ALIGNMENT = 128, 4194304, 8, 64
# A block of 43 steps of BATCH samples has 129 rows of steps and samples, so a span sums its gradient in two parts of
# 65 rows and 64.
PARTED_STEPS = 43
# Sums in single precision agree to a few parts in ten million of their largest value; this leaves room for longer
# sums.
RELATIVE = 1e-5


def inputs_of(network=0, steps=STEPS):
    return [[[sin(.7 * step + sample + feature + network) for feature in range(WIDTHS[0])] for sample in range(BATCH)]
            for step in range(steps)]


def targets_of(network=0, steps=STEPS):
    return [[[.5 * sin(.3 * step + 2 * sample + output - network) for output in range(WIDTHS[-1])]
             for sample in range(BATCH)] for step in range(steps)]


def parameters(checkpoint):
    """Every weight and bias of one network's checkpoint, in order."""
    return [value for layer in checkpoint["layers"] for name in ("weights", "bias") for value in layer[name]]


def taken_for(passes):
    """The passes a call that asks for `passes` takes: those it asks for, but the wavefronts for spans on a host that
    has none."""
    return _blocks._WAVEFRONT_PASSES if passes == _blocks._SPAN_PASSES and not HAS_SPANS else passes


def check_taken(gpu, passes):
    """Fails unless the backend's last call took the passes a call asking for `passes` takes, so that a test of spans
    cannot pass on other passes where the span kernels or the matrix library are missing."""
    if gpu.settled_passes != taken_for(passes):
        raise AssertionError(f"asked for passes {passes}, the backend took {gpu.settled_passes}")


def recorded(passes, block, record_layer, **options):
    """A layer's rates over two calls of forward passes in blocks, the second going on from where the first ended,
    with the passes run as `passes`."""
    with mock.patch.object(_blocks, "_PASSES", passes):
        model = MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=BLOCK_DEVICE, **options)
        rates = [value for call in range(2) for step in model.run_blocks(inputs_of(call), block=block,
                                                                         record_layer=record_layer, **INTEGRATION).tolist()
                 for sample in step for value in sample]
    check_taken(model._gpu, passes)
    return rates


def aligned(count):
    return -(-count // TAPE_ALIGNMENT) * TAPE_ALIGNMENT


def credit_tapes(gpu, block, spans):
    """Every network's tape of credits, read from where blocks/block_host.elisa lays it out in the block buffer: after
    what the networks keep, what each holds for the call, with its weights transposed where the blocks run a sample
    at a time and its partial gradients in a span's parts or a tile's where there is more than one part (one part is
    the gradient itself), and every network's tape of rates."""
    neurons, parameters, rows = sum(WIDTHS[1:]), gpu.parameter_count, block * BATCH
    wanted, allowed = -(-rows // PART_ROWS), PART_VALUES // parameters
    parts = (1 if wanted < 2 or allowed < 2 else min(wanted, allowed)) if spans else TILE_PARTS
    transposed = 0 if spans else parameters - neurons
    called = 4 * BATCH * neurons + BATCH + transposed + (parts * parameters if parts > 1 else 0)
    length = aligned(rows * neurons)
    values = array("f", [0.]) * (gpu.networks * length)
    gpu._copy(gpu._library.elisa_gpu_read_blocks, values,
              aligned(gpu.networks * (gpu._block_kept + called)) + gpu.networks * length)
    return [values[network * length + place] for network in range(gpu.networks) for place in range(rows * neurons)]


def reversed_credits(passes, block):
    """Each network's credits of a population's last block after a call that tapes and reverses blocks of `block`
    steps, with the passes run as `passes`."""
    with mock.patch.object(_blocks, "_PASSES", passes):
        population = GLEPopulation.from_widths(NETWORKS, BATCH, WIDTHS, seed=0, device=BLOCK_DEVICE)
        settings = _blocks._settings(block, "zero", 1.0, 0.0, None, 0.0, INTEGRATION["dt"], "single")
        population._gpu.run_blocks(population._packed([inputs_of(n) for n in range(NETWORKS)], WIDTHS[0], "inputs"),
                                   population._packed([targets_of(n) for n in range(NETWORKS)], WIDTHS[-1], "targets"),
                                   BATCH, STEPS, (*INTEGRATION.values(), 0.0, 1.0),
                                   _blocks._plan(settings, _blocks._TAPE | _blocks._REVERSE, False))
    check_taken(population._gpu, passes)
    return credit_tapes(population._gpu, block, passes == _blocks._SPAN_PASSES)


def summed_gradients(passes, whiten, widths=WIDTHS):
    """Each network's gradient over one block of PARTED_STEPS steps, after a call that tapes, reverses, whitens where
    `whiten` is set, and sums, with the passes run as `passes`. Without whitening a span takes each layer's gradient
    inside the reverse; with it, after."""
    with mock.patch.object(_blocks, "_PASSES", passes):
        population = GLEPopulation.from_widths(NETWORKS, BATCH, widths, seed=0, device=BLOCK_DEVICE)
        settings = _blocks._settings(PARTED_STEPS, "zero", 1.0, 1.0 if whiten else 0.0, .2, .2 if whiten else 0.0,
                                     INTEGRATION["dt"], "single")
        population._gpu.run_blocks(
            population._packed([inputs_of(n, PARTED_STEPS) for n in range(NETWORKS)], WIDTHS[0], "inputs"),
            population._packed([targets_of(n, PARTED_STEPS) for n in range(NETWORKS)], WIDTHS[-1], "targets"),
            BATCH, PARTED_STEPS, (*INTEGRATION.values(), 0.0, 1.0),
            _blocks._plan(settings, _blocks._credit_phases(settings), False))
        check_taken(population._gpu, passes)
        return [value for network in range(NETWORKS) for value in population._gpu.gradient(network)]


def trained(passes, block, choice, widths=WIDTHS, **options):
    """A network's losses and parameters after three calls on the same sequence with its block passes run as `passes`."""
    with mock.patch.object(_blocks, "_PASSES", passes):
        model, losses = MultilayerGLE.from_widths(BATCH, widths, seed=0, device=BLOCK_DEVICE, **options), []
        for _ in range(3):
            model.reset_state()
            losses.append(model.train_blocks(inputs_of(), targets_of(), block=block, boundary="zero", **choice,
                                             **INTEGRATION))
    check_taken(model._gpu, passes)
    return losses, parameters(model.state_dict())


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class BlockSpans(unittest.TestCase):
    def assert_close(self, one, other, places, message):
        self.assertEqual(len(one), len(other), msg=message)
        for left, right in zip(one, other):
            self.assertAlmostEqual(left, right, places=places, msg=message)

    def assert_relatively_close(self, one, other, message):
        """Each pair of values within RELATIVE of the largest value of either, which holds at any scale."""
        self.assertEqual(len(one), len(other), msg=message)
        largest = max(abs(value) for value in one + other)
        for left, right in zip(one, other):
            self.assertLessEqual(abs(left - right), RELATIVE * largest, msg=message)

    @unittest.skipUnless(HAS_SPANS, "spans need the Metal, CUDA or ROCm host")
    def test_a_forward_span_runs_as_the_pass_a_layer_at_a_time(self):
        """One block of four segments, blocks of two segments with a short last one, and blocks of one segment, a
        softmax output among them: every layer's rates, and where a second call takes the state on from."""
        for block in (STEPS, 17, 5):
            for options in ({}, dict(output_activation="softmax")):
                for record_layer in range(len(WIDTHS) - 1):
                    with self.subTest(block=block, record_layer=record_layer, **options):
                        self.assert_close(recorded(_blocks._SPAN_PASSES, block, record_layer, **options),
                                          recorded(_blocks._LAYER_PASSES, block, record_layer, **options), 5, "rates")

    @unittest.skipUnless(HAS_SPANS, "spans need the Metal, CUDA or ROCm host")
    def test_a_reverse_span_leaves_the_credits_of_a_reverse_a_layer_at_a_time(self):
        """Every network's credits at every step of a population's last block: one block of four segments, and blocks
        of two segments that leave a short last one."""
        for block in (STEPS, 17):
            with self.subTest(block=block):
                credits = reversed_credits(_blocks._SPAN_PASSES, block)
                self.assertTrue(any(credits), "the reverse leaves credits")
                self.assert_relatively_close(credits, reversed_credits(_blocks._LAYER_PASSES, block), "credits")

    @unittest.skipUnless(HAS_SPANS, "spans need the Metal, CUDA or ROCm host")
    def test_a_gradient_summed_in_parts_is_the_gradient_a_layer_at_a_time(self):
        """Every network's gradient over a block whose rows a span sums in two parts, the last one short, with the
        gradient taken inside the reverse and after it."""
        self.assertEqual(-(-PARTED_STEPS * BATCH // PART_ROWS), 2, "the block's rows fill two parts")
        for whiten in (False, True):
            with self.subTest(whiten=whiten):
                gradients = summed_gradients(_blocks._SPAN_PASSES, whiten)
                self.assertTrue(any(gradients), "the call leaves a gradient")
                self.assert_relatively_close(gradients, summed_gradients(_blocks._LAYER_PASSES, whiten), "gradients")

    @unittest.skipUnless(HAS_SPANS, "spans need the Metal, CUDA or ROCm host")
    def test_spans_learn_as_the_passes_a_layer_at_a_time(self):
        """One block of four segments, blocks of two segments with a short last one, and blocks of one segment,
        each with every way to step, a softmax output among them."""
        for block in (STEPS, 17, 5):
            for choice in CHOICES:
                for options in ({}, dict(output_activation="softmax")):
                    with self.subTest(block=block, **choice, **options):
                        losses, weights = trained(_blocks._SPAN_PASSES, block, choice, **options)
                        expected_losses, expected_weights = trained(_blocks._LAYER_PASSES, block, choice, **options)
                        self.assert_close(losses, expected_losses, 6, "losses")
                        self.assert_close(weights, expected_weights, 4, "parameters")

    @unittest.skipUnless(HAS_SPANS, "spans need the Metal, CUDA or ROCm host")
    def test_a_deep_network_of_unequal_layers_spans_as_the_passes_a_layer_at_a_time(self):
        """The gradient taken inside the reverse, where the layers' credits take turns at two stretches of the tape,
        and after it, where each layer keeps its own; then every way to step, over blocks of four segments and of
        two with a short last one."""
        for whiten in (False, True):
            with self.subTest(whiten=whiten):
                gradients = summed_gradients(_blocks._SPAN_PASSES, whiten, DEEP)
                self.assertTrue(any(gradients), "the call leaves a gradient")
                self.assert_relatively_close(gradients, summed_gradients(_blocks._LAYER_PASSES, whiten, DEEP),
                                             "gradients")
        for block in (STEPS, 17):
            for choice in CHOICES:
                with self.subTest(block=block, **choice):
                    losses, weights = trained(_blocks._SPAN_PASSES, block, choice, DEEP)
                    expected_losses, expected_weights = trained(_blocks._LAYER_PASSES, block, choice, DEEP)
                    self.assert_close(losses, expected_losses, 6, "losses")
                    self.assert_close(weights, expected_weights, 4, "parameters")

    def assert_fastest_is(self, widths, cases):
        """Left to the backend, each block of `cases`, given as its length, the passes the backend settles on and the
        passes that run alike, settles on those passes and learns as the passes alike do: the same losses and
        parameters. Passes settled as wavefronts run a layer at a time where the network does not fit one."""
        long_inputs, long_targets = inputs_of() + inputs_of(), targets_of() + targets_of()
        for block, settled, alike in cases:
            results = []
            for chosen in (_blocks._FASTEST_PASSES, alike):
                with mock.patch.object(_blocks, "_PASSES", chosen):
                    model = MultilayerGLE.from_widths(BATCH, widths, seed=0, device=BLOCK_DEVICE)
                    results.append((model.train_blocks(long_inputs, long_targets, block=block, boundary="zero", eta=.05,
                                                       **INTEGRATION), parameters(model.state_dict()), model._gpu.settled_passes))
            self.assertEqual(results[0][2], settled, msg=f"block {block}")
            self.assertEqual(results[0][:2], results[1][:2], msg=f"block {block}")

    @unittest.skipUnless(HAS_SPANS, "spans need the Metal, CUDA or ROCm host")
    def test_long_blocks_span_unless_told_otherwise(self):
        """Left to the backend, a block of SPAN_STEPS steps or more takes spans and a shorter one the wavefronts; on
        Metal a network that fits a wavefront takes the wavefronts for long blocks too."""
        long_passes = _blocks._WAVEFRONT_PASSES if SPANS_PAST_WAVEFRONTS else _blocks._SPAN_PASSES
        self.assert_fastest_is(WIDTHS, ((80, long_passes, long_passes),
                                        (40, _blocks._WAVEFRONT_PASSES, _blocks._WAVEFRONT_PASSES)))

    @unittest.skipUnless(HAS_SPANS, "spans need the Metal, CUDA or ROCm host")
    def test_a_network_too_wide_for_a_wavefront_spans_its_long_blocks(self):
        """Its shorter blocks take the passes a layer at a time that the wavefronts give way to."""
        self.assert_fastest_is(WIDE, ((80, _blocks._SPAN_PASSES, _blocks._SPAN_PASSES),
                                      (40, _blocks._WAVEFRONT_PASSES, _blocks._LAYER_PASSES)))

    @unittest.skipUnless(HAS_SPANS, "spans need the Metal, CUDA or ROCm host")
    def test_each_network_of_a_population_spans_as_it_would_alone(self):
        with mock.patch.object(_blocks, "_PASSES", _blocks._SPAN_PASSES):
            members = [MultilayerGLE.from_widths(BATCH, WIDTHS, seed=seed) for seed in range(NETWORKS)]
            population = GLEPopulation(members, device=BLOCK_DEVICE)
            alone = [MultilayerGLE.from_state_dict(member.state_dict(), device=BLOCK_DEVICE) for member in members]
            for _ in range(3):
                together = population.train_blocks([inputs_of(n) for n in range(NETWORKS)],
                                                   [targets_of(n) for n in range(NETWORKS)], block=STEPS, eta=.05,
                                                   boundary="zero", optimizer="adam", **INTEGRATION)
                separate = [model.train_blocks(inputs_of(n), targets_of(n), block=STEPS, eta=.05, boundary="zero",
                                               optimizer="adam", **INTEGRATION) for n, model in enumerate(alone)]
                self.assert_close(together, separate, 6, "losses")
            check_taken(population._gpu, _blocks._SPAN_PASSES)
            for checkpoint, model in zip(population.state_dicts(), alone):
                self.assert_close(parameters(checkpoint), parameters(model.state_dict()), 6, "parameters")

    @unittest.skipIf(HAS_SPANS, "the host has spans")
    def test_a_host_without_spans_takes_the_wavefronts_instead(self):
        self.assertEqual(trained(_blocks._SPAN_PASSES, STEPS, CHOICES[0]), trained(_blocks._WAVEFRONT_PASSES, STEPS, CHOICES[0]))


if __name__ == "__main__":
    unittest.main()
