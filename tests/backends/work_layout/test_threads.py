"""CPU threads must change how fast a chunk trains, never what it computes."""

from __future__ import annotations

from array import array
import os
from random import Random
from typing import TYPE_CHECKING, Any
import tempfile
import unittest
from unittest import mock

from elisa_learn import DenseGLE, GLEPopulation, MultilayerGLE, _arguments

if TYPE_CHECKING:
    from elisa_learn._types import Activation, Checkpoint


OPTIONS: dict[str, Any] = dict(dt=.25, tau_m=2., tau_r=1., eta=.05)
STATE = ("weights", "bias", "soma", "error_state", "rates", "errors", "feedback")


def network(seed: int, batch: int, widths: tuple[int, ...]) -> MultilayerGLE:
    random = Random(seed)
    return MultilayerGLE(DenseGLE(batch, inputs, outputs,
                                  [random.uniform(-.2, .2) for _ in range(inputs * outputs)])
                         for inputs, outputs in zip(widths, widths[1:]))


def packed(seed: int, shape: tuple[int, ...]) -> memoryview[float]:
    random = Random(seed)
    size = 1
    for extent in shape:
        size *= extent
    data = array("f", (random.uniform(-1., 1.) for _ in range(size)))
    return memoryview(data.tobytes()).cast("f", shape)


def chunk_of(chunks: memoryview[float], position: int) -> memoryview[float]:
    """One network's (steps, batch, width) chunk of a packed population buffer."""
    flat = chunks.cast("B").cast("f")
    size = len(flat) // chunks.shape[0]
    return flat[position * size:(position + 1) * size].cast("B").cast("f", chunks.shape[1:])


def state(model: MultilayerGLE) -> list[list[float]]:
    return [layer[field] for layer in model.state_dict()["layers"] for field in STATE]


class ThreadTests(unittest.TestCase):
    # Wide enough that the layers spread over the threads they are offered.
    BATCH, WIDTHS, STEPS = 64, (40, 160, 128, 6), 4

    def trained(self, method: str, threads: int,
                vectorized: bool = False) -> tuple[float | None, list[list[list[float]]], list[list[float]]]:
        model = network(7, self.BATCH, self.WIDTHS)
        inputs = packed(1, (self.STEPS, self.BATCH, self.WIDTHS[0]))
        signals = packed(2, (self.STEPS, self.BATCH, self.WIDTHS[-1]))
        options: dict[str, Any] = dict(OPTIONS, threads=threads, record_layer=1)
        if method == "train":
            options["vectorized"] = vectorized
        result = getattr(model, method)(inputs, signals, **options)
        loss, trajectory = result if method == "train" else (None, result)
        return loss, trajectory.tolist(), state(model)

    def test_training_is_identical_on_any_number_of_threads(self) -> None:
        for method, vectorized in (("train", False), ("train", True), ("run", False)):
            alone = self.trained(method, 1, vectorized)
            for threads in (2, 3, 7):
                with self.subTest(method=method, vectorized=vectorized, threads=threads):
                    self.assertEqual(self.trained(method, threads, vectorized), alone)

    def test_drives_summed_four_samples_at_a_time_in_any_order_change_nothing(self) -> None:
        """
        A vectorized step sums the drives of wide rows four samples and two
        outputs at a time; a batch four does not divide and an odd number of
        outputs leave samples and an output to the one-at-a-time sums.
        """
        widths, batch = (130, 131, 129), 6

        def trained(threads: int) -> tuple[float, bytes, bytes]:
            model = network(17, batch, widths)
            inputs = packed(9, (self.STEPS, batch, widths[0]))
            signals = packed(10, (self.STEPS, batch, widths[-1]))
            loss, trajectory = model.train(inputs, signals, threads=threads, record_layer=0, vectorized=True,
                                           **OPTIONS)
            return loss, trajectory.tobytes(), b"".join(array("f", values).tobytes() for values in state(model))

        alone = trained(1)
        for threads in (2, 3, 16):
            for part, shared, lone in zip(("loss", "trajectory", "state"), trained(threads), alone):
                with self.subTest(threads=threads, part=part):
                    self.assertEqual(shared, lone)

    def test_drives_written_block_by_block_ahead_of_the_neurons_change_nothing(self) -> None:
        """
        A plain vectorized layer writes its drives in a phase of their own,
        each run four samples and a block of outputs, with an odd output and a
        sample over. Workers that sweep a network of small layers still sum
        the drives with each run of samples, and a batch of fewer than four
        keeps them with its neurons. All give the bits of one thread.
        """
        for widths, batch, counts in (((130, 131, 129), 9, (2, 3, 7, 16)), ((96, 131, 70), 12, (2, 3)),
                                      ((130, 131, 129), 3, (2, 5))):
            def trained(threads: int) -> tuple[float, bytes, bytes]:
                model = network(19, batch, widths)
                inputs = packed(11, (self.STEPS, batch, widths[0]))
                signals = packed(12, (self.STEPS, batch, widths[-1]))
                loss, trajectory = model.train(inputs, signals, threads=threads, record_layer=0, vectorized=True,
                                               **OPTIONS)
                return loss, trajectory.tobytes(), b"".join(array("f", values).tobytes() for values in state(model))

            alone = trained(1)
            for threads in counts:
                for part, shared, lone in zip(("loss", "trajectory", "state"), trained(threads), alone):
                    with self.subTest(widths=widths, threads=threads, part=part):
                        self.assertEqual(shared, lone)

    def test_wide_layers_shared_at_a_small_batch_change_nothing(self) -> None:
        """
        A layer of many weights spreads over the threads even for one or two
        samples, where only its outputs and inputs give the workers runs.
        """
        widths = (256, 384, 64)
        for batch in (1, 2):
            def trained(threads: int) -> tuple[float, bytes, bytes]:
                model = network(13, batch, widths)
                inputs = packed(7, (self.STEPS, batch, widths[0]))
                signals = packed(8, (self.STEPS, batch, widths[-1]))
                loss, trajectory = model.train(inputs, signals, threads=threads, record_layer=0, vectorized=True,
                                               **OPTIONS)
                return loss, trajectory.tobytes(), b"".join(array("f", values).tobytes() for values in state(model))

            alone = trained(1)
            for threads in (2, 5, 16):
                for part, shared, lone in zip(("loss", "trajectory", "state"), trained(threads), alone):
                    with self.subTest(batch=batch, threads=threads, part=part):
                        self.assertEqual(shared, lone)

    def test_layers_stepped_alone_between_shared_layers_change_nothing(self) -> None:
        """
        Layers too small to share alternate with shared ones, and some workers
        find no run to take. The first layer is too large for the workers to
        sweep the whole network, so they step it layer by layer.
        """
        widths = (40, 448, 4, 512, 2)

        def trained(method: str, threads: int) -> tuple[float | None, bytes, bytes]:
            model = network(11, self.BATCH, widths)
            inputs = packed(5, (self.STEPS, self.BATCH, widths[0]))
            signals = packed(6, (self.STEPS, self.BATCH, widths[-1]))
            result = getattr(model, method)(inputs, signals, threads=threads, record_layer=2, **OPTIONS)
            loss, trajectory = result if method == "train" else (None, result)
            # As bytes, which compare quickly even where they differ.
            return loss, trajectory.tobytes(), b"".join(array("f", values).tobytes() for values in state(model))

        for method in ("train", "run"):
            alone = trained(method, 1)
            for threads in (2, 3, 7, 16):
                for part, shared, lone in zip(("loss", "trajectory", "state"), trained(method, threads), alone):
                    with self.subTest(method=method, threads=threads, part=part):
                        self.assertEqual(shared, lone)

    def test_networks_of_small_layers_swept_by_the_workers_change_nothing(self) -> None:
        """
        Every layer is small, so the workers sweep the whole network: each run
        of samples goes through every layer, then every layer learns at once.
        The layers keep transposed weights of several panels, of one panel and
        none, the batch is not a multiple of four, one layer has time constants
        of its own and backward weights that do not learn, and another is frozen.
        """
        batch, widths = 30, (70, 120, 100, 12, 3)

        def trained(method: str, threads: int, vectorized: bool) -> tuple[float | None, bytes, bytes]:
            random = Random(13)

            def weights(inputs: int, outputs: int) -> list[float]:
                return [random.uniform(-.2, .2) for _ in range(inputs * outputs)]

            model = MultilayerGLE([
                DenseGLE(batch, 70, 120, weights(70, 120), activation="tanh"),
                DenseGLE(batch, 120, 100, weights(120, 100), activation="logistic",
                         tau_m=[random.uniform(.5, 2.) for _ in range(100)], backward_weights=weights(120, 100)),
                DenseGLE(batch, 100, 12, weights(100, 12), activation="relu", eta_scale=0.),
                DenseGLE(batch, 12, 3, weights(12, 3))])
            inputs = packed(7, (self.STEPS, batch, widths[0]))
            signals = packed(8, (self.STEPS, batch, widths[-1]))
            options: dict[str, Any] = dict(OPTIONS, threads=threads, record_layer=2)
            if method == "train":
                options["vectorized"] = vectorized
            result = getattr(model, method)(inputs, signals, **options)
            loss, trajectory = result if method == "train" else (None, result)
            return loss, trajectory.tobytes(), b"".join(array("f", values).tobytes() for values in state(model))

        for method, vectorized in (("train", False), ("train", True), ("run", False)):
            alone = trained(method, 1, vectorized)
            for threads in (2, 3, 7, 16):
                for part, swept, lone in zip(("loss", "trajectory", "state"), trained(method, threads, vectorized), alone):
                    with self.subTest(method=method, vectorized=vectorized, threads=threads, part=part):
                        self.assertEqual(swept, lone)

    def test_a_network_with_little_work_is_swept_by_the_threads_it_pays_for(self) -> None:
        """
        Narrow layers and a small batch leave no layer enough work to share,
        but the whole network enough for three threads to sweep it. The batch
        makes six runs of samples, the last of two, and no more threads take
        part than there are runs.
        """
        batch, widths = 22, (5, 24, 24, 24, 3)

        def trained(method: str, threads: int) -> tuple[float | None, bytes, bytes]:
            model = network(17, batch, widths)
            inputs = packed(9, (self.STEPS, batch, widths[0]))
            signals = packed(10, (self.STEPS, batch, widths[-1]))
            result = getattr(model, method)(inputs, signals, threads=threads, record_layer=1, **OPTIONS)
            loss, trajectory = result if method == "train" else (None, result)
            return loss, trajectory.tobytes(), b"".join(array("f", values).tobytes() for values in state(model))

        for method in ("train", "run"):
            alone = trained(method, 1)
            for threads in (2, 3, 7, 16):
                for part, swept, lone in zip(("loss", "trajectory", "state"), trained(method, threads), alone):
                    with self.subTest(method=method, threads=threads, part=part):
                        self.assertEqual(swept, lone)

    def test_extended_layers_are_identical_on_any_number_of_threads(self) -> None:
        random = Random(9)

        def layer(inputs: int, outputs: int, activation: Activation) -> DenseGLE:
            return DenseGLE(self.BATCH, inputs, outputs,
                            [random.uniform(-.2, .2) for _ in range(inputs * outputs)], activation=activation,
                            tau_m=[random.uniform(.5, 2.) for _ in range(outputs)],
                            backward_weights=[random.uniform(-.2, .2) for _ in range(inputs * outputs)])

        def trained(threads: int, **learning: Any) -> tuple[float, Checkpoint]:
            random.seed(9)
            model = MultilayerGLE(layer(inputs, outputs, activation) for (inputs, outputs), activation
                                  in zip(zip(self.WIDTHS, self.WIDTHS[1:]), ("tanh", "logistic", "softmax")))
            loss = model.train(packed(1, (self.STEPS, self.BATCH, self.WIDTHS[0])),
                               packed(2, (self.STEPS, self.BATCH, self.WIDTHS[-1])),
                               threads=threads, eta_backward=.001, **learning, **OPTIONS)
            return loss, model.state_dict()

        # The second setting adds Phaseless Alignment Learning, whose noise must not depend on threads either.
        learning: dict[str, Any]
        for learning in ({}, dict(pal_noise=.05, pal_rate=.5)):
            alone = trained(1, **learning)
            for threads in (2, 5):
                with self.subTest(threads=threads, **learning):
                    self.assertEqual(trained(threads, **learning), alone)

    def test_thread_count_is_validated(self) -> None:
        model = network(7, 2, (3, 2))
        for threads in (0, -1):
            with self.assertRaises(ValueError):
                model.train(packed(1, (1, 2, 3)), packed(2, (1, 2, 2)), threads=threads, **OPTIONS)

    def test_a_population_whose_chunk_fits_half_the_shared_cache_takes_more_threads(self) -> None:
        """
        By default a population with more networks than the usual default of
        up to sixteen threads takes a thread for every available CPU, up to
        thirty-two and one per network, when its chunk fits in half the shared
        cache; it keeps the usual default when the chunk does not fit, where
        the system does not report the cache, and when it has no more networks
        than that. A count the caller gives always wins, and a population too
        checks it.
        """
        megabyte = 1 << 20
        for cpus, cache, chunk, networks, wanted in (
                (40, 10 * megabyte, megabyte, 64, 32), (40, 10 * megabyte, 6 * megabyte, 64, 16),
                (40, 0, megabyte, 64, 16), (8, 10 * megabyte, megabyte, 64, 8), (20, 10 * megabyte, 5 * megabyte, 64, 20),
                (40, 10 * megabyte, megabyte, 20, 20), (40, 10 * megabyte, megabyte, 16, 16),
                (40, 10 * megabyte, megabyte, 4, 16)):
            with mock.patch.object(_arguments, "_available_cpus", return_value=cpus), \
                    mock.patch.object(_arguments, "_shared_cache_bytes", return_value=cache):
                with self.subTest(cpus=cpus, cache=cache, chunk=chunk, networks=networks):
                    self.assertEqual(_arguments._population_thread_count(None, chunk, networks), wanted)
                    self.assertEqual(_arguments._population_thread_count(3, chunk, networks), 3)
        population = GLEPopulation([network(seed, 2, (3, 2)) for seed in range(2)], device="cpu")
        for threads in (0, -1):
            with self.assertRaises(ValueError):
                population.train(packed(1, (2, 1, 2, 3)), packed(2, (2, 1, 2, 2)), threads=threads, **OPTIONS)

    def test_cache_sizes_are_read_as_linux_writes_them(self) -> None:
        """Sizes in kilobytes or megabytes, as Linux writes them for each cache; the largest is the shared one."""
        with tempfile.TemporaryDirectory() as root:
            for name, size in (("index0", "32K"), ("index2", "256K"), ("index3", "35840K"), ("index4", "junk")):
                os.mkdir(os.path.join(root, name))
                with open(os.path.join(root, name, "size"), "w", encoding="ascii") as handle:
                    handle.write(size + "\n")
            self.assertEqual(_arguments._cache_bytes(os.path.join(root, "index3")), 35840 << 10)
            self.assertEqual(_arguments._cache_bytes(os.path.join(root, "index4")), 0)
            self.assertEqual(_arguments._cache_bytes(os.path.join(root, "missing")), 0)
            with mock.patch.object(_arguments, "_CACHE_DIRECTORIES", os.path.join(root, "index*")):
                self.assertEqual(_arguments._shared_cache_bytes(), 35840 << 10)
            with mock.patch.object(_arguments, "_CACHE_DIRECTORIES", os.path.join(root, "none*")):
                self.assertEqual(_arguments._shared_cache_bytes(), 0)

    def test_population_is_identical_on_any_number_of_threads(self) -> None:
        networks, batch, widths, steps = 9, 4, (3, 17, 5, 2), 6
        inputs = packed(3, (networks, steps, batch, widths[0]))
        targets = packed(4, (networks, steps, batch, widths[-1]))

        def trained(threads: int) -> tuple[list[tuple[float, ...]], list[list[list[float]]]]:
            members = [network(seed, batch, widths) for seed in range(networks)]
            population = GLEPopulation(members, device="cpu")
            losses = [population.train(inputs, targets, threads=threads, **OPTIONS) for _ in range(2)]
            return losses, [state(member) for member in members]

        alone = trained(1)
        apart = [network(seed, batch, widths) for seed in range(networks)]
        for _ in range(2):
            losses = tuple(member.train(chunk_of(inputs, position), chunk_of(targets, position), **OPTIONS)
                           for position, member in enumerate(apart))
        self.assertEqual(alone[0][-1], losses)
        self.assertEqual(alone[1], [state(member) for member in apart])
        for threads in (2, 4, 16):
            with self.subTest(threads=threads):
                self.assertEqual(trained(threads), alone)

    def test_population_pieces_draw_the_noise_and_carry_the_velocities_of_whole_chunks(self) -> None:
        # Workers step each network a few steps at a time; nine steps leave a short last piece.
        networks, batch, widths, steps = 7, 3, (4, 6, 5, 3), 9
        learning: dict[str, Any] = dict(OPTIONS, eta=.01, eta_backward=.001, pal_noise=.02, pal_rate=.1, momentum=.5)
        inputs = packed(5, (networks, steps, batch, widths[0]))
        targets = packed(6, (networks, steps, batch, widths[-1]))

        def learner(seed: int) -> MultilayerGLE:
            random = Random(seed)
            return MultilayerGLE(DenseGLE(batch, inputs, outputs,
                                          [random.uniform(-.3, .3) for _ in range(inputs * outputs)],
                                          activation="tanh", backward_weights=None if position == 0 else
                                          [random.uniform(-.3, .3) for _ in range(inputs * outputs)])
                                 for position, (inputs, outputs) in enumerate(zip(widths, widths[1:])))

        def trained(threads: int) -> tuple[list[tuple[float, ...]], list[Checkpoint]]:
            members = [learner(seed) for seed in range(networks)]
            population = GLEPopulation(members, device="cpu")
            losses = [population.train(inputs, targets, threads=threads, **learning) for _ in range(2)]
            return losses, [member.state_dict() for member in members]

        apart = [learner(seed) for seed in range(networks)]
        for _ in range(2):
            losses = tuple(member.train(chunk_of(inputs, position), chunk_of(targets, position), **learning)
                           for position, member in enumerate(apart))
        for threads in (1, 3, 16):
            with self.subTest(threads=threads):
                together = trained(threads)
                self.assertTrue(all(loss < 1. for loss in losses), losses)
                self.assertEqual(together[0][-1], losses)
                self.assertEqual(together[1], [member.state_dict() for member in apart])


if __name__ == "__main__":
    unittest.main()
