"""The library's block learning against `MultilayerGLE.train_blocks`: bit for bit on a GPU, within rounding on the CPU."""

from __future__ import annotations

import os
import tempfile
import unittest
from array import array
from collections.abc import Sequence
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING, Any

from elisa_learn import GLEPopulation, MultilayerGLE, available_devices, device_count
from elisa_learn.networks import (
    BlockLearner,
    Cancellation,
    DenseNetwork,
    DensePopulation,
    FitStopped,
    NetworkError,
)

if TYPE_CHECKING:
    from elisa_learn._types import Activation, Dynamics
    from elisa_learn.networks._dense_network import NetworkArrays

SHAPE, CANCELLED, STORAGE, FORMAT, SETTING, DIVERGED, DEVICE = 1, 5, 6, 7, 11, 12, 21
TIMING: Dynamics = {"dt": 0.1, "tau_m": 0.4, "tau_r": 0.3}
WIDTHS, BATCH, STEPS = (5, 7, 3), 3, 23
ACTIVATIONS: tuple[Activation, ...] = ("tanh", "logistic")
WHITENED = {"whiten": 0.5, "whiten_cut": 0.25, "whiten_band": 0.15}
CURVED = {"damping": 0.3, "curvature_decay": 0.9, "probe_every": 2, "probe_seed": 5}
# The settings of a learner, the learning rate, the network's optimizer, and what its rule adds.
CASES: tuple[tuple[dict[str, Any], float, str, dict[str, Any]], ...] = (
    ({"boundary": "zero"}, 0.02, "sgd", {}),
    ({"boundary": "calibrated"}, 0.02, "sgd", {"weight_decay": 0.01}),
    ({"boundary": "calibrated", **WHITENED}, 0.002, "momentum", {"momentum": 0.8, "nesterov": True}),
    ({"boundary": "zero", "whiten": 1.0}, 0.003, "adam", {"momentum": 0.8, "second_decay": 0.99}),
    ({"boundary": "calibrated", "curvature": "gauss_newton", **CURVED}, 1.0, "sgd", {}),
    ({"boundary": "calibrated", "curvature": "gauss_newton", "trust": True, "curvature_block": 3, **CURVED}, 1.0, "sgd", {}),
    ({"boundary": "zero", "curvature": "empirical_fisher", "invert_every": 2, "step_bound": 0.02, **CURVED}, 1.0, "sgd", {}),
    ({"boundary": "zero", "curvature": "gauss_newton", "damping_floor": 1e-4, "trust": True, **CURVED}, 1.0, "sgd", {}),
)


# The GPU that networks train on here: the one asked for, which must then work, or any that is found.
_ASKED = os.environ.get("ELISA_TEST_DEVICE", "cpu")
GPU = _ASKED if _ASKED != "cpu" else next((device for device in available_devices() if device != "cpu"), "")
NO_GPU = "needs a GPU, and the Metal, CUDA or ROCm backend built for it"


def frames(seed: int, count: int) -> array[float]:
    draw = Random(seed)
    return array("f", (draw.uniform(-1, 1) for _ in range(count)))


def shaped(values: array[float], *shape: int) -> memoryview[float]:
    return memoryview(values).cast("B").cast("f", shape)


def referred(settings: dict[str, Any], optimizer: str, rule: dict[str, Any]) -> dict[str, Any]:
    """What `MultilayerGLE.train_blocks` calls the same settings."""
    options: dict[str, Any] = {**settings, **rule, **TIMING}
    curvature, second = options.pop("curvature", None), options.pop("second_decay", None)
    options["optimizer"] = curvature or ("adam" if optimizer == "adam" else "sgd")
    if second is not None:
        options["betas"] = (options.pop("momentum"), second)
    return options


def lessons(seed: int, networks: int = 1, steps: int = STEPS) -> tuple[array, array]:
    return frames(seed, networks * steps * BATCH * WIDTHS[0]), frames(seed + 1, networks * steps * BATCH * WIDTHS[-1])


def learned(network: NetworkArrays[Any]) -> bytes:
    return bytes(memoryview(network._cells).cast("B"))


class BlockLearnerTests(unittest.TestCase):
    def assert_close(self, ours: Sequence[float], theirs: Sequence[float], scale: float) -> None:
        self.assertEqual(len(ours), len(theirs))
        self.assertLess(max(abs(a - b) for a, b in zip(ours, theirs)), scale)

    @unittest.skipUnless(GPU, NO_GPU)
    def test_a_network_learns_as_multilayer_gle_does(self) -> None:
        inputs, targets = lessons(1)
        rule: dict[str, Any]
        settings: dict[str, Any]
        for number, (settings, eta, optimizer, rule) in enumerate(CASES):
            reference = MultilayerGLE.from_widths(BATCH, WIDTHS, activation=ACTIVATIONS[0], output_activation=ACTIVATIONS[1],
                                                  seed=number, device=GPU)
            expected = [reference.train_blocks(shaped(inputs, STEPS, BATCH, WIDTHS[0]), shaped(targets, STEPS, BATCH, WIDTHS[-1]),
                                               block=6, eta=eta, **referred(settings, optimizer, rule)) for _ in range(4)]
            layers = reference.state_dict()["layers"]
            for device in (GPU, "cpu"):
                with self.subTest(case=number, device=device):
                    network = DenseNetwork(BATCH, WIDTHS, ACTIVATIONS, seed=number, optimizer=optimizer)
                    learner = BlockLearner(network, block=6, device=device, **settings)
                    losses = learner.train(inputs, targets, rates=[eta] * 4, **TIMING, **rule).losses
                    for place, layer in enumerate(layers):
                        for part in ("weights", "bias"):
                            if device == GPU:
                                self.assertEqual(list(network.part(place, part)), list(layer[part]))
                            else:
                                self.assert_close(network.part(place, part), layer[part], 1e-4)
                    self.assert_close(losses, expected, 1e-12 if device == GPU else 1e-5)

    @unittest.skipUnless(GPU, NO_GPU)
    def test_every_matrix_precision_learns_as_multilayer_gle_does(self) -> None:
        """Blocks of 64 steps may run as spans, whose products and whose curvature's read halves."""
        inputs, targets = lessons(3, steps=128)
        curved: dict[str, Any] = {"boundary": "zero", "curvature": "gauss_newton", **CURVED}
        for precision in ("single", "half", "plain_half"):
            with self.subTest(precision=precision):
                reference = MultilayerGLE.from_widths(BATCH, WIDTHS, activation=ACTIVATIONS[0], output_activation=ACTIVATIONS[1],
                                                      seed=4, device=GPU)
                loss = reference.train_blocks(shaped(inputs, 128, BATCH, WIDTHS[0]), shaped(targets, 128, BATCH, WIDTHS[-1]),
                                              block=64, eta=1.0, matrix_precision=precision, **referred(curved, "sgd", {}))
                network = DenseNetwork(BATCH, WIDTHS, ACTIVATIONS, seed=4)
                learner = BlockLearner(network, block=64, device=GPU, matrix_precision=precision, **curved)
                self.assert_close(learner.train(inputs, targets, rates=[1.0], **TIMING).losses, [loss], 1e-12)
                for place, layer in enumerate(reference.state_dict()["layers"]):
                    self.assertEqual(list(network.part(place, "weights")), list(layer["weights"]))

    @unittest.skipUnless(GPU, NO_GPU)
    def test_a_device_is_chosen_by_its_number(self) -> None:
        inputs, targets = lessons(5)
        kind = GPU.partition(":")[0]
        ends = []
        for device in (kind, f"{kind}:0"):
            network = DenseNetwork(BATCH, WIDTHS, ACTIVATIONS, seed=6)
            BlockLearner(network, block=6, device=device).train(inputs, targets, rates=[0.1], **TIMING)
            ends.append(learned(network))
        if device_count(kind) == 1:
            self.assertEqual(*ends)
        with self.assertRaisesRegex(NetworkError, "no device of that number") as raised:
            BlockLearner(network, block=6, device=f"{kind}:{device_count(kind)}")
        self.assertEqual(raised.exception.status, DEVICE)

    @unittest.skipUnless(GPU, NO_GPU)
    def test_a_population_learns_as_gle_population_does(self) -> None:
        inputs, targets = lessons(3, networks=3)
        rule: dict[str, Any]
        settings: dict[str, Any]
        for number, (settings, eta, optimizer, rule) in enumerate(CASES):
            reference = GLEPopulation.from_widths(3, BATCH, WIDTHS, activation=ACTIVATIONS[0], output_activation=ACTIVATIONS[1],
                                                  seed=number, device=GPU)
            expected = [reference.train_blocks(shaped(inputs, 3, STEPS, BATCH, WIDTHS[0]),
                                               shaped(targets, 3, STEPS, BATCH, WIDTHS[-1]), block=6, eta=eta,
                                               **referred(settings, optimizer, rule)) for _ in range(3)]
            for device, tolerance in ((GPU, 1e-12), ("cpu", 1e-5)):
                with self.subTest(case=number, device=device):
                    population = DensePopulation(3, BATCH, WIDTHS, ACTIVATIONS, seed=number, optimizer=optimizer)
                    learner = BlockLearner(population, block=6, device=device, **settings)
                    losses = learner.train(inputs, targets, rates=[eta] * 3, **TIMING, **rule).losses
                    for ours, theirs in zip(losses, expected):
                        self.assert_close(ours, theirs, tolerance)

    @unittest.skipUnless(GPU, NO_GPU)
    def test_sequences_learn_as_train_sequences_does(self) -> None:
        inputs, targets = lessons(5, steps=30)
        rule: dict[str, Any]
        settings: dict[str, Any]
        for number, (settings, eta, optimizer, rule) in enumerate(CASES):
            if settings["boundary"] != "zero" or settings.get("trust"):
                continue
            reference = MultilayerGLE.from_widths(BATCH, WIDTHS, activation=ACTIVATIONS[0], output_activation=ACTIVATIONS[1],
                                                  seed=number, device=GPU)
            options = referred(settings, optimizer, rule)
            del options["boundary"]
            for _ in range(3):
                reference.train_sequences(shaped(inputs, 5, 6, BATCH, WIDTHS[0]), shaped(targets, 5, 6, BATCH, WIDTHS[-1]),
                                          eta=eta, **options)
            layers = reference.state_dict()["layers"]
            for device, tolerance in ((GPU, 1e-9), ("cpu", 1e-4)):
                with self.subTest(case=number, device=device):
                    network = DenseNetwork(BATCH, WIDTHS, ACTIVATIONS, seed=number, optimizer=optimizer)
                    learner = BlockLearner(network, block=6, sequence=6, device=device, **settings)
                    learner.train(inputs, targets, rates=[eta] * 3, **TIMING, **rule)
                    for place, layer in enumerate(layers):
                        self.assert_close(network.part(place, "weights"), layer["weights"], tolerance)

    def test_calls_and_checkpoints_split_a_training_anywhere(self) -> None:
        self.assert_splits_anywhere("cpu")

    @unittest.skipUnless(GPU, NO_GPU)
    def test_calls_and_checkpoints_split_a_training_anywhere_on_a_gpu(self) -> None:
        self.assert_splits_anywhere(GPU)

    def assert_splits_anywhere(self, device: str) -> None:
        inputs, targets = lessons(7, networks=2)
        with tempfile.TemporaryDirectory() as folder:
            rule: dict[str, Any]
            settings: dict[str, Any]
            for number, (settings, eta, optimizer, rule) in enumerate(CASES):
                with self.subTest(case=number):
                    whole, half, resumed = (
                        BlockLearner(DensePopulation(2, BATCH, WIDTHS, ACTIVATIONS, seed=seed, optimizer=optimizer),
                                     block=6, device=device, **settings) for seed in (number, number, 99))
                    path = Path(folder) / "learner"
                    whole.train(inputs, targets, rates=[eta] * 4, **TIMING, **rule)
                    half.train(inputs, targets, rates=[eta] * 1, **TIMING, **rule)
                    half.save(path)
                    resumed.load(path)
                    resumed.train(inputs, targets, rates=[eta] * 3, **TIMING, **rule)
                    self.assertEqual(learned(whole.network), learned(resumed.network))
                    self.assertEqual((whole._kept, whole._progress), (resumed._kept, resumed._progress))

    def test_layers_may_have_time_constants_of_their_own(self) -> None:
        inputs, targets = lessons(9)
        plain, own = (DenseNetwork(BATCH, WIDTHS, ACTIVATIONS, extras=extras) for extras in (None, [("tau_m", "tau_r")] * 2))
        for layer in range(2):
            for name in ("tau_m", "tau_r"):
                part = own.part(layer, name)
                part[:] = array("f", [TIMING[name]]) * len(part)
        losses = [BlockLearner(network, block=6).train(inputs, targets, rates=[0.02] * 3, **TIMING).losses for network in (plain, own)]
        self.assertEqual(losses[0], losses[1])

    def test_refusals(self) -> None:
        inputs, targets = lessons(11)
        network = DenseNetwork(BATCH, WIDTHS, ACTIVATIONS)
        settings: dict[str, Any]
        for settings in ({"block": 0}, {"block": 4, "damping": -1.0, "curvature": "gauss_newton"}, {"block": 4, "forgetting": 1.5}):
            with self.subTest(settings=settings), self.assertRaises(NetworkError):
                BlockLearner(network, **settings)
        for settings in ({"block": -1}, {"block": 4, "boundary": "open"}, {"block": 4, "curvature": "exact"}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                BlockLearner(network, **settings)
        with self.assertRaises(NetworkError):
            BlockLearner(DenseNetwork(BATCH, WIDTHS, ACTIVATIONS, optimizer="adam"), block=4, curvature="gauss_newton")
        with self.assertRaises(NetworkError) as raised:
            BlockLearner(network, block=4, device="abacus")
        self.assertEqual(raised.exception.status, DEVICE)
        learner = BlockLearner(network, block=4)
        with self.assertRaises(NetworkError) as raised:
            learner.train(inputs, targets[1:], rates=[0.1], **TIMING)
        self.assertEqual(raised.exception.status, SHAPE)
        with self.assertRaises(NetworkError) as raised:
            learner.train(inputs, targets, rates=[float("nan")], **TIMING)
        self.assertEqual(raised.exception.status, SETTING)
        with self.assertRaises(FitStopped) as stopped:
            BlockLearner(DenseNetwork(BATCH, WIDTHS, ("linear", "linear")), block=4).train(inputs, targets, rates=[1e12] * 9, **TIMING)
        self.assertEqual(stopped.exception.status, DIVERGED)
        cancelled = Cancellation()
        cancelled.set()
        with self.assertRaises(FitStopped) as stopped:
            BlockLearner(DenseNetwork(BATCH, WIDTHS, ACTIVATIONS), block=4).train(inputs, targets, rates=[0.1], cancelled=cancelled, **TIMING)
        self.assertEqual(stopped.exception.status, CANCELLED)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "learner"
            with self.assertRaises(NetworkError) as raised:
                learner.load(path)
            self.assertEqual(raised.exception.status, STORAGE)
            learner.save(path)
            path.write_bytes(path.read_bytes()[:-9] + bytes(9))
            with self.assertRaises(NetworkError) as raised:
                learner.load(path)
            self.assertEqual(raised.exception.status, FORMAT)


if __name__ == "__main__":
    unittest.main()
