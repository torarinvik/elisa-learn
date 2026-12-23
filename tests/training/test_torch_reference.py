"""benchmarks/torch_reference.py trains as the library does, from the same weights and data.

It runs only where PyTorch is installed: PyTorch is a dependency of the benchmark
comparison, never of the library.
"""

from __future__ import annotations

from array import array
import importlib.util
import os
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING, Any
import sys
import unittest

from elisa_learn import DenseGLE, GLEPopulation, MultilayerGLE

if TYPE_CHECKING:
    import torch

    from benchmarks.torch_reference import TorchGLE
    from elisa_learn._types import Activation, Checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
HAS_TORCH = importlib.util.find_spec("torch") is not None
BATCH, WIDTHS, STEPS = 4, (5, 7, 3), 24
DYNAMICS: dict[str, Any] = dict(dt=.25, tau_m=2., tau_r=1., eta=.01)
OPTIMIZERS = {"plain": {}, "momentum": dict(momentum=.9), "nesterov": dict(momentum=.9, nesterov=True),
              "adam": dict(optimizer="adam", betas=(.8, .99), epsilon=1e-6),
              "decay": dict(momentum=.5, weight_decay=.1)}
# How far the library's FP32 arithmetic, summed in its own order, may drift from PyTorch's over the steps.
RELATIVE, ABSOLUTE = 1e-5, 1e-6


def network(seed: int, activation: Activation) -> MultilayerGLE:
    random = Random(seed)
    return MultilayerGLE(DenseGLE(BATCH, inputs, outputs, [random.uniform(-.5, .5) for _ in range(inputs * outputs)],
                                  bias=[random.uniform(-.1, .1) for _ in range(outputs)],
                                  activation=activation if position == 0 else "linear")
                         for position, (inputs, outputs) in enumerate(zip(WIDTHS, WIDTHS[1:])))


def chunk(seed: int, networks: int, width: int, scale: float) -> memoryview[float]:
    """Random FP32 frames of shape (networks, steps, batch, width)."""
    random = Random(seed)
    values = array("f", (random.uniform(-scale, scale) for _ in range(networks * STEPS * BATCH * width)))
    return memoryview(values.tobytes()).cast("f", (networks, STEPS, BATCH, width))


def frames(chunk_of_one: memoryview[float]) -> memoryview[float]:
    """The frames of a one-network chunk, of shape (steps, batch, width)."""
    return chunk_of_one.cast("B").cast("f", chunk_of_one.shape[1:])


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class TorchReferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        import torch
        from benchmarks import torch_reference
        self.torch, self.reference = torch, torch_reference
        self.device = {"cpu": "cpu", "metal": "mps"}.get(DEVICE, "cuda")
        available = {"cpu": True, "mps": torch.backends.mps.is_available(), "cuda": torch.cuda.is_available()}
        if not available[self.device]:
            self.skipTest(f"PyTorch has no {self.device} device here")

    def tensor(self, values: memoryview[float]) -> torch.Tensor:
        return self.torch.tensor(values.tolist(), dtype=self.torch.float32, device=self.device)

    def assert_close(self, actual: list[float], expected: list[float], label: object) -> None:
        self.assertEqual(len(actual), len(expected), label)
        for position, (x, y) in enumerate(zip(actual, expected)):
            self.assertLessEqual(abs(x - y), ABSOLUTE + RELATIVE * abs(y), (label, position, x, y))

    def assert_same_networks(self, library_checkpoints: list[Checkpoint], torch_network: TorchGLE) -> None:
        for index, checkpoint in enumerate(library_checkpoints):
            for position, (layer, (weights, bias)) in enumerate(zip(checkpoint["layers"],
                                                                    torch_network.weights(index))):
                self.assert_close(weights, layer["weights"], (index, position, "weights"))
                self.assert_close(bias, layer["bias"], (index, position, "bias"))

    def test_one_network_matches_the_library_for_every_optimizer(self) -> None:
        optimizer: dict[str, Any]
        for (name, optimizer), activation in zip(OPTIMIZERS.items(), ("linear", "tanh", "linear", "tanh", "relu")):
            with self.subTest(optimizer=name, activation=activation):
                library = network(11, activation)
                torch_network = self.reference.TorchGLE([library.state_dict()], device=self.device)
                library = MultilayerGLE.from_state_dict(library.state_dict(), device=DEVICE)
                inputs, targets = chunk(12, 1, WIDTHS[0], 1.), chunk(13, 1, WIDTHS[-1], .5)
                losses = [library.train(frames(inputs), frames(targets), **DYNAMICS, **optimizer) for _ in range(2)]
                settings = self.reference.Settings(**DYNAMICS, **optimizer)
                torch_losses = [torch_network.train(self.tensor(inputs), self.tensor(targets), settings).item()
                                for _ in range(2)]
                self.assert_close(torch_losses, losses, "loss")
                self.assert_same_networks([library.state_dict()], torch_network)

    def test_a_population_matches_the_library(self) -> None:
        networks = [network(seed, "tanh") for seed in (21, 22, 23)]
        torch_network = self.reference.TorchGLE([member.state_dict() for member in networks], device=self.device)
        population = GLEPopulation(networks, device=DEVICE)
        inputs, targets = chunk(24, 3, WIDTHS[0], 1.), chunk(25, 3, WIDTHS[-1], .5)
        options: dict[str, Any] = dict(DYNAMICS, **OPTIMIZERS["adam"])
        losses = population.train(inputs, targets, **options)
        torch_losses = torch_network.train(self.tensor(inputs), self.tensor(targets),
                                           self.reference.Settings(**options))
        self.assert_close(torch_losses.tolist(), list(losses), "loss")
        self.assert_same_networks(population.state_dicts(), torch_network)

    def test_a_cuda_graph_of_a_chunk_trains_as_the_steps_do(self) -> None:
        if self.device != "cuda":
            self.skipTest("CUDA graphs need a CUDA device")
        checkpoints = [network(seed, "tanh").state_dict() for seed in (31, 32)]
        stepped = self.reference.TorchGLE(checkpoints, device=self.device)
        graphed = self.reference.TorchGLE(checkpoints, device=self.device)
        inputs, targets = (self.tensor(chunk(seed, 2, width, scale))
                           for seed, width, scale in ((33, WIDTHS[0], 1.), (34, WIDTHS[-1], .5)))
        settings = self.reference.Settings(**DYNAMICS, **OPTIMIZERS["adam"])
        replay = graphed.graphed(inputs, targets, settings)
        # Memory freed after the capture is handed out again; the graph must own every buffer it reads.
        self.reference.TorchGLE(checkpoints, device=self.device)
        for _ in range(3):
            expected, graph_loss = stepped.train(inputs, targets, settings).tolist(), replay().tolist()
            self.assert_close(graph_loss, expected, "loss")
        for index in range(2):
            for (weights, bias), (wanted, wanted_bias) in zip(graphed.weights(index), stepped.weights(index)):
                self.assert_close(weights + bias, wanted + wanted_bias, (index, "parameters"))


if __name__ == "__main__":
    unittest.main()
