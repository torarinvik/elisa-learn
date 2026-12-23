"""The network block learning trains, written in PyTorch and trained by backpropagation through time.

Block learning over a whole sequence gives each weight the exact gradient of
the sequence's loss (docs/block_learning.md). This file computes the same
gradient with PyTorch's automatic differentiation, written the way a careful
PyTorch user would write it for speed, so the library can be timed against
backpropagation on equal terms:

- each layer's weighted inputs at every step of every sample are one matrix
  product over all (step, sample) rows;
- each neuron's membrane follows its weighted inputs by a first-order linear
  recurrence, evaluated without a loop over the steps: the steps are cut into
  chunks, and both the sums within a chunk and the carries between chunks are
  matrix products with powers of the neuron's decay.

The loss is the cross-entropy of the output layer's softmax summed over every
step and sample, whose gradient with respect to the output potentials is the
distance to the target that the library's output layer is shown.

PyTorch is needed only by the benchmarks; the library never imports it.
"""

from __future__ import annotations

from math import isqrt
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as functional

if TYPE_CHECKING:
    from elisa_learn._types import Checkpoint, Device


class LeakySums:
    """sum[t] = decay * sum[t - 1] + drive[t], from sum[-1] = 0, for every neuron of a layer at once.

    `decay` holds one factor per neuron, each in [0, 1). The powers of each
    decay over a chunk and over the chunks are computed once and reused.
    """

    def __init__(self, decay: torch.Tensor, steps: int) -> None:
        self.steps = steps
        self.chunk = max(1, isqrt(steps))
        self.chunks = -(-steps // self.chunk)
        within = torch.arange(self.chunk, device=decay.device)
        across = torch.arange(self.chunks, device=decay.device)
        # powers[n, i, j] = decay[n] ** (i - j) for j <= i within a chunk, else 0.
        self.powers = self._lower_powers(decay, within[:, None] - within[None, :])
        # Each chunk's sum enters chunk k + 1 + m decayed by decay ** (chunk * m).
        self.carries = self._lower_powers(decay ** self.chunk, across[:, None] - across[None, :] - 1)
        # A carry entering a chunk reaches its step i decayed by decay ** (i + 1).
        self.rise = decay[None, :] ** (within[:, None] + 1).to(decay.dtype)

    @staticmethod
    def _lower_powers(decay: torch.Tensor, exponents: torch.Tensor) -> torch.Tensor:
        """decay[n] ** exponents[i, j] where the exponent is not negative, else 0, with shape (n, i, j)."""
        powers = decay[:, None, None] ** exponents.clamp(min=0).to(decay.dtype)[None]
        return torch.where(exponents[None] >= 0, powers, torch.zeros((), dtype=decay.dtype, device=decay.device))

    def __call__(self, drive: torch.Tensor) -> torch.Tensor:
        steps, batch, width = drive.shape
        padded = functional.pad(drive, (0, 0, 0, 0, 0, self.chunks * self.chunk - steps))
        blocks = padded.view(self.chunks, self.chunk, batch, width)
        local = torch.einsum("nij,kjbn->kibn", self.powers, blocks)
        entering = torch.einsum("nkm,mbn->kbn", self.carries, local[:, -1])
        sums = local + entering[:, None] * self.rise[None, :, None, :]
        return sums.reshape(self.chunks * self.chunk, batch, width)[:steps]


class ProspectiveNetwork(torch.nn.Module):
    """Dense prospective layers built from a MultilayerGLE checkpoint, a softmax output layer last.

    A layer's weighted input s, membrane u, prospective potential p and rate r
    at step t follow the library's graph: s = W r_below + b,
    p = (1 - rho) u + rho s, r = phi(p), and u moves on to a u + d s, with
    rho = tau_r / tau_m, d = dt / tau_m and a = 1 - d per neuron.
    """

    def __init__(self, checkpoint: Checkpoint, *, dt: float, steps: int, device: Device) -> None:
        super().__init__()
        self.weights, self.biases = torch.nn.ParameterList(), torch.nn.ParameterList()
        self.activations, self.lookahead, self.leak, self.sums = [], [], [], []
        for layer in checkpoint["layers"]:
            shape = (layer["outputs"], layer["inputs"])
            self.weights.append(torch.nn.Parameter(torch.tensor(layer["weights"], device=device).view(shape)))
            self.biases.append(torch.nn.Parameter(torch.tensor(layer["bias"], device=device)))
            # The constants are worked out in double precision on the host, since not every device's PyTorch has
            # double precision, and only their single-precision values go to the device.
            membrane = torch.tensor(layer["tau_m"], dtype=torch.float64)
            leak = dt / membrane
            self.activations.append(layer.get("activation", "linear"))
            self.lookahead.append((torch.tensor(layer["tau_r"], dtype=torch.float64) / membrane).float().to(device))
            self.leak.append(leak.float().to(device))
            self.sums.append(LeakySums((1.0 - leak).float().to(device), steps))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """The output layer's prospective potentials at every step, shape (steps, batch, classes)."""
        rates = inputs
        for place, weights in enumerate(self.weights):
            drive = functional.linear(rates, weights, self.biases[place])
            # The recurrence runs in single precision whatever precision the products ran in.
            with torch.autocast(drive.device.type, enabled=False):
                drive = drive.float()
                sums = self.sums[place](drive)
                membrane = self.leak[place] * functional.pad(sums[:-1], (0, 0, 0, 0, 1, 0))
                potentials = (1.0 - self.lookahead[place]) * membrane + self.lookahead[place] * drive
            if place + 1 == len(self.weights):
                return potentials
            rates = _RATES[self.activations[place]](potentials)
        raise ValueError("a network needs at least one layer")

    def loss(self, inputs: torch.Tensor, labels: torch.Tensor, reduction: str = "sum") -> torch.Tensor:
        """The softmax cross-entropy over every step and sample, summed or, with `reduction="mean"`, averaged.
        `labels` has shape (batch,)."""
        potentials = self(inputs)
        steps, batch, classes = potentials.shape
        repeated = labels.expand(steps, batch).reshape(-1)
        return functional.cross_entropy(potentials.float().reshape(-1, classes), repeated, reduction=reduction)


_RATES = {"linear": lambda potentials: potentials, "tanh": torch.tanh, "logistic": torch.sigmoid,
          "relu": torch.relu}
