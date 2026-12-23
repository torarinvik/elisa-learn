"""Classify one-dimensional sequences that arrive one value per step.

The network sees a single input stream, so it must hold what it has seen
in neurons that lag behind their input. Hidden layers are
hyperbolic-tangent neurons in three groups, each with its own membrane
and prospective time constant: a neuron whose two constants are equal
follows its input at once, and one whose membrane is slower lags. The
output layer is a softmax trained on the class at every step. Errors
travel through the transposed forward weights, or with --learned-feedback
through backward weights that are learned alongside the forward ones.
With --blocks the network instead learns from exact credit over blocks of
that many steps, with Gauss-Newton steps at the rate --block-eta, on Metal.

By default the sequences are synthetic: ten fixed smooth shapes, each
sample a shifted, scaled and noisy copy. --data reads MNIST-1D instead,
from the pickle its authors publish, and needs NumPy to do so.
"""

from __future__ import annotations

import argparse
from math import cos, pi, sqrt
import pickle
from random import Random
from typing import TYPE_CHECKING, Any

from elisa_learn import DenseGLE, MultilayerGLE, accuracy, mean_rates, one_hot, sequence_batches

if TYPE_CHECKING:
    from argparse import ArgumentParser, Namespace
    from collections.abc import Iterator

    from elisa_learn._types import Device


CLASSES = 10
SHAPE_POINTS = 40


def synthetic_shapes(random: Random) -> list[list[float]]:
    """Ten smooth shapes, each a sum of a few random cosines."""
    waves = [[(random.uniform(-1., 1.), random.uniform(.5, 4.), random.uniform(0., 2. * pi)) for _ in range(4)]
             for _ in range(CLASSES)]
    return [[sum(height * cos(2. * pi * cycles * point / SHAPE_POINTS + phase) for height, cycles, phase in wave)
             for point in range(SHAPE_POINTS)] for wave in waves]


def synthetic_samples(random: Random, shapes: list[list[float]], count: int) -> tuple[list[list[float]], list[int]]:
    """Shifted, scaled, noisy copies of the shapes, with their classes."""
    samples, labels = [], []
    for _ in range(count):
        label = random.randrange(CLASSES)
        shift, scale = random.randrange(8), random.uniform(.8, 1.2)
        samples.append([scale * shapes[label][(point + shift) % SHAPE_POINTS] + random.gauss(0., .1)
                        for point in range(SHAPE_POINTS)])
        labels.append(label)
    return samples, labels


def stretched(sample: list[float], points: int) -> list[float]:
    """A sample resampled to `points` values by linear interpolation."""
    last = len(sample) - 1
    values = []
    for point in range(points):
        place = point * last / max(points - 1, 1)
        left = min(int(place), last - 1)
        values.append(sample[left] + (place - left) * (sample[left + 1] - sample[left]))
    return values


def normal_matrix(random: Random, rows: int, columns: int, scale: float = 1.) -> list[float]:
    """Xavier-normal weights, flat with `rows` rows."""
    deviation = scale * sqrt(2. / (rows + columns))
    return [random.gauss(0., deviation) for _ in range(rows * columns)]


def build(random: Random, batch: int, hidden: int, depth: int, dt: float, membrane_times: list[float],
          prospective_times: list[float], gain: float, learn_backward: bool, device: Device) -> MultilayerGLE:
    """One input, `depth` hidden layers of `hidden` neurons, ten softmax outputs."""
    layers = []
    widths = (1, *(hidden,) * depth, CLASSES)
    for position, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
        is_output = position == depth
        groups = len(membrane_times)
        # The output layer follows its drive at once. Each hidden layer splits evenly into the groups.
        tau_m = [dt] * outputs if is_output else [membrane_times[groups * neuron // outputs]
                                                   for neuron in range(outputs)]
        tau_r = [dt] * outputs if is_output else [prospective_times[groups * neuron // outputs]
                                                   for neuron in range(outputs)]
        backward = normal_matrix(random, inputs, outputs) if learn_backward else None
        layers.append(DenseGLE(batch, inputs, outputs, normal_matrix(random, outputs, inputs, gain),
                               activation="softmax" if is_output else "tanh",
                               tau_m=tau_m, tau_r=tau_r, backward_weights=backward))
    return MultilayerGLE(layers, device=device)


def batches(samples: list[list[float]], labels: list[int], batch: int,
            points: int) -> Iterator[tuple[memoryview[float], memoryview[float], list[int]]]:
    """Per batch: the inputs and one-hot targets as (steps, batch, width) buffers, and the labels."""
    for first in range(0, len(samples) - batch + 1, batch):
        chosen = labels[first:first + batch]
        inputs, = sequence_batches([stretched(sample, points) for sample in samples[first:first + batch]], batch)
        targets, = sequence_batches([[row] * points for row in one_hot(chosen, CLASSES)], batch)
        yield inputs, targets, chosen


def held_out_accuracy(model: MultilayerGLE, samples: list[list[float]], labels: list[int], batch: int, points: int,
                      settings: dict[str, Any]) -> float:
    """The share of samples whose strongest output, averaged over the whole sequence, is their class."""
    correct = total = 0
    for inputs, targets, chosen in batches(samples, labels, batch, points):
        model.reset_state()
        _, rates = model.train(inputs, targets, eta=0., record_layer=-1, **settings)
        correct += round(accuracy(mean_rates(rates), chosen) * len(chosen))
        total += len(chosen)
    return correct / total


class ArraysOnly(pickle.Unpickler):
    """Reads a pickle of NumPy arrays and refuses anything else it would have to import."""

    ALLOWED = {("numpy", "dtype"), ("numpy", "ndarray"), ("numpy.core.multiarray", "_reconstruct"),
               ("numpy._core.multiarray", "_reconstruct")}

    def find_class(self, module: str, name: str) -> object:
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"the data file asks for {module}.{name}, which is not array data")
        return super().find_class(module, name)


def load(path: str | None, random: Random, train_count: int,
         test_count: int) -> tuple[list[list[float]], list[int], list[list[float]], list[int]]:
    if path is None:
        shapes = synthetic_shapes(random)
        return (*synthetic_samples(random, shapes, train_count), *synthetic_samples(random, shapes, test_count))
    with open(path, "rb") as file:
        data = ArraysOnly(file).load()
    return ([list(map(float, row)) for row in data["x"]], [int(label) for label in data["y"]],
            [list(map(float, row)) for row in data["x_test"]], [int(label) for label in data["y_test"]])


def main(arguments: Namespace) -> float:
    random = Random(arguments.seed)
    samples, labels, held_out, held_out_labels = load(arguments.data, random, arguments.samples,
                                                      arguments.samples // 4)
    if min(len(samples), len(held_out)) < arguments.batch:
        raise ValueError("the training and held-out sets must each fill at least one batch")
    if len(arguments.tau_m) != len(arguments.tau_r):
        raise ValueError("--tau-m and --tau-r must name the same number of groups")
    model = build(random, arguments.batch, arguments.hidden, arguments.depth, arguments.dt, arguments.tau_m,
                  arguments.tau_r, arguments.gain, arguments.learned_feedback, arguments.device)
    settings: dict[str, Any] = dict(dt=arguments.dt, tau_m=arguments.dt, tau_r=arguments.dt, threads=arguments.threads)
    result = 0.
    for epoch in range(arguments.epochs):
        order = list(range(len(samples)))
        random.shuffle(order)
        # A cosine schedule takes the learning rate from its start to zero.
        share = .5 * (1. + cos(pi * epoch / arguments.epochs))
        losses = []
        for inputs, targets, _ in batches([samples[place] for place in order], [labels[place] for place in order],
                                          arguments.batch, arguments.points):
            model.reset_state()
            losses.append(train_batch(model, inputs, targets, share, arguments, settings))
        result = held_out_accuracy(model, held_out, held_out_labels, arguments.batch, arguments.points, settings)
        print(f"epoch {epoch + 1:3d}: loss {sum(losses) / len(losses):.5f}, held-out accuracy {result:.3f}",
              flush=True)
    return result


def train_batch(model: MultilayerGLE, inputs: memoryview[float], targets: memoryview[float], share: float,
                arguments: Namespace, settings: dict[str, Any]) -> float:
    """One batch: a step at every step of the sequence, or with --blocks one Gauss-Newton step per block."""
    if arguments.blocks:
        return model.train_blocks(inputs, targets, block=arguments.blocks, eta=arguments.block_eta * share,
                                  optimizer="gauss_newton", damping=arguments.damping, boundary="zero",
                                  dt=settings["dt"],
                                  tau_m=settings["tau_m"], tau_r=settings["tau_r"])
    return model.train(inputs, targets, eta=arguments.eta * share,
                       eta_backward=arguments.eta_backward * share if arguments.learned_feedback else 0., **settings)


def parser() -> ArgumentParser:
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("--data", help="an MNIST-1D pickle with x, y, x_test and y_test; synthetic shapes without it")
    options.add_argument("--samples", type=int, default=2000, help="synthetic training samples")
    options.add_argument("--epochs", type=int, default=12)
    options.add_argument("--batch", type=int, default=100)
    options.add_argument("--points", type=int, default=360, help="steps each sample is stretched over")
    options.add_argument("--hidden", type=int, default=53)
    options.add_argument("--depth", type=int, default=6)
    options.add_argument("--dt", type=float, default=.05)
    options.add_argument("--tau-m", type=float, nargs="+", default=[1.2, 1.2, .6],
                         help="the membrane time constant of each group of hidden neurons")
    options.add_argument("--tau-r", type=float, nargs="+", default=[1.2, .2, .2],
                         help="the prospective time constant of each group of hidden neurons")
    options.add_argument("--gain", type=float, default=1.,
                         help="how far the starting weights are scaled beyond Xavier's")
    options.add_argument("--eta", type=float, default=.0005)
    options.add_argument("--eta-backward", type=float, default=1e-5)
    options.add_argument("--learned-feedback", action="store_true",
                         help="send errors through learned backward weights instead of the transposed forward ones")
    options.add_argument("--blocks", type=int,
                         help="learn from exact credit over blocks of this many steps, on Metal")
    options.add_argument("--block-eta", type=float, default=3.,
                         help="the rate of the Gauss-Newton steps --blocks takes")
    options.add_argument("--damping", type=float, default=.1,
                         help="the damping of those steps, relative to the mean curvature")
    options.add_argument("--device", default="cpu", choices=("cpu", "metal", "cuda", "rocm"))
    options.add_argument("--threads", type=int)
    options.add_argument("--seed", type=int, default=7)
    return options


if __name__ == "__main__":
    main(parser().parse_args())
