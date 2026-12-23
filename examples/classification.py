"""Classify points into three overlapping clusters, from raw samples to per-class scores."""

from __future__ import annotations

import argparse
from math import cos, pi, sin
from random import Random
from typing import TYPE_CHECKING

from elisa_learn import (DenseGLE, MultilayerGLE, accuracy, available_devices, class_scores,
                                      confusion_matrix, cosine_decay, final_rates, one_hot, present, split,
                                      standardize)

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics


CLASSES = 3
BATCH_SIZE = 16
# Each batch of samples is held for this many steps, so the network settles on it.
HOLD_STEPS = 10
DYNAMICS: Dynamics = {"dt": .2, "tau_m": .5, "tau_r": .5}


def clusters(count: int, seed: int) -> tuple[list[list[float]], list[int]]:
    """Points scattered around three centres on a circle, in raw units far from zero."""
    generator = Random(seed)
    samples, labels = [], []
    for _ in range(count):
        label = generator.randrange(CLASSES)
        angle = 2 * pi * label / CLASSES
        samples.append([40. + 25. * cos(angle) + generator.gauss(0., 17.),
                        -15. + 25. * sin(angle) + generator.gauss(0., 17.)])
        labels.append(label)
    return samples, labels


def main(device: str) -> float:
    """Train, score the held-out samples, print the scores and return the held-out accuracy."""
    samples, labels = clusters(600, seed=3)
    train_samples, train_labels, test_samples, test_labels = split(samples, labels, .25, seed=1)
    train_samples, test_samples = standardize(train_samples), standardize(test_samples, train_samples)
    network = MultilayerGLE([
        DenseGLE.initialized(BATCH_SIZE, 2, 16, activation="tanh", seed=0),
        DenseGLE.initialized(BATCH_SIZE, 16, CLASSES, activation="softmax", seed=1),
    ], device=device)
    epochs = 12
    # One frame per batch; repeat= holds each for HOLD_STEPS steps.
    history = network.fit(present(train_samples, BATCH_SIZE, 1),
                          present(one_hot(train_labels, CLASSES), BATCH_SIZE, 1),
                          epochs=epochs, eta=.1, schedule=cosine_decay(.1, epochs), shuffle=True,
                          seed=2, repeat=HOLD_STEPS, **DYNAMICS)
    rates = network.predict(present(test_samples, BATCH_SIZE, 1), from_rest=True, repeat=HOLD_STEPS, **DYNAMICS)
    predicted = final_rates(rates, HOLD_STEPS, count=len(test_samples))
    print(f"Training loss {history[0]:.4f} -> {history[-1]:.4f} over {epochs} epochs on {device}")
    held_out_accuracy = accuracy(predicted, test_labels)
    print(f"Held-out accuracy {held_out_accuracy:.3f}")
    for label, score in enumerate(class_scores(confusion_matrix(predicted, test_labels))):
        print(f"  class {label}: precision {score['precision']:.3f}, recall {score['recall']:.3f}, "
              f"F1 {score['f1']:.3f}, {score['support']} samples")
    if held_out_accuracy < .7:
        raise RuntimeError("the network did not learn to separate the clusters")
    return held_out_accuracy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "metal", "cuda", "rocm"), default=available_devices()[0])
    main(parser.parse_args().device)
