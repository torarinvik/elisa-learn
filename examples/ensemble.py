"""Train an ensemble of differently seeded networks together and average their votes."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

from elisa_learn import (GLEPopulation, accuracy, available_devices, final_rates, one_hot, present,
                                      split, standardize, two_moons)

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics


MEMBERS = 8
CLASSES = 2
BATCH_SIZE = 16
# Each batch of samples is held for this many steps, so the networks settle on it.
HOLD_STEPS = 10
DYNAMICS: Dynamics = {"dt": .2, "tau_m": .5, "tau_r": .5}


def averaged(rows_per_member: list[list[list[float]]]) -> list[list[float]]:
    """The members' rates for each sample, averaged over the members."""
    return [[sum(member[row][column] for member in rows_per_member) / len(rows_per_member)
             for column in range(len(rows_per_member[0][row]))]
            for row in range(len(rows_per_member[0]))]


def main(device: str) -> float:
    """Train, print each member's and the ensemble's held-out accuracy, and return the ensemble's."""
    samples, labels = two_moons(800, noise=.2, seed=3)
    train_samples, train_labels, test_samples, test_labels = split(samples, labels, .2, seed=1)
    # Validation picks the best epoch, so it holds out samples of its own and leaves the test set unseen.
    train_samples, train_labels, check_samples, check_labels = split(train_samples, train_labels, .2, seed=4)
    check_samples, test_samples = (standardize(part, train_samples) for part in (check_samples, test_samples))
    train_samples = standardize(train_samples)
    population = GLEPopulation.from_widths(MEMBERS, BATCH_SIZE, (2, 16, CLASSES), output_activation="softmax",
                                           seed=0, device=device)
    # Every member sees the same frames; the members differ only in their starting weights.
    inputs = [present(train_samples, BATCH_SIZE, 1)] * MEMBERS
    targets = [present(one_hot(train_labels, CLASSES), BATCH_SIZE, 1)] * MEMBERS
    validation = ([present(check_samples, BATCH_SIZE, 1)] * MEMBERS,
                  [present(one_hot(check_labels, CLASSES), BATCH_SIZE, 1)] * MEMBERS)
    history = population.fit(inputs, targets, epochs=8, eta=.1, shuffle=True, seed=2, repeat=HOLD_STEPS,
                             validation=validation, restore_best=True, **DYNAMICS)
    print(f"Best mean validation loss {sum(history.validation[history.best_epoch]) / MEMBERS:.4f} "
          f"after epoch {history.best_epoch + 1} on {device}")
    predicted = population.predict([present(test_samples, BATCH_SIZE, 1)] * MEMBERS, from_rest=True,
                                   repeat=HOLD_STEPS, **DYNAMICS)
    votes = [final_rates(rates, HOLD_STEPS, count=len(test_samples)) for rates in predicted]
    for position, rows in enumerate(votes):
        print(f"  member {position}: held-out accuracy {accuracy(rows, test_labels):.3f}")
    ensemble_accuracy = accuracy(averaged(votes), test_labels)
    print(f"Ensemble held-out accuracy {ensemble_accuracy:.3f}")
    if ensemble_accuracy < .8:
        raise RuntimeError("the ensemble did not learn to separate the moons")
    return ensemble_accuracy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "metal", "cuda", "rocm"), default=available_devices()[0])
    main(parser.parse_args().device)
