"""Hold a cue across a noisy delay with time constants kept as they start and with time constants that learn.

Each trial shows one of four cues for ten steps, then noise on every input for `--delay` steps, and the target
is the cue's class throughout. Neurons that forget within half a time unit cannot name the cue at the end of a
long delay; a network that learns its time constants slows the neurons it remembers with.
"""
import argparse
from random import Random
from statistics import mean, median

from elisa_latent_equilibrium import DenseGLE, MultilayerGLE

CLASSES, HIDDEN, BATCH, CUE, DT, NOISE = 4, 32, 32, 10, 0.1, 0.2


def trial(random, delay):
    """A batch of trials: each step's frames and targets, and each row's class."""
    classes = [random.randrange(CLASSES) for _ in range(BATCH)]
    cues = [[1.0 if column == label else 0.0 for column in range(CLASSES)] for label in classes]
    frames = [cues] * CUE + [[[random.gauss(0.0, NOISE) for _ in range(CLASSES)] for _ in classes]
                             for _ in range(delay)]
    return frames, [cues] * (CUE + delay), classes


def network(seed, learns, device):
    random = Random(seed)
    layers = []
    for inputs, outputs, activation in ((CLASSES, HIDDEN, "tanh"), (HIDDEN, CLASSES, "softmax")):
        weights = [[random.gauss(0.0, inputs ** -0.5) for _ in range(inputs)] for _ in range(outputs)]
        layers.append(DenseGLE(BATCH, inputs, outputs, weights, activation=activation,
                               tau_m=[random.uniform(0.3, 0.7) for _ in range(outputs)],
                               tau_r=[random.uniform(0.1, 0.3) for _ in range(outputs)],
                               learns_time_constants=learns))
    return MultilayerGLE(layers, device=device)


def accuracy(model, random, delay, batches=8):
    """The share of fresh trials whose largest output rate at the last step names the cue."""
    hits = 0
    for _ in range(batches):
        frames, targets, classes = trial(random, delay)
        model.reset_state()
        _, rates = model.train(frames, targets, dt=DT, tau_m=1.0, tau_r=1.0, eta=0.0, record_layer=-1)
        last = rates.tolist()[-1]
        hits += sum(max(range(CLASSES), key=row.__getitem__) == label for row, label in zip(last, classes))
    return hits / (batches * BATCH)


def run(seed, learns, delay, trials, device):
    """Trains one network and returns its accuracy and layers."""
    model = network(seed, learns, device)
    random = Random(seed + 1000)
    # Within a trial a time constant can change by about e^(eta_tau * steps) before the trial's loss shows
    # whether that helped, so the rate shrinks as the trials grow.
    eta_tau = 0.4 / (CUE + delay) if learns else 0.0
    for _ in range(trials):
        frames, targets, _ = trial(random, delay)
        model.reset_state()
        model.train(frames, targets, dt=DT, tau_m=1.0, tau_r=1.0, eta=0.1, eta_tau=eta_tau)
    return accuracy(model, Random(seed + 99), delay), model.layers


def main(device, delay=60, trials=400, seeds=range(3)):
    """Prints and returns the mean accuracy with time constants kept and learned, keyed by whether they learn."""
    results = {}
    print(f"Naming the cue after {delay} steps of noise, chance {1 / CLASSES:.2f}")
    for learns in (False, True):
        runs = [run(seed, learns, delay, trials, device) for seed in seeds]
        results[learns] = mean(score for score, _ in runs)
        scores = ", ".join(f"{score:.3f}" for score, _ in runs)
        slowest = "  ".join(f"layer {position} median tau_m {median(median(layers[position].tau_m) for _, layers in runs):.2f}"
                            for position in range(2))
        print(f"{'learned' if learns else 'kept':8s} mean={results[learns]:.3f}  seeds=[{scores}]  {slowest}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "metal", "cuda", "rocm"), default="cpu")
    parser.add_argument("--delay", type=int, default=60)
    parser.add_argument("--trials", type=int, default=400)
    args = parser.parse_args()
    if args.delay < 1 or args.trials < 1:
        parser.error("--delay and --trials must be positive")
    main(args.device, args.delay, args.trials)
