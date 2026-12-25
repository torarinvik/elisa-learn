# Get started with Elisa Learn

## Try the delayed-reward playground

Save the [recorded playground](assets/delayed-reward-playground.html) and
open it in a browser. On GitHub, choose **Download raw file**. Change the
number of waits or training trials, then show the comparison. The file
contains experiments recorded by Elisa Learn and works offline.
Choose **Save JSON** to get the settings and per-seed learning curves.

To train on your machine and try your own seed or trace decay, install
a prebuilt wheel that matches your CPython version and operating system.
For example, a wheel with `cp312` in the name needs CPython 3.12.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./elisa_learn-0.1.0-cp312-cp312-macosx_13_0_arm64.whl
elisa-learn playground
```

Replace the example wheel path with the file you downloaded. In
PowerShell, use `.venv\Scripts\Activate.ps1` to activate the environment.
Wheels contain the native CPU backend and need no Elisa compiler at
installation time. The playground listens only on your own computer.
Press Ctrl+C in the terminal to stop it.

Try zero waits first. Both learners get feedback while making the
choice and can learn from it. Then try three waits. An eligibility
trace keeps the earlier choice eligible for the later reward. The chart
shows the policy's probability of choosing the rewarding door, averaged
over five training seeds. It starts at 50%.

## Repeat an experiment from the command line

```sh
elisa-learn demo --delay 6 --episodes 40 --trace-decay 0.95 --seed 12 --json > trial.json
```

The JSON includes the backend and build fingerprint, experiment version,
adjustable settings, individual seeds and curves, and training time.
The recorded preview also exports settings and curves for the selected
prefix of the original run. Use the same wheel and command to reproduce
the curves. Runtime depends on the machine.

You can make the browser preview from your installed build with
`elisa-learn playground --export delayed-reward-playground.html`.
The export records all supported delay settings at trace decay 0.9
with five fixed seeds. It creates a new file.

## Connect your own environment

The [editable Python example](../examples/delayed_reward.py) uses the
same public APIs as the playground. Replace its toy observations and
rewards with your environment's outputs. For a continuing transition,
provide the next observation when you report the reward. For an episode
that has actually ended, report `terminated=True`.

| If you want to… | Use |
| --- | --- |
| Train against labels or fixed targets | [MultilayerGLE](../README.md#train-a-model) |
| Train a policy from discrete actions and rewards | [ActorCritic](delayed_rewards.md) |
| Train EVLE to predict the effects of executed actions | [SuccessorPredictor](predictive_learning.md) |
| Train a network from your own objectives | [SignalTrainer](signals.md) |
| Train a policy in many environments at once | [PolicyTrainer](rollouts.md) |
| Learn several possible results of an action | [OutcomeSuccessor](outcome_successors.md) |
| Search over predicted effects or gather information | [SuccessorPlanner](successor_planning.md) |
| Compare quality, memory, and compute with matched seeds | [Benchmarks](../benchmarks/README.md) |

## Train on data of your own

The [README](../README.md#train-a-model) shows how to build a network, train it and fit it.
This section describes the settings.

### Optimizers

`weight_decay=` on `run()`, `train()` and `fit()` shrinks every forward
weight toward zero: each step scales it by `1 - eta * weight_decay`
before adding its gradient, which is L2 regularisation. Biases and
backward weights do not decay. The default, 0, leaves training as it was.

`momentum=` on the same calls, from 0 up to but not including 1, gives
every forward weight and bias a velocity. Each step multiplies the velocity
by `momentum` and adds the batch's gradient, and the parameter moves along
the velocity instead of the gradient alone, so steps that keep pointing the
same way build up speed:

```python
history = network.fit(inputs, targets, epochs=20, eta=0.01, momentum=0.9,
                      dt=0.1, tau_m=0.4, tau_r=0.4)
```

The velocities start at zero the first time a call sets a momentum, stay
with the network from call to call and through `fit()`'s passes, and are
kept by `state_dict()`, `save()`, `copy()`, `with_batch()` and
`with_time_constants()`; each layer
holds them in `velocity`, its weights' first. Weight decay still scales the
weights directly, and backward and aligned weights learn without momentum.
A call without momentum moves the parameters along the gradient alone, and
leaves the velocities as they are for the next call with one. `nesterov=True`
with a momentum looks one step ahead, as Nesterov's method does: the parameter
moves along the new velocity times `momentum` plus the gradient.

`optimizer="adam"` on the same calls moves every forward weight and bias
by Adam instead. Its velocity becomes the average of its batch-mean
gradients, decaying by `betas[0]`, and its `second_moment` the average of
their squares, decaying by `betas[1]`. Each step moves the parameter by
`eta` times the first average over the root of the second, both corrected
for starting at zero, with `epsilon` added to the root. `betas` default to
`(0.9, 0.999)` and `epsilon` to `1e-8`, so a first step moves every
parameter by about `eta`:

```python
history = network.fit(inputs, targets, epochs=20, eta=0.001, optimizer="adam",
                      dt=0.1, tau_m=0.4, tau_r=0.4)
```

Weight decay stays apart from the gradient, as in AdamW. The network counts
its Adam steps for the corrections, and checkpoints keep the count, as
`adam_steps`, with both moments. `momentum=` and `nesterov=` belong to the
default `optimizer="sgd"`.

Velocities from momentum and Adam's averages mean different things. A network
that goes on by the other kind starts with empty ones, in every way of training
and on every device, and Adam counts its steps from zero again. Plain descent
uses neither: it leaves velocities as they are, and empties Adam's averages, except
in the lessons of a `SuccessorPredictor`, which leave both alone.

`eta_scale=` on `DenseGLE` multiplies the learning rate and the weight
decay of that layer's forward weights and bias, and `0` freezes them.
`network.set_eta_scale(layer, scale)` changes a scale between chunks, for
example to train a new output layer on frozen hidden layers and then
unfreeze them. Checkpoints keep every scale other than 1. The networks of
a population on a GPU share one layout, so they must share their scales.

### Fit

Each pass trains on chunks of `chunk_steps` frames and starts from rest
unless `reset_each_epoch=False`. `schedule` maps the pass number to that
pass's `eta`. `callback(epoch, loss)` runs after each pass and stops
training by returning `False`. A loss that stops being finite raises
`FloatingPointError`. `shuffle=True` trains every pass on the sequence in a
new order, `hold` frames at a time, so the frames `present` holds one batch
for stay together; the order of pass `epoch` comes from
`random.Random(seed + epoch)`, so a fit repeats. `verbose=True` prints each
pass's training loss and validation loss.

A large dataset held for many steps fills memory once every frame is
written out. With `repeat=n`, `fit`, `predict` and `evaluate` take one
frame per batch, from `present(samples, batch, 1)`, and hold each for `n`
steps, expanding one chunk at a time; the result is the same as passing
`present(samples, batch, n)`. `hold` then counts the frames given, and
`chunk_steps` the steps trained.

`step_decay(eta, factor, every)`, `exponential_decay(eta, factor)`,
`linear_decay(eta, epochs, floor=0.0)`, `cosine_decay(eta, epochs,
floor=0.0)`, `cosine_restarts(eta, period, floor=0.0, growth=1)`, which
starts each cycle again from `eta` and makes each one `growth` times longer,
and `warmup(schedule, epochs)` build common schedules. `reduce_on_plateau(eta, factor=0.5, patience=3)`
multiplies `eta` by `factor` once the loss has not improved for `patience`
passes; it hears the validation loss when `fit` has validation data, and
the training loss otherwise. Wrapping it in `warmup` preserves this feedback
from the first pass. Use a fresh adaptive schedule for each fit. The
schedules and long fits run in [the native library](library.md). An
installed package has it; in a checkout, run `make library` once.

`validation=(inputs, targets)` evaluates the network from rest after each
pass. `patience=` stops training once the validation loss has not improved
for that many passes, and `restore_best=True` ends with the weights and
state of the pass whose validation loss was lowest. With `min_delta=`, a
pass counts as an improvement only when it beats the best pass so far by
more than that much:

```python
history = network.fit(inputs, targets, epochs=100, eta=0.05,
                      schedule=cosine_decay(0.05, 100),
                      validation=(held_out_inputs, held_out_targets),
                      patience=5, restore_best=True,
                      dt=0.1, tau_m=0.4, tau_r=0.4)
print(history.validation, history.best_epoch)
```

`score=` takes a function that rates the network after each pass, higher
being better, such as its accuracy on held-out data. With a score,
`patience`, `restore_best` and the best pass follow the score instead of
the validation loss:

```python
def held_out_accuracy(network):
    # held_out_inputs = present(held_out_samples, batch, 20)
    rates = network.predict(held_out_inputs, from_rest=True, dt=0.1, tau_m=0.4, tau_r=0.4)
    return accuracy(final_rates(rates, 20, len(held_out_labels)), held_out_labels)

history = network.fit(inputs, targets, epochs=100, eta=0.05, score=held_out_accuracy,
                      patience=5, restore_best=True, dt=0.1, tau_m=0.4, tau_r=0.4)
print(history.scores, history.best_epoch)
```

The returned list holds the training losses; its `validation`, `scores`,
`best_epoch` and `seconds` attributes hold the validation losses, the
scores, the best pass and how long each pass took.
`checkpoint=path` saves the network after each pass, or with validation
data or a score after each pass that sets a new best. `resume=path` keeps
the whole fit after each pass: make the same call again after an
interruption, and it goes on from there and ends as if it had never
stopped. More `epochs` make it longer. Where the library cannot take a fit,
`resume` is refused before the first pass, with the reason.

A `HeldOutScore` is worked out in the native library, which is faster than a
function of your own. This one gives the same accuracy as the function above:

```python
score = HeldOutScore("accuracy", held_out_inputs, held_out_labels, hold=20)
history = network.fit(inputs, targets, epochs=100, eta=0.05, score=score,
                      patience=5, restore_best=True, dt=0.1, tau_m=0.4, tau_r=0.4)
```

`load_state_dict(checkpoint)` puts a checkpoint's parameters and state into
a network of the same shape on its own device, and `summary()` returns a
table of the layers and their parameter counts. `with_batch(batch)` returns
a network with the same parameters for batches of another size, starting
from rest; each row runs on its own, so a network trained on batches of 32
can predict one sample at a time with identical rates.
`with_time_constants(tau_m=..., tau_r=...)` returns a copy whose layers keep
other time constants. Each argument takes one entry per layer: `None` for a
layer that takes its constants from each call, or one constant per neuron.
A network trained at a coarse time step, with constants tied to that step,
can so run at a finer one;
[Block learning](block_learning.md#training-at-a-coarser-time-step)
describes how to train that way.

### Data and scores

A dataset of separate samples becomes frames with `present(samples,
batch, steps)`, which holds each batch of samples for `steps` steps; a
last, short batch is filled from the first samples again unless
`drop_last=True`. `final_rates(rates, steps, count)` reads each sample's
rates at the last step it was held, in the same order.
For data that changes over time, `sequence_batches(sequences, batch)`
turns equal-length sequences into one `(steps, batch, width)` buffer per
batch, each row carrying one sequence, and `mean_rates(rates)` averages each
row's rates over the steps for scoring.
`split(samples, labels, fraction, seed=0)` shuffles the samples and holds
out `fraction` of them, returning `(train_samples, train_labels,
held_samples, held_labels)`, and `folds(samples, labels, count, seed=0)`
returns `count` such splits that hold out every sample once, for
cross-validation. With `stratify=True` both hold out each class in
proportion, to within one sample, which keeps rare classes on both sides
of a split. `standardize(samples, reference)` shifts and
scales each feature by its mean and standard deviation over `reference`,
the samples themselves by default, and `unstandardize(samples,
reference)` undoes it, so a network trained on standardized targets can
report its predictions in the targets' own units. `rescale(samples,
reference, low=0.0, high=1.0)` maps each feature's range over
`reference` onto `low` to `high`. `two_moons(count, noise=0.1)` and
`spirals(count, classes=3)` return small `(samples, labels)` point sets
that no straight line separates, for trying a classifier.

All of these take and return Python's lists. A `SampleSet` stays in the library
instead, which suits larger sets and saves the lists: `SampleSet(samples, labels)`,
`SampleSet.read(path)` or `SampleSet.two_moons(1000)` makes one, and what it gives
goes straight to a network:

```python
from elisa_learn import MultilayerGLE, SampleScale, SampleSet, accuracy, final_rates

train, held = SampleSet.two_moons(1000).split(0.2, stratify=True)
scale = SampleScale.standard(train)        # found in the training samples alone
scale.apply(train)
scale.apply(held)
network = MultilayerGLE.from_widths(32, (2, 32, 2), seed=1)
settings = {"repeat": 20, "dt": 0.1, "tau_m": 0.4, "tau_r": 0.4}
network.fit(train.inputs(32, 1), train.targets(32, 1), epochs=10, eta=0.05, shuffle=True, **settings)
rates = network.predict(held.inputs(32, 1), **settings)
print(accuracy(final_rates(rates, 20, len(held)), held.classes.tolist()))
```

Labels are text there, and `names` lists them in the order of their numbers.
`fold(part, count)` holds out one part of several, `take(places)` picks samples,
and `numbered_as(other)` numbers the classes as another set does. `save` and
`load` keep a set or a scale in a file, which Elisa and C programs read too.
Seeds are whole numbers, and the library's own generator draws from them, so the
points and the splits differ from those of the functions above.

Your own data can come from a CSV file of numbers with one label column.
`read_csv(path, label_column=-1, label_type=str, header=False,
delimiter=",")` returns `(samples, labels)`: each row's other columns as a
sample of floats, and its label column passed through `label_type`, so
`int` reads class numbers and `float` regression targets.
`label_column=None` reads features only. `encode_labels(labels, classes=None)`
numbers text labels by their sorted classes and returns `(codes, classes)`;
pass the training set's classes to number a test set the same way:

```python
samples, names = read_csv("iris.csv", header=True)
labels, classes = encode_labels(names)
targets = present(one_hot(labels, len(classes)), batch=32, steps=1)
```

For classification, `one_hot(labels, classes)` builds target rows,
`predicted_labels(rates)` reads each row's class, and
`accuracy(rates, labels)`, `top_k_accuracy(rates, labels, k)` and
`cross_entropy(rates, labels)` score a `(batch, classes)` matrix of rates,
or the last step of what `predict()` returns. `confusion_matrix(rates, labels)` counts each label, by row,
against the class with the largest rate, by column, and
`class_scores(matrix)` reads each class's precision, recall, F1 score and
support from it. `balanced_accuracy(rates, labels)` averages each class's recall, so
a rare class counts as much as a common one, and `roc_auc(rates, labels)`
is the chance that a row of a class gets a higher rate in that class's
column than a row outside it: column 1 for two classes, and the mean over
the classes against the rest for more.

For real-valued targets, `mean_squared_error(predictions, targets)`,
`mean_absolute_error(predictions, targets)` and `r2_score(predictions,
targets)` compare every value. A `predict()` result meets a `(batch,
outputs)` target at its last step, and a target sequence of the same
shape frame by frame. `r2_score` averages each output's coefficient of
determination with equal weight.

## Build from source

In a checkout, build the CPU backend with a compatible
[Elisa Stage1 compiler](https://github.com/torarinvik/Elisa-compiler)
and CPython development headers.

```sh
make
PYTHONPATH=src python3 -m elisa_learn playground
```

You can also build a wheel for the active CPython interpreter with
`python -m pip wheel . --no-deps -w dist`. Set
`ELISAC=/path/to/elisac-stage1` on the build command if the compiler is
outside `PATH`. Build and import the extension using the same interpreter.
For example, use `make -B PYTHON=python3.14` to rebuild a checkout for
Python 3.14. On Windows, use an MSYS2 CLANGARM64 or CLANG64 shell for
`make`, and point `PYTHON` at Windows CPython.

| Device | Requirements | Build |
| --- | --- | --- |
| CPU | Elisa Stage1 with Python module support and CPython headers (`python3-dev` on Debian and Ubuntu) | `make` |
| Metal | Apple Silicon, macOS 13.3 or newer, Xcode tools, and an Elisa Stage1 with Metal support | `make metal` |
| CUDA | Linux, an NVIDIA GPU, cuBLAS, cuSOLVER, a C linker, and an Elisa Stage1 with PTX support | `make cuda` |
| ROCm | Linux, a ROCm-supported AMD GPU, HIP, hipBLAS, rocSOLVER, a C linker, and an Elisa Stage1 with HSACO support | `make rocm` |

See [backends](backends.md) for details. Set `CUDA_LIBRARIES` if cuBLAS
and cuSOLVER are outside `/usr/local/cuda/lib64`, and `ROCM_PATH` if ROCm
is outside `/opt/rocm`. `make ridge-cuda` builds the
[ridge panels for CUDA](estimation.md#optional-cuda-ridge-panels), which
`make cuda` leaves out. Use `make cross` with Zig to check cross-builds
for Linux x86-64 and ARM64.

The CUDA backend is tested on a GeForce RTX 4090 under Ubuntu 24.04. With
`ELISA_TEST_DEVICE=cuda`, `make ridge-cuda` built and a PyTorch that sees the
card, the whole test suite passes there. It skips 20 tests, for these reasons:

- 17 are about what only the Metal backend does: it shares compiled kernels
  between trainers, inverts wide factors on the CPU, lets the CPU read its
  block buffer, says whether its device runs the Gauss-Newton kernels and
  how much a kept copy holds, and splits work into thread groups, reads
  ahead and sweeps networks of small layers.
- 2 check what happens on a backend that has no spans, or that cannot keep
  their rates in half precision. CUDA does both, which other tests check.
- 1 needs the MNIST-1D data, which `ELISA_MNIST1D_DATA` names.

Build a GPU from the checkout, then run the original regression example
with the appropriate device. It trains a two-layer network, saves and
reloads a checkpoint, and reports held-out loss.

```sh
PYTHONPATH=src python3 -m examples.regression --device metal
```

`available_devices()` lists usable backends, starting with `"cpu"`
when built. A GPU backend name chooses its default device. Use a suffix
such as `device="cuda:1"` to select a specific GPU, and use
`device_count("cuda")` to see how many devices its driver lists.
