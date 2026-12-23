# Elisa Learn

<img align="right" src="docs/assets/logo.png" alt="The Elisa Learn logo" width="164">

**Learning beyond backpropagation.**

Train, predict, and plan with latent-equilibrium networks from Python.
Run on CPU or use a Metal, CUDA, or ROCm GPU.

[Try the recorded playground](docs/assets/delayed-reward-playground.html) · [Install and run a live experiment](docs/quickstart.md)

## Get started

Install the `elisa-learn` distribution and import it as `elisa_learn`.
When updating older code, change the package name in imports and
`python -m` commands. The `elisa-learn` command stays the same.

**Can a reward teach a choice made several steps earlier?** Try two
learners on the same task. Change the delay and watch how an eligibility
trace changes what the learner remembers about its choice.

The recorded playground opens offline in a browser. After installing
Elisa Learn, launch the live version to train on your own machine.

```sh
elisa-learn playground
```

For a result you can reuse in a script, run
`elisa-learn demo --delay 6 --json`. The [quickstart](docs/quickstart.md)
covers installing a prebuilt CPU wheel and running from a checkout.

| What do you want to do? | Start here |
| --- | --- |
| Fit a model to observations and targets | [Train a model](#train-a-model) |
| Teach a network from objectives of your own | [Signals](docs/signals.md) |
| Teach a policy with rewards | [Delayed rewards](docs/delayed_rewards.md) |
| Teach a policy in many environments at once | [Rollouts](docs/rollouts.md) |
| Act for thousands of turns without Python | [Many turns in one call](docs/environments.md) |
| Learn what actions change | [Predictive learning](docs/predictive_learning.md) |
| Learn how a whole world works, and plan in it | [World models](docs/world_models.md) |
| Learn and plan around uncertain outcomes | [Outcome successors](docs/outcome_successors.md) |
| Plan with learned effects | [Successor planning](docs/successor_planning.md) |
| Follow what cannot be seen, and know how sure you are | [Estimation](docs/estimation.md) |
| Decide what is worth trying | [Exploration](docs/exploration.md) |
| Divide work among several networks | [Experts](docs/experts.md) |
| Keep what was learned while learning on | [Plasticity](docs/plasticity.md) |
| Call it from C, or train without Python | [The native library](docs/library.md) |
| Use a GPU or build from source | [Installation and backends](docs/quickstart.md#build-from-source) |

Elisa Learn supports the latent-equilibrium family, phaseless alignment
learning, and feedback alignment. Train against targets or supply your
own error signals, record layer rates, and resume training from a
checkpoint on any supported device. [Supported methods](#supported-methods)

## Train a model

```python
from elisa_learn import DenseGLE, MultilayerGLE

network = MultilayerGLE([
    DenseGLE(batch=1, inputs=2, outputs=2, weights=[[1, 0], [0, 1]]),
    DenseGLE(batch=1, inputs=2, outputs=1, weights=[[0.1, -0.1]]),
], device="cpu")

inputs = [[[1.0, 2.0]], [[-1.0, 1.0]]]
targets = [[[0.5]], [[-0.5]]]
settings = dict(dt=1.0, tau_m=1.0, tau_r=1.0, eta=0.05)

loss, rates = network.train(inputs, targets, record_layer=-1, **settings)
print(loss, rates.tolist())
```

Layers share a batch size. Each layer's output width matches the next
layer's input width. Weights have shape `(outputs, inputs)`. A chunk has
shape `(steps, batch, width)`, with the first layer's input width for
inputs and the final layer's output width for targets. Pass nested lists
or native FP32 buffers such as NumPy arrays with `dtype=np.float32`.

`train()` returns mean squared error across the chunk. Pass `record_layer`
to also get a read-only snapshot of the selected layer's rates.
`record_layer=-1` selects the output layer. Set `eta=0` to evaluate with
frozen weights. Evaluation advances the network's traces, so evaluate a
restored copy when you need to preserve the training state.
`network.reset_state()` starts a new trajectory: it clears the traces and
keeps the weights and biases.

Use `run(inputs, signals, **settings)` when your experiment supplies
output error signals directly. `examples.multilayer` shows that workflow.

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
A call without momentum leaves training as it was. `nesterov=True` with a
momentum looks one step ahead, as Nesterov's method does: the parameter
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

`eta_scale=` on `DenseGLE` multiplies the learning rate and the weight
decay of that layer's forward weights and bias, and `0` freezes them.
`network.set_eta_scale(layer, scale)` changes a scale between chunks, for
example to train a new output layer on frozen hidden layers and then
unfreeze them. Checkpoints keep every scale other than 1. The networks of
a population on a GPU share one layout, so they must share their scales.

### Initialise, fit, predict and save

`DenseGLE.initialized()` draws a layer's starting weights from a seed, so
you do not have to write them out:

```python
network = MultilayerGLE([
    DenseGLE.initialized(batch=8, inputs=4, outputs=16, activation="tanh", seed=0),
    DenseGLE.initialized(batch=8, inputs=16, outputs=2, initialization="he", seed=1),
], device="cpu")
```

`initialization` is `"glorot"` (the default, for tanh and logistic
layers), `"he"` (for rectifiers) or `"uniform"` with a `scale`.
`backward_initialization=` draws backward weights the same way. Every
other keyword reaches the constructor.

`MultilayerGLE.from_widths(batch, widths)` builds a whole network in one
call. `widths` lists the inputs and then each layer's outputs, the hidden
layers use `activation="tanh"` and the last one
`output_activation="linear"`, and layer `position` draws its weights from
`seed + position`:

```python
network = MultilayerGLE.from_widths(32, (784, 128, 10), activation="relu",
                                    output_activation="softmax", initialization="he",
                                    device="metal")
```

`fit()` trains for several passes over a sequence and returns each pass's
mean loss:

```python
history = network.fit(inputs, targets, epochs=20, eta=0.05, chunk_steps=100,
                      schedule=lambda epoch: 0.05 * 0.9 ** epoch,
                      dt=0.1, tau_m=0.4, tau_r=0.4)
```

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
schedules and long fits run in [the native library](docs/library.md). An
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
stopped. More `epochs` make it longer. Only fits on the CPU can resume.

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
[Block learning](docs/block_learning.md#training-at-a-coarser-time-step)
describes how to train that way.

`predict(inputs, **settings)` returns the output rates of a forward pass
with no error signals, with shape `(steps, batch, outputs)`.
`evaluate(inputs, targets, **settings)` returns the loss with learning off.
Both run on a copy, so the network keeps its weights and traces; pass
`from_rest=True` to start the copy from rest. `copy(device=...)` gives an
independent network, and `save(path)` and `MultilayerGLE.load(path)` keep
a checkpoint in a JSON file.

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
that no straight line separates, for trying a classifier:

```python
samples, labels = two_moons(1000)
train_samples, train_labels, test_samples, test_labels = split(samples, labels, 0.2)
train_samples, test_samples = standardize(train_samples), standardize(test_samples, train_samples)
inputs = present(train_samples, batch=32, steps=1)
targets = present(one_hot(train_labels, 2), batch=32, steps=1)
network.fit(inputs, targets, epochs=10, eta=0.05, shuffle=True, repeat=20,
            dt=0.1, tau_m=0.4, tau_r=0.4)
rates = network.predict(present(test_samples, 32, 1), repeat=20, dt=0.1, tau_m=0.4, tau_r=0.4)
print(accuracy(final_rates(rates, 20, len(test_samples)), test_labels))
```

`python3 -m examples.classification` runs this workflow on three
overlapping clusters and prints each class's scores.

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

## Supported methods

The layers follow Generalized Latent Equilibrium. Three related methods
are settings of the same layers:

| Method | What it adds | How to use it |
| --- | --- | --- |
| Latent Equilibrium (LE) | Continuous learning with local rules | Set `tau_r` equal to `tau_m`. Rates then follow their inputs without lag, and errors reach each layer at once. |
| Generalized Latent Equilibrium (GLE) | Credit assignment across time | Give `tau_m` and `tau_r` different values, per call or per neuron. |
| Variational Latent Equilibrium (VLE) | Backward weights that learn to correct GLE's errors | Give each layer `backward_weights=` and pass `eta_backward=` to `run()` or `train()`. |
| Phaseless Alignment Learning (PAL) | Feedback weights learned without reading the forward weights | Also pass `pal_noise=` and `pal_rate=`. See [Phaseless Alignment Learning](docs/layers.md#phaseless-alignment-learning). |

On its own, the VLE rule for backward weights reads the forward weights,
so it is not local in space. With PAL it is, as the VLE paper proposes.
Without `eta_backward`, backward weights stay fixed, which is feedback alignment.

Enhanced Variational Latent Equilibrium (EVLE) trains the same layers
from exact credit over blocks of steps. It keeps a block's activity and
carries errors through the transposed forward weights, so it is local
neither in time nor in space. See
[Learn from exact credit over blocks](#learn-from-exact-credit-over-blocks).

EVLE's step can divide each layer's gradient by a curvature, and
`optimizer="empirical_fisher"` is the one to start with: it folds the
gradient each block has already taken, so it needs no probe, and on
classification it steers at least as well as the Gauss-Newton matrix
that `optimizer="gauss_newton"` probes for. The probe is still the better
choice where the training gradient says little about the curvature, as
[choosing a curvature](docs/block_learning.md#choosing-a-curvature)
explains.

## Learn actions from delayed rewards

`ActorCritic` can learn a discrete policy and a value estimate from EVLE's
hidden activity. The network's weights stay fixed unless you let rewards
teach its hidden layers too. Eligibility traces carry credit across agent
decisions and EVLE block boundaries.
See [delayed rewards](docs/delayed_rewards.md) for the action and reward
API and a runnable comparison with traces turned off and on.
`PolicyTrainer` teaches every layer from many environments at once, as
[rollouts](docs/rollouts.md) describes.

## Learn what actions change

`SuccessorPredictor` predicts fixed future-observation features from hidden
activity and an executed action. Its loss trains the readout and hidden layers
through the CPU or GPU block pass. On CPU, action descriptors can share learned
effects across new combinations. See [predictive learning](docs/predictive_learning.md)
for the API, shared inference with `ActorCritic`, and reproducible benchmarks.

## Plan with learned action effects

`SuccessorPlanner` evaluates several actions ahead using a CPU successor
predictor. It batches imagined states separately from the live network and
returns per-step forecasts that a controller can verify against real
observations. See [successor planning](docs/successor_planning.md) for the
API, planning limits, and held-out detour benchmark.

## Learn from exact credit over blocks

`train_blocks()` holds the weights still for `block` steps, runs the
exact reverse of those steps, and then moves the weights once. It runs on
Metal, CUDA and ROCm, for networks whose layers have no backward weights; a
`GLEPopulation` trains all of its networks in the same launches (see
[Train many networks together](docs/populations.md)).

```python
from elisa_learn import MultilayerGLE

model = MultilayerGLE.from_widths(32, (1, 53, 53, 10), output_activation="softmax", device="metal")
model.reset_state()
loss = model.train_blocks(inputs, targets, block=90, dt=0.05, tau_m=0.05, tau_r=0.05, eta=0.002,
                          optimizer="adam")
# Gauss-Newton steps: each layer's step bounded, the curvature probed every fourth block.
loss = model.train_blocks(inputs, targets, block=90, dt=0.05, tau_m=0.05, tau_r=0.05, eta=1.0,
                          optimizer="gauss_newton")
# The same step with the empirical Fisher: the curvature from the training gradient itself, no probe.
loss = model.train_blocks(inputs, targets, block=90, dt=0.05, tau_m=0.05, tau_r=0.05, eta=1.0,
                          optimizer="empirical_fisher")
```

[Block learning](docs/block_learning.md) describes every setting: the
boundary, whitening and its band, the optimizers, the Gauss-Newton step
and the empirical Fisher.

A chunk longer than `block` is a run of blocks, each stepping in turn;
the last may be shorter. The gains of the calibrated boundary stay with
the network between calls, and the first block after `reset_state()` does
not fit them. `train_blocks()` returns the mean squared error of the
chunk, each block measured before its own step.

`run_blocks()` is the forward pass of those blocks alone: it returns a
layer's rates over a sequence without targets and without moving a weight,
which scores a network trained in blocks at the cost of its forward pass.

`train_sequences()` trains on many independent sequences, such as the
examples of a dataset, in one call. Each sequence starts from a fresh
state and is one block with the zero boundary, so it ends the way
`reset_state()` followed by `train_blocks(..., block=steps,
boundary="zero")` would. On a GPU backend the device runs every sequence
of the call, its updates included, without returning to Python in between:

```python
# inputs: (sequences, steps, batch, inputs); targets: (sequences, steps, batch, outputs)
losses = model.train_sequences(inputs, targets, dt=0.05, tau_m=0.05, tau_r=0.05, eta=0.002, optimizer="adam")
```

It returns one loss per sequence. `eta` may also be one learning rate per
sequence, such as a schedule.

A dataset trained on epoch after epoch can stay on the GPU.
`keep_examples()` copies its examples there once, each one sample's
frames and targets at every step. `train_examples()` then takes, for each
sequence, the numbers of the examples that make up its batch, and the GPU
gathers them itself:

```python
# inputs: (examples, steps, inputs); targets: (examples, steps, outputs)
examples = model.keep_examples(inputs, targets)
# batches: (sequences, batch) example numbers, such as a shuffled epoch
losses = model.train_examples(examples, batches, dt=0.05, tau_m=0.05, tau_r=0.05, eta=0.002, optimizer="adam")
```

It trains exactly as `train_sequences()` would on the sequences the
numbers name.

`before_step=` runs a function of yours between each block's gradient and
its step. It reads and replaces the gradient, the calibrated boundary's
sums and the losses, and gets the gradient buffer's device address and
stream. With it, processes that each train on part of a batch add their
gradients before any of them steps; `first_sample=` and `whole_batch=` say
where the part lies, so noise is drawn per sample as in the whole batch.
[Block learning](docs/block_learning.md#between-the-gradient-and-the-step) describes both.

## Learn from signals of your own

`train()` learns from targets. `SignalTrainer` learns from any signals at
the outputs, and the `objectives` package turns common aims into signals,
such as saying how uncertain an answer is or telling things apart:

```python
from elisa_learn import MultilayerGLE, SignalTrainer
from elisa_learn.objectives import Objectives, SquaredError

model = MultilayerGLE.from_widths(1, (2, 16, 1), seed=0)
trainer = SignalTrainer(model, dt=0.1, tau_m=0.1, tau_r=0.1, optimizer="adam")
aims = Objectives(error=SquaredError())
loss = aims.add(trainer.forward([[[0.5, -1.0]]]), trainer.signals, targets=[0.2])
trainer.learn(0.01)
```

[Signals](docs/signals.md) describes the trainers and objectives. Built on
them are [world models](docs/world_models.md),
[networks of experts](docs/experts.md) and
[ways to keep what was learned](docs/plasticity.md).

## Activations, time constants and learned feedback

A layer is linear by default, takes its time constants from each call, and
sends errors to its inputs through its transposed weights. Each layer can
instead take an activation function, time constants of its own for each
neuron, which may learn, and backward weights that learn to carry its
errors, locally with Phaseless Alignment Learning (PAL).
[Layers](docs/layers.md) lists the activations and describes each of these
options.

## Train many networks together

`GLEPopulation` trains independent networks of one shape, each on its own
data, in the same kernel launches on a GPU:

```python
from elisa_learn import GLEPopulation

population = GLEPopulation.from_widths(8, 32, (2, 16, 1), seed=0, device="cuda")
losses = population.fit(inputs, targets, epochs=20, dt=0.05, tau_m=0.05, tau_r=0.05, eta=0.002)
```

[Populations](docs/populations.md) describes what a population takes and
returns, everything it offers besides `train()`, and `PopulationFitting`,
the epoch loop that a class of your own can reuse.

## API at a glance

| Name | What it does |
| --- | --- |
| `DenseGLE(batch, inputs, outputs, weights, ...)` | One layer; `DenseGLE.initialized(...)` draws its weights from a seed |
| `MultilayerGLE(layers, device=...)` | A network: `from_widths`, `run`, `train`, `train_blocks`, `train_sequences`, `keep_examples`, `train_examples`, `run_blocks`, `fit`, `predict`, `evaluate`, `copy`, `with_batch`, `with_time_constants`, `save`, `load`, `state_dict`, `summary` |
| `GLEPopulation(networks, device=...)` | Many networks of one shape: `from_widths`, `train`, `train_blocks`, `train_sequences`, `to_device`, `fit`, `predict`, `evaluate`, `network`, `copy`, `save`, `load`, `state_dicts`, `load_state_dicts` |
| `DeviceExamples` | Examples `keep_examples` copied to a GPU once, which `train_examples` gathers sequences from |
| `HeldOutScore` | A score for `fit` on held-out frames, such as accuracy or R², that the native library works out |
| `FitHistory` | What `fit` returns: each pass's loss, with `validation`, `scores`, `best_epoch` and `seconds` |
| `TwoLayerGLE` | A hidden and an output layer stepped together on the CPU with fixed inputs and error signals |
| `available_devices()`, `device_count(kind)` | The devices that can train here, `"cpu"` first, and how many devices a backend sees |
| `BlockPause`, `BlockMemory` | What `train_blocks(before_step=...)` hands its function between a block's gradient and its step, and where the block buffer lies |
| `PopulationFitting` | The epoch loop behind `GLEPopulation.fit`, for classes of your own that train many networks |
| `present`, `final_rates` | Turn samples into held frames, and read each sample's rates back |
| `sequence_batches`, `mean_rates` | Turn sequences into frames, and average each row's rates over time |
| `split`, `folds` | Hold out samples, by class with `stratify=True`, and make cross-validation folds |
| `standardize`, `unstandardize`, `rescale` | Scale features by their spread or range, and scale back |
| `read_csv`, `encode_labels` | Read samples and labels from a CSV file, and number text labels by class |
| `two_moons`, `spirals` | Small labelled point sets to try a classifier on |
| `one_hot`, `predicted_labels`, `accuracy`, `top_k_accuracy`, `cross_entropy` | Classification targets, predictions and scores |
| `confusion_matrix`, `class_scores` | Per-class counts, and precision, recall and F1 from them |
| `balanced_accuracy`, `roc_auc` | Scores that a rare class weighs on as much as a common one |
| `mean_squared_error`, `mean_absolute_error`, `r2_score` | Regression scores against real-valued targets |
| `step_decay`, `exponential_decay`, `linear_decay`, `cosine_decay`, `cosine_restarts`, `warmup`, `reduce_on_plateau` | Learning-rate schedules for `fit` |

## How a training step works

1. The network visits its layers in input-to-output order. Each hidden
   layer uses the preceding layer's current rates and the next layer's
   feedback from the previous step.
2. The output layer computes its current rate and uses `target - rate`
   to drive its error trace. Mean squared error uses these predictions
   before the output weights update.
3. Each layer propagates its error through its pre-update weights, then
   applies a batch-averaged update to its weights and bias, along their
   velocities when a call sets a momentum or by Adam when a call asks for
   it. Its feedback is available to
   the preceding layer on the next step.

The CPU spreads a chunk over threads, which start once per chunk and meet
between phases, and the GPU backends run the whole update on the GPU, reusing
model state and workspace across calls. `threads=` on `run()` and `train()`
caps how many CPU threads a chunk uses, and defaults to the available cores
up to sixteen, or up to thirty-two for a population of more networks than
that whose chunk fits in half the shared cache; the result is the same bits
on any number of threads.
`CUDA_KERNEL_TARGET` on the build command sets the oldest GPU generation the
CUDA kernels support, `sm_70` by default, and `ROCM_KERNEL_TARGET` the AMD
GPU the ROCm kernels are compiled for, the installed one by default.
[How the backends share out a training step](docs/backends.md) describes
each backend's work in detail. [How the GPU backends take the Gauss-Newton
step](docs/gauss_newton.md) describes that step on each GPU backend.

## Checkpoint and resume

```python
import json
from pathlib import Path

checkpoint = Path("checkpoint.json")
checkpoint.write_text(json.dumps(network.state_dict(), allow_nan=False))
resumed = MultilayerGLE.from_state_dict(
    json.loads(checkpoint.read_text()), device="cpu"
)
```

A checkpoint contains weights, biases, the traces and feedback needed
for the next step, the velocities of a network trained with momentum, the
moments and step count of one trained by Adam, and the step count that
picks PAL's noise. Resume with
the next chunk and the same training settings. Choose another built
backend in `from_state_dict()` to move the checkpoint to a different
device.

Use `network.layers` to inspect weights, rates, and feedback. CPU layers
are live. GPU layers are detached snapshots taken when you access the
property.

## Native interfaces for downstream projects

Learn can train and run models independently of Elisa Agent. Applications
own their observation streams, routing decisions, replay selection and model
admission policies. Learn provides the reusable numerical operations.

Pass the source distribution's `src` directory as an Elisa include directory.
Use `estimation/linear.elisa` for Cholesky factorization and solving,
`estimation/least_squares.elisa` for minimum-norm fits,
`estimation/centered_fit.elisa` for centered regression,
`estimation/polynomial.elisa` for monomial evaluation, polynomial fitting and
projection, `estimation/softmax.elisa` for scaled score differences, weights
and log normalizers, `estimation/partitions.elisa` for fitting ordered labels
to intervals, and `objectives/grouping.elisa` for reproducible shuffling.
Include these files by their paths relative to `src` and call their public
module functions. For log scores with negative infinity marking excluded
entries, `Softmax::weights_in_place` writes unnormalized weights and returns
their sum. It returns `null` without writing if no score is finite or if
any score is NaN or positive infinity.

For incremental FP64 ridge regression, include
`estimation/square_root_ridge.elisa` and call `SquareRootRidge::update`.
For larger batches, `matrices/ridge_qr.elisa` supplies `RidgeQR::update`
using unpivoted LP64 LAPACK QR. Compile with `-fstrict-fp` and link
Accelerate on macOS or an LP64 library exporting `dgeqrf_` elsewhere.
Build the optional Python module with `make ridge-qr PYTHON=python3`
and import `ridge_qr` from `elisa_learn`. Run `make test-ridge-qr` to
compare against incremental updates. For profiling, `ridge_qr.measured_update`
takes two additional arguments, `time.CLOCK_THREAD_CPUTIME_ID` and a
writable one-element `array("Q")` for elapsed nanoseconds. This counts
the calling thread only. Use single-threaded LAPACK for CPU comparisons.

For width W, O outputs and N observations, pass the packed upper
triangle, transformed targets, W, row-major N×W features and N×O
responses. Supply three separate writable FP64 scratch buffers for
the (W+N)×(W+O) panel, at least min(W+N,W+O) reflector coefficients
and at least W+O workspace entries. Use 64×(W+O) workspace entries
for blocked operation. Pass disjoint buffers. The prior updates in
place with a positive diagonal. Discard scratch after a failed call.
The panel method changes rounding and needs more memory. Check the
result against the incremental path for the intended workload.

To merge two existing square-root states, `ridge_qr.merge` accepts the
same arguments as `update` with the right packed triangle and its
transformed targets in place of the features and responses. Use N = W
for the scratch layout. Both states must share the same feature and
output ordering. Divide any common prior across shards before fitting.

For CPU profiling, `ridge_qr.measured_update` and
`ridge_qr.measured_coefficients` append a thread CPU clock ID and a
single writable u64 nanosecond counter to the corresponding operation.
The same convention applies to `ridge_cuda.measured_update_batch`.
These intervals exclude binding conversion, other threads and device time.

#### Optional CUDA ridge panels

On a Linux CUDA host with the driver, cuSOLVER and cuBLAS available,
build `make ridge-cuda PYTHON=python3 CUDA_LIBRARIES=/usr/local/cuda/lib64`.
Use `make test-ridge-cuda` with the same settings for numerical checks.
The dynamic loader must find the toolkit libraries. The separate
`make cross-ridge-cuda` target only compiles Linux host objects for
x86-64 and ARM64. It does not link vendor libraries or validate a GPU.

`elisa_learn.ridge_cuda.update` and `.merge` take the same first six
arguments as the CPU panel functions through the host panel. Follow
them with a CUDA device ordinal, a writable FP64 solution scratch
buffer, writable row-major weights and three writable FP64 metrics.
For a final solve, supply W×O entries each for solution and weights.
Use two empty buffers for an intermediate factor. The metrics report
QR milliseconds, solve milliseconds (zero if omitted) and explicitly
allocated device bytes. Pass disjoint buffers and discard working
copies on any error. A backend failure raises `RidgeError.Backend`.

Elisa packs the panel on the host. cuSOLVER factors it on the device,
then cuBLAS optionally solves against the same resident factor. Only
the leading W rows, solver status and requested solution return to
the host. The call releases its buffers and handles before returning.
Separate merges therefore still cross the host boundary. There is no
implicit CPU fallback or multi-device scheduling in this interface.

For independent fits of identical shape, use `update_batch(count, ...)`
or `merge_batch(count, ...)` with a positive count followed by the same
arguments. Concatenate the factors, targets, input arrays, weights and
metric triples in fit order. Supply only one panel and one solution
scratch buffer. The call processes fits sequentially using one context
retention, one pair of library handles, two events and one pair of
device buffers. Device bytes in each triple describe the same allocation.
Each input panel still crosses the host boundary. For merges each left
factor pairs with the corresponding right factor. If any fit fails,
discard the entire batch of working copies, including earlier results.

For one group of row-major FP64 observations, include
`estimation/prototypes.elisa` and compile with `-fstrict-fp`.
`Prototypes::fit` writes at most the smaller of the requested limit and
the row count. Supply that many complete rows of output storage and use
only the returned prefix on success. Discard the output on error.
A limit of one fits the mean. Larger limits start with the first row,
add farthest observations until no positive distance remains or the
limit is reached, then perform at most the requested refinement steps.
Empty clusters keep their centers. `Prototypes::closest` breaks ties in
input order. `Prototypes::certified` returns a negative result when
outward distance intervals cannot establish a unique winner.

For a scalar affine fit, `LeastSquares::fit_scalar` in
`estimation/centered_fit.elisa` takes aligned, nonempty FP64 columns and
one scratch element per row. It writes the slope and offset only on
success. Constant inputs select zero slope and the mean target. A zero
variance for distinct inputs signals numeric failure. Compile with
`-fstrict-fp` to preserve the rounding of intermediate statistics.

For a binomial lower tail, include `estimation/confidence/binomial.elisa`
and call `BinomialBound::cdf_above(k, n, rate)` with a nonnegative trial
count and a probability in [0, 1]. It bounds the probability of at most
`k` events from above. Compile with `-fstrict-fp` and preserve subnormals.
The calculation uses constant storage, repeated squaring and one recurrence
step per count up to `k`. For a one-sided Clopper–Pearson upper endpoint,
call `BinomialBound::clopper_upper(k, n, alpha)` with the observed event
count and a tail probability in (0, 1). The confidence level is 1 − alpha.
For repeated comparisons against a fixed level, `BinomialBound::markov_threshold`
rounds the mean divided by one minus the level upward. Above this threshold
the CDF is at least the level by Markov's inequality. The threshold alone
cannot prove that a smaller count passes a lower-tail test.

`BinomialBound::lower_cutoff(trials, level, rate)` returns a count whose
CDF upper bound is strictly below the level, or −1 if none was verified.
Bisection can return a conservative count if rounding makes successive
bounds nonmonotone. For several nonincreasing levels, use
`BinomialBound::lower_cutoffs(levels, cutoffs, trials, rate)` with an
equally long mutable output view and a positive trial count. Levels in
[0, 1] share midpoint evaluations and give the same results as separate
scalar calls. A zero level always gives −1.

For outward rounding, include `estimation/confidence/probability.elisa`
directly. Compile with `-fstrict-fp` and preserve subnormals.
`ProbabilityBound::sum` and `ProbabilityBound::product` give upper bounds
capped at one for inputs in [0, 1]. Use `add_above` when a running total
can exceed one.

`ProbabilityBound::successor` advances the binary64
encoding of nonnegative finite values with a clear sign bit. It uses
`nextafter` toward positive infinity for the remaining encodings.

Under strict floating-point evaluation, `ProbabilityBound::add_above`
rounds nonnegative sums upward without capping at one or advancing exact
sums. `divide_below` rounds a total in [1e-280, 1) down after division
by a positive integer up to 2⁵³. `negative_log_above` accepts levels in
(0, 1) and assumes the system logarithm is accurate to one adjacent value.

For probabilities in [0, 1], `pair_sum_above` bounds the sum of all
unordered pair products, capped at one. `separated_pair_sum` uses ordinary
binary64 arithmetic and includes pairs at least a positive index gap
apart. It returns zero for a nonpositive gap. Both reductions take linear
time and constant space.

For independent trials with different probabilities, include
`estimation/confidence/poisson_binomial.elisa` under the same floating-point
conditions. Pass matching binary64 views of probabilities and complements
to `PoissonBinomial::mass` for the ordinary distribution indexed by count.
For an upper bound on the probability of at least `k` events, pass upper
bounds in [0, 1] on **both** the probabilities and their complements to
`PoissonBinomial::tail_above(probabilities, complements, k)`. Subtracting
an inflated probability from one can underestimate its complement.
Mismatched lengths return an empty distribution or the conservative
tail bound one.

For finite binary64 vectors of equal length, include `estimation/similarity.elisa`
and compile with `-fstrict-fp`. Pass `Similarity::cosine(left, right, left_norm, right_norm)`
the results of `Similarity::norm_hint` on the corresponding vectors. Reuse a hint
only while its vector is unchanged. The cosine is clamped to [−1, 1] and
is zero if either vector is zero. Extreme magnitudes use scaled coordinates.

For unnormalized log weights, include `estimation/log_weights.elisa` and
compile with `-fstrict-fp`. `LogWeights::valid` accepts empty inputs and
sequences containing only finite values or negative infinity. It checks
neither normalization nor the presence of positive mass.
For valid weights and an in-range index, `LogWeights::excluding(weights, index)`
returns the log of the remaining mass. It uses a shifted compensated sum
and returns negative infinity when no positive mass remains.
`LogWeights::add_present` combines two finite
log weights. `add` and `checked_add` also accept negative infinity for
zero mass. `product_accurate(x, y, tolerance)` checks whether the sum of
two finite log weights is finite and its absolute rounding error is strictly
below the positive tolerance. Use it when the caller needs to classify
failure separately. `checked_product` takes finite log weights. Both checked
operations take a positive absolute tolerance in log units and return NaN
on overflow or when the final addition loses at least that much precision.
This local bound excludes errors in the inputs and transcendental functions.

For mixtures stored as log probabilities, include `estimation/log_mixture.elisa`.
`LogMixture::mix_losses` consumes one finite nonnegative loss per component and
a separate scratch row. It updates the normalized log weights only on success.
For fixed-share sequences, validate the prior with `checked_mass`, call
`spread` with a share in [0, 1) before each observation, add the observed log
likelihoods and call `normalize` to recover the negative log evidence.

To accumulate mutual information in nats, start with zero and call
`LogMixture::add_information(gain, log_priors, log_likelihoods, peak)`
once per outcome. Supply normalized log priors and one conditional log
probability per component in the same order. The caller computes `peak`,
the largest sum of a log prior and its log likelihood, while scoring.
Use negative infinity for zero probability. An outcome with no joint mass
leaves the accumulator unchanged. The function allocates no workspace
and assumes the caller has validated the distributions.

For temperature calibration, include `estimation/temperature.elisa`.
`Temperature::losses` accepts flat row-major logits, one group label per
row, one group index per column, the number of groups and a temperature
grid. It returns mean negative log-likelihoods in grid order. Set
`recover_overflow` to retry overflowing sums with scaled contributions.
Invalid shapes, group indices and nonfinite inputs raise `TemperatureError`.

For prediction, use `Temperature::grouped_into` for packed binary64 rows
or `Temperature::selected_into` with a row width and ordered column indices.
An empty selection uses all columns. Supply one group index per selected
column and space for one binary64 result per row and group. Selection
widens only the scores it reads. Negative infinity masks a score. Each row
needs finite mass. Empty groups receive zero probability or negative
infinity in log mode. For FP32 inputs and probability outputs, use
`Temperature::probabilities_f32_into`. It rounds each completed group
sum once after binary64 accumulation. Discard the entire output on error.

The Python wheel does not supply this source tree.

## Test and benchmark

Run `make check` first, which needs no compiler: it runs `ruff` and fails
when Python gains loops beyond those listed in `tests/python_loops.txt`,
since recurring work belongs in Elisa.

Run `make test` for the CPU suite. Build the GPU backend first, then set
`ELISA_TEST_DEVICE` to `metal`, `cuda` or `rocm` on the test command to
check GPU training and checkpoint moves. On CUDA, `make sanitize-cuda`
runs the GPU tests under NVIDIA's compute-sanitizer, which fails them
where any kernel or copy touches device memory outside what was allocated
or reads device memory that nothing wrote. Set `ELISA_MNIST1D_DATA` to the
MNIST-1D pickle to also train the sequence example on it and compare the
selected device with the CPU. Where PyTorch is installed, the tests also
check `benchmarks/torch_reference.py`, the same training step written in
PyTorch, against the library; elsewhere they skip it. The library itself
never needs PyTorch.

The tests are grouped by what they hold to account: `tests/dynamics`
checks layers and networks against references written out step by step,
`tests/backends` checks that how a backend splits its work never changes
what it computes, that block learning on a GPU matches its references, and
that the GPU hosts refuse memory that does not fit, `tests/training` covers fitting, populations, datasets
and scores, and `tests/example_scripts` runs the examples end to end.

`python3 -m benchmarks.devices cpu metal`, or `cuda` or `rocm`, compares
backends on your machine; [the benchmarks' guide](benchmarks/README.md)
lists every benchmark and its options.

## License

The [Zero-Clause BSD license](LICENSE) permits reuse and redistribution without attribution.
