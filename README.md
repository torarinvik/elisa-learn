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
| Update a program written for an older version | [Migration notes](docs/migration.md) |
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
unless `reset_each_epoch=False`. The call can also shuffle, watch held-out
data or a score, stop early, go back to the best pass, and resume after an
interruption:

```python
history = network.fit(inputs, targets, epochs=100, eta=0.05,
                      schedule=cosine_decay(0.05, 100),
                      validation=(held_out_inputs, held_out_targets),
                      patience=5, restore_best=True,
                      dt=0.1, tau_m=0.4, tau_r=0.4)
print(history.validation, history.best_epoch)
```

The optimizers (momentum, Nesterov, Adam and weight decay), every setting
of `fit()`, the schedules and the scores are described in
[Train on data of your own](docs/quickstart.md#train-on-data-of-your-own).
The schedules and long fits run in [the native library](docs/library.md). An
installed package has it; in a checkout, run `make library` once.

`predict(inputs, **settings)` returns the output rates of a forward pass
with no error signals, with shape `(steps, batch, outputs)`.
`evaluate(inputs, targets, **settings)` returns the loss with learning off.
Both run on a copy, so the network keeps its weights and traces; pass
`from_rest=True` to start the copy from rest. `copy(device=...)` gives an
independent network, and `save(path)` and `MultilayerGLE.load(path)` keep
a checkpoint in a JSON file.

A dataset of separate samples becomes frames with `present(samples, batch,
steps)`, which holds each batch for `steps` steps, and `final_rates()` reads
each sample's rates back. Together with `split()`, `standardize()` and
`accuracy()` that is a whole classifier:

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
overlapping clusters and prints each class's scores. Your own data can come
from a CSV file: `read_csv(path)` returns its samples and labels, and
`encode_labels()` numbers text labels.
[Data and scores](docs/quickstart.md#data-and-scores) describes these
functions and the other scores.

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
| `SampleSet`, `SampleScale` | Data sets that stay in the library: read, split, scaled, laid out as frames and saved there |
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

## Use it from Elisa and C

[The native library](docs/library.md) trains and runs these models without
Python, from C or any language that calls C. Elisa programs can also include
the numerical modules under `src` directly, such as ridge regression,
confidence bounds and mixtures of log weights:
[Elisa modules for other projects](docs/estimation.md#elisa-modules-for-other-projects)
describes them.

## Test and benchmark

Run `make check` first, which needs no compiler: it runs `ruff`, which also
refuses functions without type annotations, and fails when Python gains
loops beyond those listed in `tests/python_loops.txt`, since recurring work
belongs in Elisa, or when the C interface loses or changes what
`tests/published_interface.txt` lists.

When you move work from Python into Elisa, list every method that a caller
could override and every attribute that a caller could set or write into.
Honour each one, or refuse it with a message that says what to write
instead (`src/elisa_learn/_callers.py`), and test it in
`tests/test_callers.py`. No test finds an override that the library has
begun to pass over.

An effect that lets a caller answer within an operation that exists gets a
function of its own, whose name ends in `_by`. The function that was there
keeps its signature, its results and its speed, and needs no handler.
Compare the instructions of the two versions with the same program. An
existing error set gets no new case, or a complete `match` on it no longer
compiles: give the new function an error of its own beside it, as
`route_by` has `GuidanceError`.

Run `make test` for the CPU suite. Build the GPU backend first, then set
`ELISA_TEST_DEVICE` to `metal`, `cuda` or `rocm` on the test command to
check GPU training and checkpoint moves. On CUDA, run `make ridge-cuda`
too, or the tests of its ridge panels are skipped. `make sanitize-cuda`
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
