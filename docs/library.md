# The native library

Parts of Elisa Learn can be used without Python: from an Elisa program, or
from any language that can call C. The library holds the ridge learner,
dense networks on the CPU, the learning-rate schedules and the evaluation
measures.

The ridge learner fits a linear map to rows of features and responses, a few
rows at a time. Learners and networks can stop, save what they have learned,
and carry on later in another process or another language.

Everything else this documentation describes is still called from Python:
networks on a GPU, other ways to train a network, policies and estimators.

## Build and test

You need a C compiler and `elisac-stage1`.

```sh
make library                # the library, a static archive and a C header
make test-library PYTHON=   # Elisa and C callers, with no Python at all
make test-without-python    # builds it and tests those callers where Python can neither start nor load
make test-library           # the Elisa and C callers, and the Python binding against both
```

`make library` writes `build/elisa_learn.h`, `build/elisa_learn_networks.h`,
`build/libelisa_learn.a` and the shared library that the Python bindings load.
The compiler generates the headers from the interface's own source, so the two
cannot disagree. The library needs only the system's C library, and on a
Mac also Accelerate, which the networks use for large matrix products: link
with `-framework Accelerate` there.

## From C

The caller owns all memory. A learner is an array of 5 counts and an array of
`double` cells, whose size `elisa_learn_ridge_cells` gives:

```c
#include "elisa_learn.h"

uint64_t counts[5];
size_t size = elisa_learn_ridge_cells(2, 1);           /* 2 features, 1 output */
double *cells = malloc(size * sizeof *cells);
elisa_learn_ridge_begin(counts, 5, cells, size, 2, 1, 1.0);  /* a penalty of 1 */

double features[] = {1, 2, 3, 4}, responses[] = {5, 11}, means[2];
elisa_learn_ridge_observe(counts, 5, cells, size, features, 4, responses, 2, NULL);
elisa_learn_ridge_solve(counts, 5, cells, size);
elisa_learn_ridge_predict(counts, 5, cells, size, features, 4, means, 2);
elisa_learn_ridge_save(counts, 5, cells, size, "learner.ridge");
```

Check every returned status. The comment at the top of `elisa_learn.elisa`
is the contract: who owns what, what may overlap, which calls may run at the
same time, how to cancel an update, and what a new version may change.
[`ridge_consumer.c`](../tests/interface/ridge_consumer.c) is a complete
program.

## Networks from C

A network is also two arrays that you own. This one has 2 inputs, 16 tanh
neurons and 1 linear output, takes batches of 4 rows and learns with Adam:

```c
#include "elisa_learn_networks.h"

uint64_t widths[] = {2, 16, 1}, activations[] = {1, 0}, extras[] = {0, 0};
uint64_t counts[12];                                    /* 12 for two layers */
elisa_learn_network_describe(counts, 12, 4, widths, 3, activations, 2, extras, 2, 2);
size_t size = elisa_learn_network_cells(counts, 12);
float *cells = malloc(size * sizeof *cells);
elisa_learn_network_begin(counts, 12, cells, size, 1);  /* weights drawn from seed 1 */

ElisaLearnNetworkRule rule = {.dt = 0.1, .tau_m = 0.4, .tau_r = 0.4, .eta = 0.01, .adam = 1,
                              .momentum = 0.9, .second_decay = 0.999, .epsilon = 1e-8};
double loss;
elisa_learn_network_train(counts, 12, cells, size, &rule, inputs, 8, targets, 4, &loss, 1);
elisa_learn_network_predict(counts, 12, cells, size, &rule, inputs, 8, rates, 4);
elisa_learn_network_save(counts, 12, cells, size, "network.dense");
```

`inputs` and `targets` hold one step after another, each a batch of rows.
A call may hold any number of steps, and the network carries on where the last
one ended; `elisa_learn_network_rest` starts it from rest again.

`elisa_learn_network_fit` takes many passes over the same frames in one call,
each with its own learning rate. It can shuffle the frames, hold each for
several steps, stop when the loss on held-out frames no longer falls and end
with the best network, and another thread can cancel it.

`elisa_learn_network_fit_observed` is the same fit with an
`ElisaLearnFitObserver`, which says what happens between the passes. The
library can score the networks on held-out frames with a measure of its own,
such as accuracy, and pick the best pass by it. It can keep the network in a
file after each best pass, and the whole fit in another after every pass, so
that a fit that was cut short goes on from there and ends with the same
numbers. And it can call a function of yours before a pass, for a score and
after a pass, which may change the learning rate or the network and end the
fit.

[`elisa_learn_networks.elisa`](../src/interface/elisa_learn_networks.elisa)
is the contract, and
[`network_consumer.c`](../tests/interface/network_consumer.c) a complete
program. [`observed_fit_consumer.c`](../tests/interface/observed_fit_consumer.c)
scores, keeps, resumes and watches a fit.

With the same seed, settings and frames, these networks have the same
weights, state and losses as Python's `MultilayerGLE` on the CPU, bit for bit,
and so has a whole fit.
`extras` gives a layer time constants of its own, fixed or learned, learned
feedback or plasticity, and `elisa_learn_network_place` finds the cells to write
them to. Their checkpoints are files of their own: Python's
`MultilayerGLE.load` does not read them.

Cells for several networks, one after another, are a population: every call
takes one in place of a network, shares its networks out among threads and
answers one loss for each. The first network's frames come first, then the
second's.

## Learning in blocks and on a GPU

`elisa_learn_blocks_train` trains such a network, or a population, over
[blocks of steps](block_learning.md), with or without a Gauss-Newton or
empirical Fisher curvature. A block learner adds two arrays to the network's:
its progress, and the boundary's gains with the curvature's factors and
damping. One call takes a whole training and can be cancelled between blocks.
The four arrays are the complete state, so a training split over calls, or
resumed from `elisa_learn_blocks_save`'s checkpoint, ends in the same bits.

[`blocks.elisa`](../src/interface/blocks.elisa) is the contract, and
[`block_consumer.c`](../tests/interface/block_consumer.c) a complete program.

A caller that does something of its own between a block's gradient and its step,
as Elisa Distributed does to add up the gradients of several processes, takes
the block's phases apart. The functions named `elisa_learn_processor_` run them
on the CPU and need no GPU library: `create` makes a trainer from a network's
cells, `run_blocks` tapes, reverses and steps, `newton` and `invert_curvature`
divide a gradient by its curvature, and the rest read and write what the trainer
holds. They take what a GPU backend's `elisa_gpu_` functions take, so a program
can use either. Taken phase by phase, blocks end in the same bits as in
`elisa_learn_blocks_train` on the CPU. Half precision, learned time constants and
populations are refused.
[`processor.elisa`](../src/interface/processor.elisa) is the contract, and
[`processor_consumer.c`](../tests/interface/processor_consumer.c) a complete
program.

The device argument is zero for the CPU. For a GPU it is a handle that
`elisa_learn_device_open` answers, given `"metal"` and the folder where
`make metal` put the backend. The library then owns the device, its buffers and
the loop, so a C or Elisa program trains there without Python. `"cuda"` and
`"rocm"` take the same path, but no such device has tested it. Each call copies
the learner to the GPU and back, so let one call take many passes.

On Metal the weights are those of `MultilayerGLE.train_blocks`, bit for bit,
except where a `damping_floor` below 0.001 leaves the curvature to the CPU: then
the last bits may differ.
The CPU takes the same steps with its own matrix products. In tests of small
networks its weights stayed within 1e-4 and its losses within 1e-5 of Metal's
after four passes. Rounding grows where a curvature divides a gradient that is
almost nothing, so keep a `step_bound`.

A layer may have time constants of its own, but not learned ones, plasticity or
backward weights.

## From Elisa

Include `src/estimation/ridge_checkpoint.elisa` and lend `RidgeLearner` two
arrays. [`ridge_direct.elisa`](../tests/interface/ridge_direct.elisa) trains,
saves, resumes and evaluates one. For networks, include
`src/networks/network_checkpoint.elisa` and lend `DenseNetwork` its arrays;
`src/networks/fitting.elisa` holds `NetworkFitting::fit`. Your own handler of
the effect `Observation` runs between the passes of `NetworkFitting::observed`.

## From Python

```python
from array import array
from elisa_learn.estimation import RidgeLearner

learner = RidgeLearner(width=2, outputs=1, penalty=1.0)
learner.observe(array("d", [1, 2, 3, 4]), array("d", [5, 11]))
learner.solve()
print(learner.predict(array("d", [5, 6])))
learner.save("learner.ridge")
```

Any contiguous `float64` buffer works, NumPy arrays included, and none is
copied unless it is read-only. The library releases the interpreter while it
works. Each call costs a few microseconds of Python, so pass many rows at a
time: on an Apple laptop, updates of 16 rows took 0.4% of their CPU time in
Python with 384 features, but 13% with 64 features.

`DenseNetwork` is the same kind of binding, over `float32` buffers:

```python
from elisa_learn.networks import DenseNetwork

network = DenseNetwork(4, (2, 16, 1), ("tanh", "linear"), seed=1, optimizer="adam")
fitted = network.fit(inputs, targets, rates=[0.01] * 100, dt=0.1, tau_m=0.4, tau_r=0.4)
print(fitted.losses[-1])
network.save("network.dense")
```

A fit is one call, so its cost in Python does not grow with the passes. On the
same laptop that was 6 microseconds: 0.06% of the CPU time of 200 passes over
100 frames of a network with 16 hidden neurons, but 10% of a single such pass.

`extras=` and `part()` do the same for layers with more than weights.

`BlockLearner` trains either in blocks:

```python
from elisa_learn.networks import BlockLearner

learner = BlockLearner(DenseNetwork(4, (2, 16, 1), ("tanh", "linear")), block=10,
                       curvature="gauss_newton", trust=True, device="metal")
fitted = learner.train(inputs, targets, rates=[1.0] * 100, dt=0.1, tau_m=0.4, tau_r=0.4)
print(fitted.losses[-1], learner.times)
```

`times` tells the seconds of the last call apart: all of them, those in calls
to the device, those the GPU says it was working, and the CPU time. The second
less the third is what copying and waiting cost.

`DensePopulation` binds a population: `DensePopulation(8, 4, (2, 16, 1), ...)` has
eight such networks.

`MultilayerGLE.fit` and `GLEPopulation.fit` make the same call on the CPU. The
library then runs the loop, scores a `HeldOutScore` and writes `checkpoint` and
`resume` files itself. It calls back into Python only for a `callback`, for a
`score` or schedule of your own, for `reduce_on_plateau` and for `verbose=True`,
and it does so on the thread that called `fit`. What a callback raises ends the
fit after that pass and comes out of `fit`. Python still runs the loop on a GPU,
for subclasses, with `vectorized=True` and when shuffling from a negative seed or
one past 64 bits. The results are the same either way.

A file for `resume` is written through to the disk after every pass, which takes
some milliseconds on a laptop, as does one for `checkpoint`. That is most of the
time of a fit whose passes are shorter.

## Samples

`elisa_learn_samples_*` scale features, hold samples as frames and average
results, and `elisa_learn_draw_*` draw starting weights, shuffled orders and toy
data sets just as Python's `random` would from the same state.
[`samples.elisa`](../src/interface/samples.elisa) describes them, and
[`sample_consumer.c`](../tests/interface/sample_consumer.c) uses them all. In
Python, `standardize`, `present`, `split` and their neighbours call them. Reading
CSV files and numbering labels stay in Python, whose objects they handle.

## Learning-rate schedules

A schedule gives each pass over the training data its rate. Passes are
counted from zero. `elisa_learn_rate_cosine(0.05, 100, 0, pass)`, for
example, falls from 0.05 to 0 over 100 passes. The others are `step`,
`exponential`, `linear`, `restarts` and `warmup`.

A plateau schedule lowers its rate when the loss stops improving. It is an
array of 8 doubles that you own, and its first is always the next rate:

```c
double schedule[8];
elisa_learn_plateau_begin(schedule, 8, 0.05, 0.5, 3, 0, 0);  /* halve after 3 passes */
elisa_learn_plateau_observe(schedule, 8, loss);              /* after each pass */
```

[`schedules.elisa`](../src/interface/schedules.elisa) describes every
argument. Elisa programs include `src/training/schedules.elisa`. In Python,
`cosine_decay`, `reduce_on_plateau` and the other schedules for `fit` call
these functions, so a checkout needs `make library`.

## Evaluation measures

These score predictions held in dense rows, one rate per class:

```c
int64_t classes[3];
double share;
elisa_learn_predict_f64(rates, 9, 3, classes, 3);          /* 3 rows of 3 classes */
elisa_learn_top_f64(rates, 9, 3, labels, 3, 1, &share, 1); /* how often the best guess is right */
```

The others are `confusion`, `cross_entropy`, `roc_area`, `class_scores`,
`balanced_accuracy` and `one_hot` for classes, and `squared_error`,
`absolute_error` and `determination` for real values. Those that read
predictions end in `_f32` or `_f64`. All of them compute in `double`.
[`src/evaluation`](../src/evaluation) defines each. `accuracy`, `roc_auc`,
`r2_score` and the package's other measures call these functions, so a
checkout needs `make library`. A buffer of floats, and labels in a buffer
of 64-bit integers, are read in place; lists are copied first.

## Checkpoints

A checkpoint is one file in the same format for every caller, with a SHA-256
digest that detects damage. Saving writes a new file and then renames it, so
an interruption leaves either the old checkpoint or the new one. The digest
does not show who wrote the file: load only files you trust.

## Learning in parts

To train on several processors, start one learner per part from the same
penalty, call `share` with the number of parts, teach each its own rows and
`merge` them. The prior is then counted once. The result equals one learner
taught all the rows, apart from rounding.
[Elisa Distributed](https://github.com/torarinvik/elisa-distributed) does this
across processes.
