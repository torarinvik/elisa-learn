# Networks from C

[The native library](library.md) trains networks without Python, on the CPU or on
a GPU. This page shows how.

## A network of your own

A network is two arrays that you own. This one has 2 inputs, 16 tanh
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

`elisa_learn_network_predict` and `evaluate` run a copy from rest and leave the
network as it is. `elisa_learn_network_answer` and `judge` do the same with an
`ElisaLearnNetworkTrial`: `.onward = 1` starts from where the network is, and with
`.copies = 3` every frame lasts three steps. In Elisa they are
`DenseNetworks::answer` and `judge` of
[`trials.elisa`](../src/networks/trials.elisa). Python's `predict()` and
`evaluate()` of a network on the CPU are these calls.

`elisa_learn_network_table` writes the layers' widths, activations and trained
parameters as text, which is what Python's `summary()` returns. In Elisa it is
`NetworkText::table` of [`network_table.elisa`](../src/networks/network_table.elisa).

A checkpoint that Python's `save()` wrote is JSON. `NetworkText::loaded` of
[`network_reading.elisa`](../src/networks/network_reading.elisa) makes an `OwnedNetwork` of it,
or a population where it is told that the file lists several, and `NetworkText::save` writes the
same bytes again. `elisa_learn_network_read` keeps the network for a program in C, which
gets a number for it as from `elisa_learn_network_own` below. A file that does not fit is
refused, and the message says which layer and part of it. The reader calls the standard
library's JSON parser, so an Elisa program grants it `can Global{Read,Write}`.

The library can also own the network. A program then holds a number for it and
asks where the arrays are:

```c
uint64_t handle, former, found[4];
elisa_learn_network_own(counts, 12, cells, size, &handle, 1);   /* copies both arrays */
elisa_learn_network_lend(handle, found, 4);                     /* counts, their number, cells, their number */
elisa_learn_network_remember(handle, 2, &former, 1);            /* moments for Adam from now on */
elisa_learn_network_disown(former);                             /* where the cells were before */
elisa_learn_network_disown(handle);
```

`remember` moves the cells, so ask again where they are. The former ones stay
readable until `former` is disowned. Ask again too after the network has learned
on a device: `lend` brings back what it learned there. In Elisa an `OwnedNetwork`
of [`owned_network.elisa`](../src/networks/owned_network.elisa) owns the arrays
itself, and is freed with the block that holds it.
[`owned_copies.elisa`](../src/networks/owned_copies.elisa) makes such networks from
others: a population of new networks or of copies, one network of it by itself, the
same networks for another batch or with other time constants, and those that a
checkpoint holds. [`populations.elisa`](../tests/networks/populations.elisa) uses them all.
Networks join a population whatever they have learned by: missing moments start at zero, and each
network keeps its own count of steps. `mismatch` says which network cannot join, and why.
Each then learns as it would alone.
A layer's plan says what its weights start from: `WeightStart.Glorot`, `He` or `Uniform`, which
draw the same numbers from a seed as Python's `initialization`.
[`threads.elisa`](../src/networks/threads.elisa) says how many threads to give networks: ask
`Threads::machine()` once, and `Threads::for_networks` for each size of a chunk.
`DenseNetworks::run` takes a network or a population through a chunk of steps, on
`DenseNetworks::Lesson.Targets`, whose errors it works out, or on `DenseNetworks::Lesson.Signals`, the last layer's
errors as the program has them. `DenseNetworks::Recording.Layer` also keeps the rates of one layer at
every step:

```elisa
network = DenseNetworks::views(&owned)
try DenseNetworks::run(network, rule, inputs[:], DenseNetworks::Lesson.Signals(errors[:]), DenseNetworks::Recording.Layer(0, rates[:]))
```

`DenseNetworks::run_together` of `src/networks/together.elisa` does the same with
networks that each own their memory and share only the batch and the widths. Threads
divide the networks among them. Each learns exactly as it would alone, from the steps
that it has taken itself. In C, `elisa_learn_networks_run` takes the numbers of one or
more networks that the library owns.

`DenseNetworks::advance_coupled` steps a network of two layers as Python's
`TwoLayerGLE` does, under inputs and error signals that stay, and so does `elisa_learn_network_advance_coupled` in C; see
[`coupled.elisa`](../tests/networks/coupled.elisa).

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

In Elisa a `HeldOutScore` of
[`held_out_score.elisa`](../src/networks/held_out_score.elisa) names the measure, the
frames and the labels or numbers they should give. `HeldOutScores::of_networks`
scores networks by themselves, and the handler `ScoresHeldOut` lets
`NetworkFitting::observed` do so after each pass.
[`scored_fit.elisa`](../tests/networks/scored_fit.elisa) is a complete program.

Networks in several places can take one fit together. A handler of `Companions`
([`companions.elisa`](../src/networks/companions.elisa)) then carries the losses
between the places, lets them agree after each pass on how the fit goes on, and
brings all networks to the place that keeps the file of them. Elisa Distributed has
one for the processes of a group. `Alone` is for a fit whose networks are all here.

With the same seed, settings and frames, these networks have the same
weights, state and losses as Python's `MultilayerGLE` on the CPU, bit for bit,
and so has a whole fit.
`extras` gives a layer time constants of its own, fixed or learned, learned
feedback or plasticity, and `elisa_learn_network_place` finds the cells to write
them to. Their checkpoints are files of their own: Python's
`MultilayerGLE.load` does not read them.

A program can also make a network of the layers of others. In Elisa,
`DenseNetworks::chained` puts the layers of several networks one above another,
`layer_of` makes a network of one layer, and `reshaped` gives a layer another
activation or other parts and leaves it all that it has in both forms
([`reshaping.elisa`](../src/networks/reshaping.elisa)). Each answers with a new network that goes on
from what the others have learned, and leaves those as they are. The parts of a
chain must have taken the same steps. For networks that the library owns, C has
`elisa_learn_networks_chain`, `elisa_learn_network_layer` and
`elisa_learn_network_reshape`. `elisa_learn_network_with_batch`, `elisa_learn_network_with_times` and
`elisa_learn_network_resized` make one that takes other batches, has other time constants or has
other neurons in a layer ([`changed_networks.elisa`](../src/interface/changed_networks.elisa)).

`elisa_learn_network_resize` copies a network into one in which a layer has more
neurons, or only some of them. The `elisa_learn_capacity_` functions tell from the
error of each lesson when a hidden layer needs either, as
[`AdaptiveCapacity`](plasticity.md#give-a-network-the-size-it-needs) does;
[`capacity.elisa`](../src/interface/capacity.elisa) is their contract. A program
that finds gradients itself can also let each neuron learn as freely as
[its gradients agree](plasticity.md#learn-freely-where-it-helps), and find how slowly its traces should fade,
with the functions of [`neurons.elisa`](../src/interface/neurons.elisa).
`elisa_learn_adapter_fit`, which `elisa_learn_predictions.h` has, fits one
network to several contexts by gates of their own, as
[`ContextAdapters`](plasticity.md#learn-a-second-task) does;
[`adapters.elisa`](../src/interface/adapters.elisa) is its contract, and
[`adapter_consumer.c`](../tests/interface/adapter_consumer.c) a complete program.

Cells for several networks, one after another, are a population: every call
takes one in place of a network, shares its networks out among threads and
answers one loss for each. The first network's frames come first, then the
second's. The networks share their counts of steps. Where each has trained
apart, `DenseNetworks::gathered` in Elisa and `elisa_learn_networks_gather` in C keep
two more counts for each network after the shared ones, and it goes on
learning as it would alone. For networks behind numbers, `elisa_learn_networks_join`
makes such a population and says which network does not fit, and
`elisa_learn_network_part` takes a copy of one out. A population's files hold those counts too:
`elisa_learn_network_saved_sizes` says how many counts and cells `load` needs for any
file. A population's copy on a GPU goes on in the same way. There the networks share each
layer's learning-rate scale, and those with scales of their own are refused with status 11.
On the processor each learns at its own.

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

A caller who would rather keep a number than the learner's two arrays opens a
block learning: `elisa_learn_block_learning_open` begins one, and
`elisa_learn_block_learning_train` takes it with the network's counts and cells.
Plain blocks and blocks along a curvature may follow each other there. `read` and
`write` copy it as the learner's arrays, and `elisa_learn_device_network_learning_read`
and `elisa_learn_device_network_learning_write` do so for a network's copy on a GPU, so a
training moves between the processor and a GPU in either direction. In Elisa that
is [`HostLearnings`](../src/blocks/host_learning.elisa), and
[`block_learnings.elisa`](../src/interface/block_learnings.elisa) is the contract.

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
`elisa_learn_device_open` answers, given a device's name and the folder where
`make metal`, `make cuda` or `make rocm` put the backend. The name is
`"metal"`, `"cuda"` or `"rocm"` for the default device, or has a number, as in
`"cuda:1"`; `elisa_learn_device_count` says how many there are, and
`elisa_learn_device_works` whether networks can go to an open one.
[`devices.elisa`](../src/interface/devices.elisa) is the contract. The library
then owns the device, its buffers and the loop, so a C or Elisa program trains
there without Python. `"rocm"` takes CUDA's path, but no such device has tested
it. Each call copies the learner to the GPU and back, so let one call take many
passes.

`elisa_learn_blocks_train_detailed` also takes an `ElisaLearnBlockDetails`. Its
`samples` say which part of a larger batch the lessons are, so that a
curvature's probes draw the same noise however the batch is shared out. Its
`device` says how a GPU takes the blocks: which passes, and what its matrix
products read and its tapes keep in half precision, as
[`matrix_precision` and `tape_precision`](block_learning.md#settings) do.

In Elisa, whoever wants to see each block's gradient before it is used handles
the effect of [`block_pause.elisa`](../src/blocks/block_pause.elisa) around
`BlockTraining::train`. The handler may replace the gradient and the losses, or
give the training up. `BlockWatch.Numbers` has every pause bring the gradients to the
handler, wherever they are, and take them back as it leaves them, which is how several
machines add up theirs. `Unwatched` is the handler that does nothing. Run
`make test-native-blocks` for an example.

A C program takes part in the same way with an `ElisaLearnBlockPartner`, whose two
functions `elisa_learn_blocks_train_with` and, for a copy on a GPU,
`elisa_learn_device_network_train_with` call: one before a pass and before every block, to ask
whether to go on, and one with the numbers that each block left. A training ends
with the status 12 where what comes back is infinite or not a number.
[`block_partner.elisa`](../src/interface/block_partner.elisa) is the contract.

On Metal the weights are those of `MultilayerGLE.train_blocks`, bit for bit,
except where a `damping_floor` below 0.001 leaves the curvature to the CPU: then
the last bits may differ.
The CPU takes the same steps with its own matrix products. In tests of small
networks its weights stayed within 1e-4 and its losses within 1e-5 of Metal's
after four passes. Rounding grows where a curvature divides a gradient that is
almost nothing, so keep a `step_bound`.

A layer may have time constants of its own, but not learned ones, plasticity or
backward weights.

`elisa_learn_blocks_follow` takes curvature steps on a backend's own trainer, which
its caller made and keeps, so that the networks and their curvature stay on the
device between calls. Metal computes in single
precision, so where a `damping_floor` is below 0.001 the caller lends the curvature
in double precision and the processor keeps and inverts it, while the device runs
and credits the blocks. `elisa_learn_sequences_follow` does the same for separate
sequences, each from rest and at a rate of its own. `elisa_learn_curvature_fold`, `_invert` and `_divide` take
the steps of such a curvature one at a time, for a caller that has gradients of its
own. [`live_blocks.elisa`](../src/interface/live_blocks.elisa) is the contract.

`elisa_learn_network_fit_on` is `elisa_learn_network_fit` on such a device, for a
network or a population, with the same choices: shuffled and repeated frames,
held-out frames, patience, the best network, and a flag to cancel it. Every pass
is one call to the device, after which the network is back in the caller's
arrays. Its layers may have time constants of their own, but not learned ones or
learned feedback. On Metal its losses and weights are those of `fit` on a Python
model there, bit for bit.

`elisa_learn_network_fit_observed_on` adds a place to
`elisa_learn_network_fit_observed`, so that a fit on a device is scored, kept,
resumed and watched just as one on the processor. An `ElisaLearnFitPlace` names
the open device, or a trainer that its caller keeps on a backend, in which case
`runs` says which of the network's cells lie where in the trainer's state, and
feedback and time constants may learn. They may also in `elisa_learn_device_network_fit`,
which fits a network on the copy of it that `elisa_learn_device_network_open` made,
as Python's `fit` does. The place
also takes what the plan and the rule have no room for: the bits of a shuffled
fit's seed above the lowest 64, and `vectorized` for a fit on the processor.
[`device_fits.elisa`](../src/interface/device_fits.elisa) is
the contract, and
[`device_fit_consumer.c`](../tests/interface/device_fit_consumer.c) a program that
compares both devices and resumes a fit on each.

## A network that stays on a GPU

A network that the library owns can be lent to a device, where it runs and learns
from call to call without being copied back and forth. An Elisa program lends an
`OwnedNetwork` that it has handed to `NetworkHandles`:

```elisa
include "src/blocks/device_examples.elisa"

def improved(network: u64, device: uintptr, rule: NetworkRule, blocks: BlockRule, lessons: BlockLessons, losses: mutable view[f64], message: mutable view[u8]) -> void error[BlockError] can[Abort.Panic, Memory.Allocate, Memory.Release, Unsafe.PointerCast, Unsafe.IndirectCall]:
    copy = try DeviceNetworks::lent(network, device, message)
    defer block:
        DeviceNetworks::released(copy)
    can Cancellation with Uncancelled():
        can BlockPauses with Unwatched():
            try DeviceNetworks::trained(DeviceNetworks::lying_at(copy), rule, blocks, lessons, losses, message)
    try DeviceNetworks::brought_back(DeviceNetworks::lying_at(copy), message)
```

`GpuLibrary::open` opens the device. The network's own cells stay as they were until
`brought_back`, or until somebody asks for them by `NetworkHandles::current`.
Whoever writes to them calls `sent`. The curvature and the calibrated boundary stay
with the copy. What else a copy can do is spread over these files:

| File | What the copy does |
| --- | --- |
| [`device_network.elisa`](../src/blocks/device_network.elisa) | runs chunks of steps, learning or not |
| [`device_trials.elisa`](../src/blocks/device_trials.elisa) | answers frames, or says how far it misses or how good it is, and stays as it is |
| [`device_frames.elisa`](../src/blocks/device_frames.elisa) | keeps frames on the device to use them again |
| [`device_learning.elisa`](../src/blocks/device_learning.elisa) | learns in blocks, or from sequences with a rate each |
| [`device_examples.elisa`](../src/blocks/device_examples.elisa) | gathers sequences from examples by their numbers |
| [`device_fitting.elisa`](../src/blocks/device_fitting.elisa) | takes a whole fit, scored and watched |
| [`device_practice.elisa`](../src/blocks/device_practice.elisa) | brings its outputs nearer to any aim that the processor judges |
| [`device_replay.elisa`](../src/prediction/device_replay.elisa) | learns to predict what actions lead to, from a history kept on the device |
| [`copy_rollouts.elisa`](../src/reward/copy_rollouts.elisa) | acts in an environment and learns from the rewards |
| [`device_checkpoint.elisa`](../src/blocks/device_checkpoint.elisa) | saves the network with all that it needs to go on |
| [`lent_copy.elisa`](../src/blocks/lent_copy.elisa) | lends its trainer to a library with work of its own, whose blocks and the copy's may follow one another |

[`GpuTraining`](../src/blocks/gpu_training.elisa) is the network and its copy as one
value, for a program that has no other use for their numbers:

```elisa
training = try GpuTrainings::loaded("model.bin", device, message)
defer block:
    GpuTrainings::released(training)
try DeviceNetworks::trained(GpuTrainings::copy(&training), rule, blocks, lessons, losses, message)
try DeviceNetworks::saved(GpuTrainings::copy(&training), "model.bin", message)
```

`GpuTrainings::made` begins with an `OwnedNetwork`, and `returned` gives it back with
what it learned. The file is one of `BlockCheckpoints` once the copy has learned in
blocks with a curvature or the calibrated boundary, and else one of
`NetworkCheckpoints`. So the processor can go on from it, and the GPU from what the
processor saved. On the same device a training goes on from its file bit for bit as
it would have without, if it takes the same rule.

From C, `elisa_learn_device_network_open` answers a number for the copy, which the
functions of the same prefix take, and those of `elisa_learn_device_replay` for a
history that is kept there. Their contract is spread over
[`device_networks.elisa`](../src/interface/device_networks.elisa),
[`device_trials.elisa`](../src/interface/device_trials.elisa) for answers without learning,
[`device_signals.elisa`](../src/interface/device_signals.elisa) for practice,
[`device_rollouts.elisa`](../src/interface/device_rollouts.elisa),
[`device_replays.elisa`](../src/interface/device_replays.elisa) and
[`lent_copies.elisa`](../src/interface/lent_copies.elisa) for lending the trainer, and
[`device_network_consumer.c`](../tests/interface/device_network_consumer.c) is a complete
program. Python's networks and populations on a GPU are such copies.
