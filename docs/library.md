# The native library

Parts of Elisa Learn can be used without Python: from an Elisa program, or
from any language that can call C. The library holds the ridge learner,
dense networks on the CPU, policies that learn from rewards, models that
predict what actions lead to, the
learning-rate schedules and the evaluation measures.

The ridge learner fits a linear map to rows of features and responses, a few
rows at a time. Learners and networks can stop, save what they have learned,
and carry on later in another process or another language.

Everything else this documentation describes is still called from Python, such as
single steps on a GPU, and learned feedback, plasticity and learned time
constants there.

## Build and test

You need a C compiler and `elisac-stage1`.

```sh
make library                # the library, a static archive and a C header
make test-library PYTHON=   # Elisa and C callers, with no Python at all
make test-without-python    # builds it and tests those callers where Python can neither start nor load
make test-library           # the Elisa and C callers, and the Python binding against both
```

`make library` writes `build/elisa_learn.h`, `build/elisa_learn_networks.h`,
`build/elisa_learn_credit.h`, `build/elisa_learn_policies.h`,
`build/elisa_learn_exploration.h`, `build/elisa_learn_estimation.h`, `build/elisa_learn_mixtures.h`,
`build/elisa_learn_predictions.h`, `build/libelisa_learn.a` and the shared library
that the Python bindings load.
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

`elisa_learn_blocks_follow` takes curvature steps on a backend's own trainer, which
its caller made and keeps, so that the networks and their curvature stay on the
device between calls. Python's `train_blocks` uses it. Metal computes in single
precision, so where a `damping_floor` is below 0.001 the caller lends the curvature
in double precision and the processor keeps and inverts it, while the device runs
and credits the blocks. `elisa_learn_curvature_fold`, `_invert` and `_divide` take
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
feedback and time constants may learn.
Python's `fit` does the latter. [`device_fits.elisa`](../src/interface/device_fits.elisa) is
the contract, and
[`device_fit_consumer.c`](../tests/interface/device_fit_consumer.c) a program that
compares both devices and resumes a fit on each.

## Signals from C

A network can learn from anything that says how much better a little more of each
of its rates would have been, as [`SignalTrainer`](signals.md) does. Run a block,
write the signals, add up the gradients, and step:

```c
#include "elisa_learn_credit.h"

ElisaLearnCreditBlock block = {.dt = 0.1, .tau_m = 0.4, .tau_r = 0.2, .steps = 5, .fresh = 1};
uint64_t lengths[3];                                     /* rates in a row, gradients, gates in a row */
elisa_learn_credit_sizes(counts, 12, lengths, 3);
elisa_learn_credit_run(counts, 12, cells, size, &block, inputs, input_count, NULL, 0, NULL, 0, rates, rate_count);
/* The last layer's rates end the buffer. */
elisa_learn_credit_reverse(counts, 12, cells, size, &block, inputs, input_count, NULL, 0, NULL, 0, rates, rate_count,
                           signals, signal_count, gradients, lengths[1], NULL, 0, NULL, 0);
elisa_learn_credit_step(counts, 12, cells, size, &rule, gradients, lengths[1], rows);
```

`_trace` gives credit by traces, `_run_loop` and `_reverse_loop` are for networks
that read their own outputs back, `_practise` learns from many examples in one
call and `_practise_blocks` from many blocks of steps, and `_follow` moves one network slowly toward another.
[`elisa_learn_credit.elisa`](../src/interface/elisa_learn_credit.elisa) is the
contract, and [`credit_consumer.c`](../tests/interface/credit_consumer.c) a
complete program.

## Policies from C

A policy chooses actions in several environments at once and learns from their
rewards, however late they come. It copies a network, which may be new or
trained, and is three arrays that you own:

```c
#include "elisa_learn_policies.h"

/* 16 environments, 2 actions and 1 critic, reading layer 0, which rewards teach too. */
size_t length = elisa_learn_policy_counts(2, 16);        /* for a network of 2 layers */
uint64_t *counts = calloc(length, sizeof *counts), cells, values;
elisa_learn_policy_describe(counts, length, network_counts, 12, 16, 2, 1, 0, 1);
elisa_learn_policy_sizes(counts, length, &cells, 1, &values, 1);
float *state = malloc(cells * sizeof *state);
double *heads = malloc(values * sizeof *heads);

ElisaLearnPolicyRule rule = {.dt = 0.125, .tau_m = 0.125, .tau_r = 0.125, .actor_rate = 0.05,
                             .actor_decay = 0.9, .hidden_rate = 0.01, .hidden_decay = 0.9};
double critic[] = {0.9, 0.9, 0.01, 1};                   /* discount, trace decay, learning rate, weight */
elisa_learn_policy_begin(counts, length, state, cells, heads, values, network_counts, 12,
                         network_cells, network_size, &rule, critic, 4, 1);

uint32_t actions[16];
elisa_learn_policy_act(counts, length, state, cells, heads, values, seen, 32, 1, actions, 16);
elisa_learn_policy_learn(counts, length, state, cells, heads, values, rewards, 16, NULL, 0,
                         ended, 16, seen, 32, 1, actions, 16);
elisa_learn_policy_save(counts, length, state, cells, heads, values, "agent.policy");
```

`learn` credits the actions chosen last and chooses the next ones. Where
`ended` is 1, the observation is the first of a new episode. A checkpoint also
keeps the actions that wait for a reward, so a resumed policy goes on exactly
as if it had never stopped.

[`elisa_learn_policies.elisa`](../src/interface/elisa_learn_policies.elisa) is
the contract, and [`policy_consumer.c`](../tests/interface/policy_consumer.c)
a complete program. Elisa programs include
`src/reward/policy_checkpoint.elisa` and lend `PolicyLearner` its arrays.
`elisa_learn_policy_practise` takes many turns in one call, in which a function
of yours or a recording [answers the actions](environments.md#from-a-simulator).
In Python, [`BatchActorCritic`](delayed_rewards.md#step-many-environments-in-one-call)
is the binding, so a checkout needs `make library`.

### One environment at a time

Where the environments take turns, or their networks differ in what they have
seen, `elisa_learn_actor_choose` and `_reward`, in the same header, choose and
learn for one of them. Each environment has a network of its own, which stays
yours: a population of networks with one row, as
[`elisa_learn_networks.elisa`](../src/interface/elisa_learn_networks.elisa)
describes, to all of which `_begin` gives what the first has learned.

```c
/* 3 environments, 2 actions and 1 critic, reading layer 0, which rewards teach too. */
ElisaLearnActorPlan plan = {.environments = 3, .actions = 2, .critics = 1, .layer = 0, .taught = 1};
size_t length = elisa_learn_actor_counts(3);
uint64_t *counts = calloc(length, sizeof *counts), cells, values;
elisa_learn_actor_describe(counts, length, network_counts, 12, &plan);
elisa_learn_actor_sizes(counts, length, &cells, 1, &values, 1);
float *traces = malloc(cells * sizeof *traces);
double *heads = malloc(values * sizeof *heads);
elisa_learn_actor_begin(network_counts, 12, network_cells, 3 * network_size, counts, length, traces, cells,
                        heads, values, &rule, critic, 4, 1);

uint32_t menu[] = {0, 1}, action;                        /* what can be done now */
elisa_learn_actor_choose(network_counts, 12, network_cells, 3 * network_size, counts, length, traces, cells,
                         heads, values, 0, seen, 2, menu, 2, NULL, 0, 1, &action, 1);
elisa_learn_actor_reward(network_counts, 12, network_cells, 3 * network_size, counts, length, traces, cells,
                         heads, values, 0, &reward, 1, 1.0, 0, following, 2, 1, &error, 1);
```

After a reward the next `choose` takes no observation, since the actor has seen
the one that followed. The menu can change from one choice to the next, a
reward can take any share of a step, and the actor can watch, rest or learn
from errors that another learner found.
[`actors.elisa`](../src/interface/actors.elisa) is the contract, and
[`actor_consumer.c`](../tests/interface/actor_consumer.c) a complete program.
In Python, [`ActorCritic`](delayed_rewards.md) keeps the same arrays.

### How reward may turn out

`elisa_learn_quantile_learn`, `_values` and `_choose` teach a network how all the
reward to come may turn out for each action, from transitions seen just now or
long ago, and choose by the average, the worst outcomes or the best. The critic is
two networks of yours, the second of which follows the first slowly, and 627
doubles of random numbers. [`quantiles.elisa`](../src/interface/quantiles.elisa)
is the contract, and
[`quantile_consumer.c`](../tests/interface/quantile_consumer.c) a complete program.
In Python it is [`QuantileCritic`](rollouts.md#know-more-than-the-average).

## Exploration from C

A bandit is one array of doubles, which holds its random numbers too:

```c
#include "elisa_learn_exploration.h"

uint64_t size = elisa_learn_bandit_cells(4, 0);          /* 4 options without a context */
double *bandit = malloc(size * sizeof *bandit);
ElisaLearnBanditRule rule = {.discount = 1, .cost_limit = INFINITY, .confidence = 2, .kind = 1};   /* UCB */
elisa_learn_bandit_begin(bandit, size, 4, 0, &rule, 0);

uint32_t option;
elisa_learn_bandit_choose(bandit, size, NULL, 0, NULL, 0, &option, 1);
elisa_learn_bandit_learn(bandit, size, option, reward, cost, NULL, 0);
```

The same header has Thompson sampling, linear bandits, whole tables of outcomes,
checkpoints, exploration rates, learning progress, expected information and
rewards for finding out. The contracts are
[`bandits.elisa`](../src/interface/bandits.elisa) and
[`curiosity.elisa`](../src/interface/curiosity.elisa), and
[`exploration_consumer.c`](../tests/interface/exploration_consumer.c) is a
complete program. In Python, [`elisa_learn.exploration`](exploration.md) works on
the same arrays with the same code.

## Estimation from C

`elisa_learn_estimation.h` follows states that cannot be seen outright: which of a
few situations one is in, numbers that move in nearly straight lines (one step
or a whole sequence at a time, and smoothing), weighted guesses, and the trust
in several estimators. It also has noise estimates, change detection,
calibration and least squares of least norm. A belief is an array of doubles:

```c
#include "elisa_learn_estimation.h"

double belief[] = {0, 0, 10, 0, 0, 10};   /* a mean of 2 numbers and its covariance */
double score;
elisa_learn_kalman_predict(belief, 6, transition, 4, noise, 4, NULL, 0, NULL, 0);
elisa_learn_kalman_correct(belief, 6, observation, 2, doubt, 1, &reading, 1, &score, 1);
```

A call that is refused leaves the belief as it was. The contracts are
[`following.elisa`](../src/interface/following.elisa) and
[`watching.elisa`](../src/interface/watching.elisa), and
[`estimation_consumer.c`](../tests/interface/estimation_consumer.c) is a complete
program.

## Experts from C

A mixture sends each row to a few of many networks, chosen by a router. Both
the router and the experts are networks of `elisa_learn_networks.h`:

```c
#include "elisa_learn_mixtures.h"

#define MIXTURE router_counts, router_count, router_cells, router_size, expert_counts, expert_count, \
                expert_cells, experts * expert_size, state, lengths[0], choices, lengths[1], cells, lengths[2]

elisa_learn_mixture_sizes(router_counts, router_count, expert_counts, expert_count, 2, lengths, 3);
/* ... allocate double state[], uint32_t choices[] and float cells[] ... */
elisa_learn_mixture_begin(MIXTURE, 2, &rule, NULL, 0);                /* two experts answer each row */

elisa_learn_mixture_answer(MIXTURE, threads, inputs, input_count, 0, answers, answer_count);
elisa_learn_mixture_learn(MIXTURE, &step, signals, answer_count, NULL, 0);
```

The contract is [`elisa_learn_mixtures.elisa`](../src/interface/elisa_learn_mixtures.elisa),
and [`mixture_consumer.c`](../tests/interface/mixture_consumer.c) is a complete
program. From Python, `elisa_learn.networks.MixtureLearner` does the same with
the same results as `ExpertNetwork`, which also takes experts of different
shapes and mixtures as experts:

```python
from elisa_learn.networks import DenseNetwork, DensePopulation, MixtureLearner

router = DenseNetwork(64, (8, 4), ("linear",), seed=1)
experts = DensePopulation(4, 1, (8, 32, 2), ("tanh", "linear"), seed=2)
mixture = MixtureLearner(router, experts, keep=2)
answers = mixture.rows(inputs)
mixture.learn(0.05, signals)
```

Instead of `answer` and `learn`, `elisa_learn_mixture_compete` lets the experts
compete for each row, and says after a lesson whether to take one out or to add
one. What it goes by is one array, from `elisa_learn_specialists_begin`.
`elisa_learn_mixture_regroup` makes the change, in the arrays of a mixture
described for that many experts. `CompetingMixture` does both from Python, with
the same results as [`SpecialisingExperts`](experts.md#let-them-find-their-own-specialities).

`elisa_learn_turns_begin` and the functions beside it follow
[learners that take turns](experts.md#learners-that-take-turns): who acts, how
long the others have slept, what is left of their activity when they wake, and
which of them still learn from what comes. The learners and whoever chooses
among them are yours.
[`turn_consumer.c`](../tests/interface/turn_consumer.c) shows every call.

## Learning from whole rollouts

`elisa_learn_rollout_start`, `_step` and `_learn`, in `elisa_learn_policies.h`,
teach a network to act from everything that happened over some steps, as
[`PolicyTrainer`](rollouts.md) does, with the same results. The network stays
yours and stays a network: predict with it or save it as before. The record of
the rollout is three more arrays, which can be saved in the middle of a rollout
and moved to arrays with more room when they are full, or with less when they
are not.

[`rollouts.elisa`](../src/interface/rollouts.elisa) is the contract, and
[`rollout_consumer.c`](../tests/interface/rollout_consumer.c) a complete
program. In Python, `RolloutLearner` does it for a `DenseNetwork`:

```python
from elisa_learn.networks import DenseNetwork, RolloutLearner

network = DenseNetwork(64, (2, 16, 3), ("tanh", "linear"), optimizer="adam")   # 2 actions and a guess
learner = RolloutLearner(network, dt=0.1, tau_m=0.1, tau_r=0.1)
actions = learner.start(first_observations)
for _ in range(8):
    actions = learner.step(rewards, observations, ended)
report = learner.learn(0.02)
```

## Predictions from C

A successor predictor is a network whose last layer has a group of features for
each action. It learns from the action that was taken and what came of it, as
[`SuccessorPredictor`](predictive_learning.md) does on the CPU, with the same
results:

```c
#include "elisa_learn_predictions.h"

uint64_t widths[] = {2, 16}, counts[12];                 /* observations of 2, 16 hidden neurons */
elisa_learn_successor_describe(counts, 12, 4, widths, 2, 3 * 2, 2);  /* 3 actions, 2 features */
size_t size = elisa_learn_network_cells(counts, 12);
float *cells = malloc(size * sizeof *cells);
elisa_learn_successor_begin(counts, 12, cells, size, 0.1, 1);

ElisaLearnSuccessorRule rule = {.dt = 0.1, .tau_m = 0.3, .tau_r = 0.2, .eta = 0.01, .adam = 1,
                                .momentum = 0.9, .second_decay = 0.999, .epsilon = 1e-8};
ElisaLearnSuccessorPlan plan = {.features = 2, .actions = 3, .block = 8, .passes = 1, .start = 1};
elisa_learn_successor_learn(counts, 12, cells, size, &rule, &plan, seen, 64, actions, 32, features, 64,
                            NULL, 0, NULL, 0, NULL, 0, NULL, 0, NULL, 0, &loss, 1);
```

In place of features, `learn` takes events: which one of several things came
true. `elisa_learn_successor_chances` then turns a forecast into probabilities,
as [`OutcomeSuccessor`](outcome_successors.md) does. Save the network with
`elisa_learn_network_save`.

To plan ahead, `elisa_learn_successor_imagine` moves copies of the network's
state on by one observation each, all in one call, while the network stays
where it is. `elisa_learn_search_offer` takes the scores you give the
candidates of one round and answers which of them to follow next, as
[`SuccessorPlanner`](successor_planning.md) does.

A correction learns, while an agent acts, what a trained predictor gets wrong,
and says how sure it is. It is two arrays that you own. In Python,
[`SuccessorAdapter`](continual_adaptation.md) holds one, and its `save` writes
a file that `elisa_learn_correction_load` reads. With one correction for each
context an agent may be in, `elisa_learn_context_observe` works out which holds,
and `elisa_learn_context_spread` which action would tell, as
[`SuccessorContextFilter`](context_recognition.md) does.

A [`WorldModel`](world_models.md) learns how a world goes on that is seen in
part and now and then. From C it is a network and one array of doubles.
`elisa_learn_world_learn` takes a block of experience, `_predict`, `_correct` and
`_belief` follow one world, and `_imagine` says where several plans would lead.
The results are the same as in Python, bit for bit unless the model has several
`parts`, its possible outcomes of a step:

```c
ElisaLearnWorldShape shape = {.features = 1, .state = 4, .actions = 2, .floor = 1e-3, .withhold = 0.2};
elisa_learn_world_widths(&shape, widths, 2);             /* the inputs and outputs its network needs */
size_t kept = elisa_learn_world_memory(counts, count, &shape);
elisa_learn_world_begin(counts, count, cells, size, memory, kept, &shape);
elisa_learn_world_predict(counts, count, cells, size, memory, kept, &rule, &choice, 1, NULL, 0, 1.0);
elisa_learn_world_belief(counts, count, cells, size, memory, kept, means, 1, variances, 1);
```

`elisa_learn_plans_draw` and `elisa_learn_plans_learn` search for the best plan
round by round, as `BeliefPlanner` does. Score the plans yourself, or let
`elisa_learn_plans_score` weigh what one or several models expect of them.
`elisa_learn_world_plan` does it all with one model. The `elisa_learn_goal_`
functions propose actions toward a goal, measure how far codes are from it, and
turn a way that worked into examples.

A [`PredictiveHierarchy`](world_models.md#explain-what-is-seen) is an array of
counts and one of floats here. `elisa_learn_hierarchy_see` finds what lies behind
the rows it is given, `_learn` makes its predictions miss less, and `_complete`
fills in what was not seen.

[`successors.elisa`](../src/interface/successors.elisa),
[`searches.elisa`](../src/interface/searches.elisa),
[`corrections.elisa`](../src/interface/corrections.elisa),
[`contexts.elisa`](../src/interface/contexts.elisa),
[`worlds.elisa`](../src/interface/worlds.elisa),
[`plans.elisa`](../src/interface/plans.elisa),
[`goals.elisa`](../src/interface/goals.elisa) and
[`hierarchies.elisa`](../src/interface/hierarchies.elisa) are the contracts,
and [`prediction_consumer.c`](../tests/interface/prediction_consumer.c),
[`search_consumer.c`](../tests/interface/search_consumer.c),
[`correction_consumer.c`](../tests/interface/correction_consumer.c),
[`context_consumer.c`](../tests/interface/context_consumer.c),
[`world_consumer.c`](../tests/interface/world_consumer.c) and
[`hierarchy_consumer.c`](../tests/interface/hierarchy_consumer.c) complete
programs. Python calls the same code through its CPU module, where a call
costs less than one through the shared library.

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

`MultilayerGLE.fit` and `GLEPopulation.fit` make the same call, on the CPU and on
a GPU. The library then runs the loop, scores a `HeldOutScore` and writes `checkpoint` and
`resume` files itself. It calls back into Python only for a `callback`, for a
`score` or schedule of your own, for `reduce_on_plateau` and for `verbose=True`,
and it does so on the thread that called `fit`. What a callback raises ends the
fit after that pass and comes out of `fit`. Python runs the loop itself for
subclasses, on the CPU with `vectorized=True`, on a GPU when its phases are
profiled, and for a seed past 128 bits. The results are the same either way.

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
