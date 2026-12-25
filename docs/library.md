# The native library

Elisa Learn can be used without Python: from an Elisa program, or from any
language that can call C. The library holds the ridge learner, dense networks on
the CPU and on a GPU, learning from signals and from rewards, models that predict
what actions lead to, experts that divide work, estimation, exploration,
learning-rate schedules and evaluation measures.

The ridge learner fits a linear map to rows of features and responses, a few
rows at a time. How the rows are divided into calls does not change a bit of the
result. Learners and networks can stop, save what they have learned,
and carry on later in another process or another language.

Some of what this documentation describes still needs Python, mostly on a GPU:
single steps, policies and signals of networks that live there, and layers there
whose feedback or time constants learn.

## Build and test

You need a C compiler and `elisac-stage1`.

```sh
make library                # the library, a static archive and a C header
make test-library PYTHON=   # Elisa and C callers, with no Python at all
make test-without-python    # builds it and tests those callers where Python can neither start nor load
make test-library           # the Elisa and C callers, and the Python binding against both
make python-free-build      # builds and tests as root in a folder that holds no Python at all
make python-free-run        # runs there what was built outside, without any compiler
```

The last two need Debian or Ubuntu. Building needs `make`, a C compiler and the
Elisa compiler, which needs LLVM 23 with `clang` and `lld`. Building that
compiler itself also needs `llvm-23-dev`, which brings Python with it. A program
that uses the library needs none of these.

`make library` writes `build/elisa_learn.h`, `build/elisa_learn_networks.h`,
`build/elisa_learn_credit.h`, `build/elisa_learn_policies.h`,
`build/elisa_learn_exploration.h`, `build/elisa_learn_estimation.h`, `build/elisa_learn_mixtures.h`, `build/elisa_learn_objectives.h`,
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

A learner drops what rounding takes from its numbers at every row, unless
`elisa_learn_ridge_rounded_cells` and `elisa_learn_ridge_begin_rounded` make one
that keeps it. [What rounding takes](estimation.md#what-rounding-takes) says when
that is worth its time.

Check every returned status. The comment at the top of `elisa_learn.elisa`
is the contract: who owns what, what may overlap, which calls may run at the
same time, how to cancel an update, and what a new version may change.
[`ridge_consumer.c`](../tests/interface/ridge_consumer.c) is a complete
program.

### While a call runs your functions

Some calls ask functions of yours before they are done: a watcher, a judge, a listener
or an environment. Such a function may use the library, also through the number that
the call around it works with, as far as this table goes.

| While this runs | your function may | and may not, status 56 |
|---|---|---|
| training in blocks on a device (`elisa_learn_device_network_train`, `_train_each`, `_train_examples`) | read the network, answer and judge with the copy, save it, read and replace the gradient and the boundary, scale a layer's rate | train, fit or run the copy, let it rest, send to it, have it remember moments |
| practice on a device's copy (`elisa_learn_device_network_rollout_practise`) | read the network | the same |
| a fit on a device's copy (`elisa_learn_device_network_fit`) | also run, train and rest the copy, and change the network | have the copy remember moments |
| `elisa_learn_curious_reward_by`, `elisa_learn_regulator_observe_by`, `_lesson_by` and `_judge_by`, `elisa_learn_share_chooser_choose_by`, `elisa_learn_progress_judge_by` | read the learner and the record of progress | teach, weigh or close either of them |
| `elisa_learn_agent_practise` | read and save the actor, read its networks | let the actor see, choose, learn or fade, or close it; run, change, extend or free one of its networks, or copy it to a device |
| `elisa_learn_planner_plan`, `elisa_learn_planner_score` | read the planner's rule and trust | plan with it, change, weigh or close it |

What is refused changes nothing. `elisa_learn_running_call` names the call that is in the
way, as `message` does for a copy. `elisa_learn_device_network_close` cannot refuse: it
closes the copy once the outermost call is over. In a fit, what the copy itself learned
between two passes counts after `elisa_learn_device_network_bring_back`.

A call that takes arrays knows no number to guard. While `elisa_learn_network_fit_observed`,
`elisa_learn_rollout_practise`, `elisa_learn_rollout_practise_by_traces`,
`elisa_learn_successor_plan_heard` or `elisa_learn_outcome_plan` works on the cells that
`elisa_learn_network_lend` answered, do not call `elisa_learn_network_remember` or
`elisa_learn_network_disown` for that network: they move or free those cells. What
`elisa_learn_networks_run` or `elisa_learn_successor_learn` teaches the network between
two passes of a fit counts for the passes that follow.

In Elisa the compiler sees to this for whoever holds the value itself. A static handler
that borrows the owner of the running call is refused, unless the program says
`can Unsafe.Alias`. In Python the refusal is a `RuntimeError` that names the call.

## Networks from C

[Networks](native_networks.md) are described, trained, scored, saved and run with
`elisa_learn_networks.h`, on the CPU or a GPU, a step, a block or a whole fit at a
time.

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
that read their own outputs back. `elisa_learn_signal_trainer_open` makes a trainer
that the library owns, and `elisa_learn_signal_run_open` the memory of one block, so
that several blocks can wait for their signals at once. `_practise` learns from many examples in one
call, `_practise_blocks` from many blocks of steps and `_practise_loop` from those
of a network that reads its own outputs, until a flag cancels it, and
`_follow` moves one network slowly toward another. `_practise_device` takes the
blocks on a GPU that `elisa_learn_device_open` opened, each from rest, and
`elisa_learn_device_network_practise` on a copy that is there already.
[`elisa_learn_credit.elisa`](../src/interface/elisa_learn_credit.elisa) is the
contract, and [`credit_consumer.c`](../tests/interface/credit_consumer.c) a
complete program.

## Objectives from C

`elisa_learn_objectives.h` turns common aims into such signals. Say what to aim at
and what to compare the rates with:

```c
#include "elisa_learn_objectives.h"

ElisaLearnObjective aims[2] = {{.kind = 1, .weight = 1}, {.kind = 8, .weight = 0.1, .floor = 1}};  /* error, variety */
ElisaLearnObjectiveInputs inputs = {.targets = targets, .target_count = rate_count};
double losses[2], sizes[2], total;
uint64_t failed;
elisa_learn_objectives_add(aims, 2, NULL, &inputs, rates, rate_count, 4, 8, signals, rate_count, scratch, rate_count,
                           losses, 2, sizes, 2, &total, 1, &failed, 1);        /* rows of 4 rates, 8 rows a step */
```

An `ElisaLearnOwnObjectives` in place of `NULL` lets a function of yours be one of them.
[`elisa_learn_objectives.elisa`](../src/interface/elisa_learn_objectives.elisa) lists
the kinds and what each reads, and
[`objective_consumer.c`](../tests/interface/objective_consumer.c) is a complete
program.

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
a complete program. The functions `elisa_learn_owned_policy_*` keep a policy for you: `_open`
answers a number for it, and `_lend` tells where the three arrays are that the calls above take.
In Elisa, `OwnedPolicies::made` of [`owned_policy.elisa`](../src/reward/owned_policy.elisa) makes one
that holds its own memory, and `OwnedValues` lends, copies, saves and loads it.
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
The library can also own the actor. `elisa_learn_agent_begin` makes one in one call, and
`elisa_learn_agent_open` takes over a copy of the three arrays. Both write a number for it, `_lend` says where they are now, for
all the functions above, and `_save`, `_load` and `_close` take the number. In
Python, [`ActorCritic`](delayed_rewards.md) holds such a number.

### How reward may turn out

`elisa_learn_quantile_learn`, `_values` and `_choose` teach a network how all the
reward to come may turn out for each action, from transitions seen just now or
long ago, and choose by the average, the worst outcomes or the best. The critic is
two networks of yours, the second of which follows the first slowly, and 627
doubles of random numbers. [`quantiles.elisa`](../src/interface/quantiles.elisa)
is the contract, and
[`quantile_consumer.c`](../tests/interface/quantile_consumer.c) a complete program.
In Elisa, `QuantileLearners` of [`quantile_learner.elisa`](../src/reward/quantile_learner.elisa)
makes a critic that holds both networks and the random numbers itself, and `QuantileCheckpoints`
keeps it in one file ([`quantile_learner.elisa`](../tests/reinforcement/quantile_learner.elisa)).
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
checkpoints, exploration rates, learning progress and how large a step it calls
for, expected information and
rewards for finding out. The contracts are
[`bandits.elisa`](../src/interface/bandits.elisa) and
[`curiosity.elisa`](../src/interface/curiosity.elisa), and
[`exploration_consumer.c`](../tests/interface/exploration_consumer.c) is a
complete program. In Python, [`elisa_learn.exploration`](exploration.md) works on
the same arrays with the same code.

In Elisa, `OwnedBandits::made` of
[`owned_bandits.elisa`](../src/exploration/owned_bandits.elisa) makes a bandit that holds its
own memory:

```elisa
owned: mutable Owned[BanditLearner] = try OwnedBandits::made(rule, 5)
bandit = OwnedValues::lent[BanditLearner](&owned)      # what every function of BanditLearners takes
option = try BanditLearners::choose(bandit, context[:], allowed[:])
try BanditLearners::learn(bandit, option.u64(), reward, cost, context[:])
try OwnedValues::save[BanditLearner](&owned, "bandit")
again = try OwnedValues::load[BanditLearner]("bandit")
```

`Owned` of [`owned_values.elisa`](../src/handles/owned_values.elisa) does this for every kind
of value that implements `LiesInArrays`, also for one of your own.
`OwnedDrives` of [`owned_drives.elisa`](../src/exploration/owned_drives.elisa) makes an
exploration rate and the rewards for what is found out in one context, as
[`drives.elisa`](../tests/exploration/drives.elisa) shows.

## Estimation from C

`elisa_learn_estimation.h` follows states that cannot be seen outright: which of a
few situations one is in, numbers that move in nearly straight lines (one step
or a whole sequence at a time), weighted guesses, and the trust in several
estimators. It also has noise estimates, change detection,
calibration and least squares of least norm. A belief is an array of doubles:

```c
#include "elisa_learn_estimation.h"

double belief[] = {0, 0, 10, 0, 0, 10};   /* a mean of 2 numbers and its covariance */
double score;
elisa_learn_kalman_predict(belief, 6, transition, 4, noise, 4, NULL, 0, NULL, 0);
elisa_learn_kalman_correct(belief, 6, observation, 2, doubt, 1, &reading, 1, &score, 1);
```

A track keeps every step beside the belief, so that `elisa_learn_track_smooth`
can say what each state was given all that came after it. Its steps may differ
in length and matrices, and the caller may move the state itself:

```c
uint64_t length = elisa_learn_track_cells(2, 1000);     /* room for 1000 steps */
double *track = calloc(length, sizeof *track);
elisa_learn_track_begin(track, length, 1000, mean, 2, covariance, 4);
elisa_learn_track_predict(track, length, transition, 4, noise, 4, elapsed, NULL, 0, NULL, 0);
elisa_learn_track_correct(track, length, observation, 2, doubt, 1, &reading, 1, NULL, 0, &score, 1);
```

The library can also keep the belief itself. It then makes room for further steps, and a program
holds a number for it:

```c
uint64_t state;
elisa_learn_followed_state_open(mean, 2, covariance, 4, &state, 1);
elisa_learn_followed_state_predict(state, transition, 4, noise, 4, elapsed, NULL, 0, NULL, 0);
elisa_learn_followed_state_correct(state, observation, 2, doubt, 1, &reading, 1, NULL, 0, &score, 1);
elisa_learn_followed_state_save(state, "track");
elisa_learn_followed_state_close(state);
```

`elisa_learn_followed_situation_*` do so for situations, `elisa_learn_guess_cloud_*` for
weighted guesses, which functions of the program's own move and weigh, and
`elisa_learn_estimator_trust_*` for the trust in estimators of its own. Python's estimators are
these.

A call that is refused leaves the belief as it was. The contracts are
[`following.elisa`](../src/interface/following.elisa),
[`tracking.elisa`](../src/interface/tracking.elisa),
[`followed_beliefs.elisa`](../src/interface/followed_beliefs.elisa),
[`guessed_beliefs.elisa`](../src/interface/guessed_beliefs.elisa) and
[`watching.elisa`](../src/interface/watching.elisa).
[`estimation_consumer.c`](../tests/interface/estimation_consumer.c) and
[`estimator_consumer.c`](../tests/interface/estimator_consumer.c) are complete
programs.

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

`elisa_learn_mixture_practise` goes through many examples in one call, batch after
batch, by an aim that compares each row's answer with its targets. With `exploring`
each row's loss also teaches the router whom to choose.

Experts of one shape share one set of counts. Where they differ in depth or
width, `expert_counts` has a set for each, one after another, and their cells
follow each other in the same order.

The contract is [`elisa_learn_mixtures.elisa`](../src/interface/elisa_learn_mixtures.elisa),
and [`mixture_consumer.c`](../tests/interface/mixture_consumer.c) is a complete
program. In Python, [`ExpertNetwork`](experts.md) does the same, and also takes
mixtures as experts.

Instead of `answer` and `learn`, `elisa_learn_mixture_compete` lets the experts
compete for each row, and says after a lesson whether to take one out or to add
one. What it goes by is one array, from `elisa_learn_specialists_begin`.
`elisa_learn_mixture_regroup` makes the change, in the arrays of a mixture
described for that many experts. `elisa_learn_mixture_contend` goes through many
examples and returns whenever there is a change to make. In Python,
[`SpecialisingExperts`](experts.md#let-them-find-their-own-specialities) does all of it.

In Elisa, `ExpertMixtures::specialise` of
[`specialising.elisa`](../src/experts/mixtures/specialising.elisa) does all of it with a mixture
that holds its own memory, and `OwnedMixtures` of
[`owned_checkpoint.elisa`](../src/experts/mixtures/owned_checkpoint.elisa) keeps one in a file
with its networks, however many experts it has by then.
[`specialising.elisa`](../tests/experts/specialising.elisa) goes from two experts to as many as
the task needs.
`ExpertMixtures::with_rows` gives a mixture room for answers to more rows, and
[`single_steps.elisa`](../tests/experts/single_steps.elisa) teaches one a step at a time.

An expert may be a mixture itself. The functions that begin with
`elisa_learn_mixtures_` take a list of them, the whole first, and
`elisa_learn_mixtures_nest` writes what stands for an inner one among the experts.
They also take a step of learning apart: `_answer`, `_credit` and `_reward` as often as
wanted, whose gradients add up until `_step`. `elisa_learn_mixtures_follow` trains one
mixture on many batches whose signals are known beforehand.
[`expert_networks.elisa`](../src/interface/expert_networks.elisa) is their contract,
and [`expert_consumer.c`](../tests/interface/expert_consumer.c) is a complete program.

`elisa_learn_mixture_tree_open` makes a mixture and all that are in it from networks that
the library owns, and one number stands for them. `_lend` writes the list that the calls
above take. `_split`, `_remove` and `_replace` change the experts of any mixture in it,
`_network` answers a copy of an expert's network, and `_save` and `_load` keep everything in
one file.
[`owned_mixtures.elisa`](../src/interface/owned_mixtures.elisa) is the contract, and
[`mixture_tree_consumer.c`](../tests/interface/mixture_tree_consumer.c) a complete program.
Python's `ExpertNetwork` is made of these calls.

`elisa_learn_turns_begin` and the functions beside it follow
[learners that take turns](experts.md#learners-that-take-turns): who acts, how
long the others have slept, what is left of their activity when they wake, and
which of them still learn from what comes. The learners and whoever chooses
among them are yours.

`elisa_learn_teams_begin` and the functions beside it are the whole team. You give it
callbacks that say how each learner chooses, learns and rests, and it calls them in
the right order. Python's `ExpertTeam` is made of these calls.
`elisa_learn_owned_team_open` has the library keep the team's record, and `_lend` says where it is.
[`turn_consumer.c`](../tests/interface/turn_consumer.c) shows every call.
In Elisa your answer to the effect `Learners` takes the place of the callbacks, and `OwnedTeams` of
[`owned_teams.elisa`](../src/experts/owned_teams.elisa) makes a team that holds its own memory,
and the record that says when a team needs another expert, as
[`owned_teams.elisa`](../tests/experts/owned_teams.elisa) shows.

Where the experts and the router are all actors that the library owns,
`elisa_learn_actor_teams_choose` and `elisa_learn_actor_teams_reward` take a whole turn
in one call, without callbacks.

## Learning from whole rollouts

`elisa_learn_rollout_start`, `_step` and `_learn`, in `elisa_learn_policies.h`,
teach a network to act from everything that happened over some steps, as
[`PolicyTrainer`](rollouts.md) does, with the same results. The network stays
yours and stays a network: predict with it or save it as before. The record of
the rollout is three more arrays, which can be saved in the middle of a rollout
and moved to arrays with more room when they are full, or with less when they
are not. `_practise_device` acts and learns with the network on a GPU that
`elisa_learn_device_open` opened, and `elisa_learn_device_network_rollout_practise`
and `_learn` with a copy that is there already.

The functions `elisa_learn_owned_rollout_*` keep the record for you, by a number that
`_open` answers, and find room for rollouts of any length. In Elisa, `OwnedRollouts` of
[`owned_rollout.elisa`](../src/reward/owned_rollout.elisa) does the same, as
[`own_rollouts.elisa`](../tests/reinforcement/own_rollouts.elisa) shows.

[`rollouts.elisa`](../src/interface/rollouts.elisa) and
[`owned_rollouts.elisa`](../src/interface/owned_rollouts.elisa) are the contract, and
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
true. `elisa_learn_outcomes_index` numbers those events, each a next observation
with its reward and whether it ended the episode, and `elisa_learn_outcomes_encode`
finds the numbers of what followed. `elisa_learn_successor_chances` then turns a forecast into probabilities,
as [`OutcomeSuccessor`](outcome_successors.md) does. Save the network with
`elisa_learn_network_save`.

`elisa_learn_successor_predictor_*` hold such a predictor in the library: its network, time
constants, optimizer and descriptors are one model that is taught, asked and saved as one, as
[`successor_predictor_consumer.c`](../tests/interface/successor_predictor_consumer.c) does. In Elisa
it is `SuccessorPredictors` of `src/prediction/successor_predictor.elisa`, and `SuccessorCheckpoints`
saves the events that actions can lead to as well
([`successor_predictor.elisa`](../tests/prediction/successor_predictor.elisa)).
[`successor_paths.elisa`](../tests/prediction/successor_paths.elisa) teaches one from eight histories
and then looks ahead from a single one: `DenseNetworks::with_batch` gives the search the network that it needs.
`SuccessorPredictor.save` and `load` in Python use the same files. `over` makes a predictor from a network
of your own, and `describe` says what one was made with.

`elisa_learn_device_replay_keep` leaves a whole history on a GPU, and
`elisa_learn_device_replay_train` teaches a network's copy there from batches of it that
are picked by number. [`device_replays.elisa`](../src/interface/device_replays.elisa) is
the contract, and
[`device_replay_consumer.c`](../tests/interface/device_replay_consumer.c) a complete
program.
An Elisa program teaches such a copy from histories of its own with `DeviceLessons::learn` of
[`device_lessons.elisa`](../src/prediction/device_lessons.elisa), which takes the plan and the
targets that `SuccessorLearning::learn` takes on the processor. In C it is
`elisa_learn_device_successor_learn`, which
[`device_lessons.elisa`](../src/interface/device_lessons.elisa) describes.

To plan ahead, `elisa_learn_successor_imagine` moves copies of the network's
state on by one observation each, all in one call, while the network stays
where it is. `elisa_learn_successor_plan` looks for the best path by itself, as
[`SuccessorPlanner`](successor_planning.md) does: it calls your functions to
learn what is possible, what a path is worth and what the network would see. For
a model of your own, `elisa_learn_search_offer` takes the scores you give the
candidates of one round and answers which of them to follow next.

A correction learns, while an agent acts, what a trained predictor gets wrong,
and says how sure it is. It is two arrays, of your own or of one that the library owns:
`elisa_learn_owned_correction_open` makes such a one, `_lend` tells where its arrays are, and
`_make_room` lets more actions learn. Python's
[`SuccessorAdapter`](continual_adaptation.md) is a handle on one, and its `save` writes
a file that both can read. `elisa_learn_correction_follow`
learns from a whole stretch of steps, once there is room for its actions.

In Elisa, `OwnedCorrections::made_for` of
[`owned_corrections.elisa`](../src/prediction/owned_corrections.elisa) makes a correction for a
predictor, which holds its own memory and makes room by itself when another action begins to learn:

```elisa
owned: mutable Owned[Correction] = try OwnedCorrections::made_for(&model, selected[:], CorrectionRule{precision: 1.0, noise: 0.01})
activity = try SuccessorPredictors::activity(&model, 0)      # after the predictor has observed
try Corrections::predict(OwnedValues::lent[Correction](&owned), activity.hidden, activity.rates, actions[:], means[:], variances[:])
try OwnedCorrections::learn(&owned, activity, action, features[:])
try OwnedValues::save[Correction](&owned, "correction")
```

[`owned_corrections.elisa`](../tests/prediction/owned_corrections.elisa) is a complete program.
The files are those of C and Python.

With one correction for each
context an agent may be in, `elisa_learn_context_observe` works out which holds,
and `elisa_learn_context_spread` which action would tell.
`elisa_learn_context_follow` and `elisa_learn_context_probe` ask the corrections
themselves, for a whole stretch of steps at once and in either precision, as
[`SuccessorContextFilter`](context_recognition.md) does. In Elisa, `OwnedContexts::made` of
[`owned_contexts.elisa`](../src/prediction/owned_contexts.elisa) makes the belief, which holds its
own memory, and `ContextFilters` takes it with a view of the corrections, as
[`owned_contexts.elisa`](../tests/prediction/owned_contexts.elisa) shows.

A [`WorldModel`](world_models.md) learns how a world goes on that is seen in
part and now and then. From C it is a network and one array of doubles.
`elisa_learn_world_learn` takes a block of experience, `_predict`, `_correct` and
`_belief` follow one world, `_follow` does so through a recorded stretch, and
`_imagine` says where several plans would lead.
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

The functions `elisa_learn_owned_world_*` keep such a model for you, its network included: `_open` or
`_load` answers a number for it, and `_lend` tells where the three arrays are that the calls above take.
Where the network is one of your own, `elisa_learn_world_record_over` keeps the memory and the rule beside it.

In Elisa, `OwnedWorlds::made` of
[`owned_worlds.elisa`](../src/prediction/owned_worlds.elisa) makes a model that holds its own
memory, its network's too, and `OwnedValues` lends, saves and loads it. One file holds all of
it: the network with its moments, how it runs and learns, whether actions are vectors, and
where the model stands in the world that it follows. `OwnedWorlds::load_parts` reads the two
files that a program has saved with `elisa_learn_network_save` and `elisa_learn_world_save`,
which leave it to you to say how the network runs and learns. [`owned_worlds.elisa`](../tests/models/owned_worlds.elisa) does both.

`elisa_learn_plans_draw` and `elisa_learn_plans_learn` search for the best plan
round by round, as `BeliefPlanner` does. Score the plans yourself, or let
`elisa_learn_plans_score` weigh what one or several models expect of them.
`elisa_learn_world_plan` does it all with one model, and
`elisa_learn_world_plan_with` with several. `elisa_learn_worlds_plan` and
`elisa_learn_worlds_score` also take models of yours, and a judge of yours that says
what a forecast is worth, as functions that they call. The first also writes the best
plan and what each model expects to see on the way. With `elisa_learn_planner_plan` the
library keeps the trust and the random numbers of such a planner, and asks a listener of
yours before each model of each round whether to go on. `elisa_learn_goal_route` finds
actions that lead from one code to another, as `GoalController` does. With
`elisa_learn_goal_route_guided`, functions of yours say what to try, or where it leads,
in place of one of the networks or of both. The
other `elisa_learn_goal_` functions turn a way that worked into examples.

`elisa_learn_contingent_plan` plans while it is not known which of several
hypotheses holds, as
[`ContingentSuccessorPlanner`](successor_planning.md#plan-an-inspection-under-uncertainty)
does: the plan goes on differently after each thing that may be seen. It asks
functions of yours what each hypothesis foresees. `elisa_learn_outcome_plan` takes
successor predictors for the hypotheses, one network for each. It imagines what they
foresee and leaves them as they are. Functions of yours say what can be done, how an
action may turn out and what each network sees then.

Both searches have a second function whose name ends in `_heard`. It also asks a listener
of yours, right before every function that it calls and before it hands over what it found,
and gives up where that says so.

A [`PredictiveHierarchy`](world_models.md#explain-what-is-seen) is an array of
counts and one of floats here. `elisa_learn_hierarchy_see` finds what lies behind
the rows it is given, `_learn` makes its predictions miss less, and `_complete`
fills in what was not seen. In Elisa, `OwnedHierarchies::made` of
[`owned_hierarchies.elisa`](../src/hierarchy/owned_hierarchies.elisa) makes one that holds
its own memory, which `OwnedValues` lends, saves and loads as it does a bandit's, and whose `see`
takes any number of rows. The functions `elisa_learn_owned_hierarchy_*` keep one for you, and
Python's class is a handle on it.

[`successors.elisa`](../src/interface/successors.elisa),
[`searches.elisa`](../src/interface/searches.elisa),
[`corrections.elisa`](../src/interface/corrections.elisa),
[`contexts.elisa`](../src/interface/contexts.elisa),
[`context_filters.elisa`](../src/interface/context_filters.elisa),
[`worlds.elisa`](../src/interface/worlds.elisa),
[`plans.elisa`](../src/interface/plans.elisa),
[`world_plans.elisa`](../src/interface/world_plans.elisa),
[`goals.elisa`](../src/interface/goals.elisa),
[`hierarchies.elisa`](../src/interface/hierarchies.elisa),
[`contingencies.elisa`](../src/interface/contingencies.elisa) and
[`outcomes.elisa`](../src/interface/outcomes.elisa) are the contracts,
and [`prediction_consumer.c`](../tests/interface/prediction_consumer.c),
[`search_consumer.c`](../tests/interface/search_consumer.c),
[`correction_consumer.c`](../tests/interface/correction_consumer.c),
[`context_consumer.c`](../tests/interface/context_consumer.c),
[`world_consumer.c`](../tests/interface/world_consumer.c),
[`hierarchy_consumer.c`](../tests/interface/hierarchy_consumer.c),
[`contingency_consumer.c`](../tests/interface/contingency_consumer.c) and
[`outcome_consumer.c`](../tests/interface/outcome_consumer.c) complete
programs. Python calls the same code through its CPU module, where a call
costs less than one through the shared library.

## From Elisa

Include `src/estimation/owned_ridges.elisa`: `OwnedRidges::made` makes a `RidgeLearner` that
holds its own memory, and `OwnedValues` lends, saves and loads it, as
[`owned_ridges.elisa`](../tests/estimation/owned_ridges.elisa) shows. To lend it two arrays of
yours, include `src/estimation/ridge_checkpoint.elisa`, as
[`ridge_direct.elisa`](../tests/interface/ridge_direct.elisa) does. For networks, include
`src/networks/network_checkpoint.elisa` and lend `DenseNetwork` its arrays;
`src/networks/fitting.elisa` holds `NetworkFitting::fit`. Your own handler of
the effect `Observation` runs between the passes of `NetworkFitting::observed`.
`FitHistories` of `src/networks/fit_history.elisa` holds all that a fit writes: losses,
validation, scores, times, the best pass and its network. It goes on after passes taken
before, and `HistoryCheckpoints` keeps it, as
[`fit_history.elisa`](../tests/networks/fit_history.elisa) shows. From C it is
`elisa_learn_fit_history_*`, which
[`fit_history_consumer.c`](../tests/interface/fit_history_consumer.c) uses.
What learns need not be a network of these: answer the effect `FitLearner` of
`src/networks/learner_fitting.elisa`, as [`learner_fit.elisa`](../tests/networks/learner_fit.elisa)
does for a line through points, and `LearnerFitting::fit` takes the passes with the
same order, best pass and patience. From C that is `elisa_learn_learner_fit`, which
[`observed_fit_consumer.c`](../tests/interface/observed_fit_consumer.c) calls.
The samples to learn from can be a value too. Include `src/samples/sample_checkpoints.elisa`:
`SampleSets` reads a table or draws points, divides them into parts to learn from
and to hold out, and lays them out as the frames of a network. `SampleScales` finds
what makes the features alike, and `SampleCheckpoints` saves both.
[`sample_sets.elisa`](../tests/samples/sample_sets.elisa) goes from a table to a
network that is right about samples it never saw.
To teach a network from signals of your own, include
`src/credit/signal_trainer.elisa`: `SignalTrainers` runs a block, turns signals
at its output into gradients and takes the steps, as
[`signal_trainer.elisa`](../tests/credit/signal_trainer.elisa) shows. The trainer keeps
the settings and the gradients. A `SignalRun` is the memory of one block's rates: use one
for all blocks of a size, `suit` it to another, or keep several while they wait for
their signals. `looping` makes a trainer for a network that reads its own outputs back, and
its runs then keep the inputs with the missing ones filled in. Otherwise your inputs are never copied; give the same block to `forward` and `backward`.
`SignalCheckpoints` of `src/credit/signal_checkpoint.elisa` keeps the trainer in a file,
beside the network's own checkpoint, and a run in another where a block still waits.
Put each lesson of a long loop in a function of its own. The compiler has a fault: a loop
frees nothing that a fallible call returned until the loop's function ends. A plain loop of
lessons for a small `PredictiveEncoder` so grows by about 2.3 KB a lesson, and larger
networks take more. Calls from C or Python do not: 50,000 lessons leave nothing behind.
For an agent that acts, include `src/reward/actor_checkpoint.elisa` and
`src/reward/actor_networks.elisa`. `OwnedActors` makes an actor that owns its
memory, `Actors` chooses and learns, and `ActorCheckpoints` saves and loads it, as
[`owned_actor.elisa`](../tests/reinforcement/owned_actor.elisa) shows.
`CriticSets` of `src/reward/critics.elisa` gives its critics names and says which rewards
each adds up, such as the task's or the agent's own curiosity; `CriticCheckpoints` of
`src/reward/critic_checkpoint.elisa` keeps them, as
[`critics.elisa`](../tests/reinforcement/critics.elisa) shows.
To plan with learned models of a world, include `src/prediction/planner_checkpoint.elisa`.
`WorldPlanners` follows a world with one model or several, trusts each by how well it
expected what came, and searches for the best plan; a model or a score of your own answers
through the effect `PlanJudgement`. `PlannerCheckpoints` keeps the planner, as
[`world_planner.elisa`](../tests/models/world_planner.elisa) shows.
To look for a way to a goal, include `src/prediction/goal_search.elisa`. `RouteSearches`
goes by two models: one proposes what to try from each code, the other foresees where that
leads. `route` takes a network for each. With `route_by`, either may be `RouteModel.Told`,
for which your program answers through the effect `RouteGuidance`, as [`goal_search.elisa`](../tests/models/goal_search.elisa) shows.
To learn the codes that such a search goes by, include
`src/prediction/codes/predictive_encoder.elisa`. `PredictiveEncoders` teaches an encoder by heads
that foresee the next code or infer what was done; what else the codes should be like
answers through the effect `CodeJudgement`. `GoalHabits` of `src/prediction/codes/goal_habits.elisa`
teaches a network to repeat the ways that worked, as
[`predictive_encoder.elisa`](../tests/models/predictive_encoder.elisa) shows.
For an agent's own rewards in any number of contexts, include
`src/exploration/contextual_curiosity.elisa`. It learns from a record of how
errors go in each context, `src/exploration/contextual_progress.elisa`, which
other learners can share. To say yourself how errors go, call the functions
whose names end in `_by` and handle the effect `CourseJudgement`. Include
`src/exploration/horizon_choice.elisa` to learn which of several critics should
teach. [`curiosity.elisa`](../tests/exploration/curiosity.elisa) uses both.
`src/exploration/settings_tuner.elisa` finds which of several named settings works best.
Each decision has a ticket, by which its result is reported whenever it is known, and
`src/exploration/tuner_checkpoint.elisa` keeps the tuner with the decisions that wait, as
[`tuner.elisa`](../tests/exploration/tuner.elisa) shows. A chooser of your own answers
through the effect `SettingChoice`, for a tuner that `SettingsTuners::asking` begins.
To go on learning without losing what is known, include
`src/plasticity/contextual_plasticity.elisa`, which says how large a share of a
step to take in each context, and `src/plasticity/rehearsal_store.elisa`, which
keeps a fair sample of the examples seen.
[`learning_on.elisa`](../tests/plasticity/learning_on.elisa) uses both.
`src/exploration/contextual_checkpoints.elisa` and
`src/plasticity/learning_on_checkpoints.elisa` save and load all of these, as
[`learning_on_checkpoints.elisa`](../tests/plasticity/learning_on_checkpoints.elisa)
shows.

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

`RidgeLearner(2, 1, 1.0, Rounding.KEPT)` keeps what rounding takes from its
numbers, for data [whose features nearly repeat each other](estimation.md#what-rounding-takes).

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
subclasses and layers of your own.
The results are the same either way.

A file for `resume` is written through to the disk after every pass, which takes
some milliseconds on a laptop, as does one for `checkpoint`. That is most of the
time of a fit whose passes are shorter.

## Samples

`elisa_learn_samples_*` scale features, hold samples as frames and average
results, and `elisa_learn_draw_*` draw starting weights, shuffled orders and toy
data sets just as Python's `random` would from the same state.
[`samples.elisa`](../src/interface/samples.elisa) describes them, and
[`sample_consumer.c`](../tests/interface/sample_consumer.c) uses them all. In
Python, `standardize`, `present`, `split` and their neighbours call them.

`elisa_learn_file_*` and `elisa_learn_table_*` read numbers and labels from a file
such as CSV, as `read_csv` does in Python, and `elisa_learn_labels_*` number the
labels by class. [`tables.elisa`](../src/interface/tables.elisa) is the contract.
[`table_consumer.c`](../tests/interface/table_consumer.c) trains a classifier from a
file that way.

`elisa_learn_sample_set_*` do all of this for a data set that the library owns: read or
draw it, divide it, number its classes as another's, turn it into frames and keep it in a
file. `elisa_learn_sample_scale_*` do so for the scale of its features.
[`sample_sets.elisa`](../src/interface/sample_sets.elisa) describes them, and
[`sample_set_consumer.c`](../tests/interface/sample_set_consumer.c) uses them all.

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
