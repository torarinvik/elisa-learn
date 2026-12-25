# Train experts in native code

Elisa programs can train [experts](experts.md) without Python, from one block
of their own to whole teams with a learned choice among them. This page says
which files to include, what the handlers have to do, and what happens when a
step fails. The last part shows the same training [from Python](#from-python).

## A whole team

[`mixtures/owned.elisa`](../src/experts/mixtures/owned.elisa) makes a router and
its experts together with the memory they need, and
[`mixtures/tree.elisa`](../src/experts/mixtures/tree.elisa) teaches them:

```elisa
adam = Descent.Adam(0.9, 0.999, 1e-8)
plan = MixturePlan{rows: 32, inputs: 8, outputs: 1, kept: 2, descent: adam, rule: MixtureRule{price: 0.0, entropy: 0.01, seed: 7}, seed: 1}
router: LayerPlan[1] = [LayerPlan{outputs: 2}]
layers: LayerPlan[2] = [LayerPlan{outputs: 16, activation: Activation::Kind.HyperbolicTangent}, LayerPlan{outputs: 1}]
experts: ExpertPlan[2] = [ExpertPlan.Network(layers[:]), ExpertPlan.Network(layers[1:])]
owned: mutable OwnedMixture = try ExpertMixtures::made(&plan, router[:], experts[:])
team = ExpertMixtures::whole(&owned)
rules: NetworkRule[1] = [DenseNetworks::rule_for_rows(0.01, adam)]
try ExpertMixtures::answer_all(team[:], 1, inputs[:], false, answers[:])
# Fill in the signals, which say how the answers should change.
try ExpertMixtures::credit(team[:], 1, null, signals[:], below[:])
try ExpertMixtures::step(team[:], rules[:])
```

`credit` adds up over several answers until `step`, and `reward` teaches the
router which experts to choose.

An expert can also be a copy of a network that has learned already,
`ExpertPlan.Copy(network)`, or of a mixture with all that is in it,
`ExpertPlan.Mixture(team[:])`. The result is still one value. `whole` lists its
outermost mixture and then those within, and that list is what the functions above
take. `within(team[:], 1)` is the part of the list that expert 1 is, which answers
and learns by itself too. All mixtures learn by one rule, or each by its own if
there are as many rules.

[`mixtures/regrouping.elisa`](../src/experts/mixtures/regrouping.elisa) changes the
experts between two steps. `split` adds a copy of one and `remove` takes one out.
`expert_of` and `router_of` answer copies of the networks. Train one as you like
and put it back:

```elisa
own: mutable OwnedNetwork = try ExpertMixtures::expert_of(team[0], 0)
# Train `own` here.
try ExpertMixtures::replace(&owned, 0, ExpertPlan.Copy(DenseNetworks::views(&own)))
```

`learn_by` prepares a mixture for another kind of descent: it gives the networks the
averages that `Descent.Adam` needs, for example, where they were made without. The rule
that you give to `step` says the rest.

After such a change, and after `make_room` for more rows, call `whole` again: the
memory may be another. `OwnedMixtures` of
[`owned_checkpoint.elisa`](../src/experts/mixtures/owned_checkpoint.elisa) keeps the
whole team in one file, and `OwnedMixtures::load_parts` of
[`parts_checkpoint.elisa`](../src/experts/mixtures/parts_checkpoint.elisa) reads a team
whose networks are in files of their own. [`tests/experts/mixtures.elisa`](../tests/experts/mixtures.elisa)
does all of this. A program can also lend arrays of its own as an `ExpertMixture`,
as the [C interface](library.md#experts-from-c) does.

## One block

Include `src/experts/blocks.elisa` for `TrainableBlock` and `Experts::train`.
A block declares its own `Tape` type. Pack a mutable block with
`dyn TrainableBlock(&block)`. The training call holds the forward tape
locally and passes it back to the same package for the backward pass.
The compiler rejects passing an inferred tape to another package, even
if both implementations use the same layout. Keep all input and output
buffers disjoint and live for the call.

Install a static `Experts::SupplySignals` handler to turn the answers into
signals. The handler must overwrite the signal buffer. Returning false
stops training before backward. A block accumulates parameter gradients
scaled by `share` and writes unscaled input signals to `below`. Both
`Experts::train` and `Experts::train_group` reject a nonfinite share with
`InvalidBackward` before forwarding or requesting signals. Zero is permitted
for these custom blocks, so they can propagate input signals without adding
parameter gradients. Fused and routed training require a finite, nonzero
share. Routed training checks it before selection writes to the workspace.
The caller controls when to apply the accumulated gradients. A failed backward pass
does not roll back writes already made by a block.

For cooperative cancellation of a single block, install a static
`Experts::GroupControl` handler and call `Experts::train_controlled` with
the same arguments plus a final row count. The count must be positive
and divide both the input and answer lengths. The caller decides whether
to continue at `proceed(0)` before forward and `proceed(rows)` after a
successful forward. Refusal returns `TrainingFailure.InvalidSignals` and
skips signal generation and backward. Forward writes remain visible.
There is no checkpoint within a block operation or after signals begin.
`Experts::train` always continues and requires no control handler.

For the [native objective collection](signals.md), include its dependencies
and `src/experts/teaching.elisa`. The `Experts::Teach` handler resets signals
and uses caller-provided scratch and report buffers. Run
`make test-native-experts` for the complete example and failure cases.

## A group of blocks

For heterogeneous members, call `Experts::train_group` with pregrouped
rows. Supply one more row offset than members, starting at zero and ending
at the positive total row count. Equal adjacent offsets skip a member.
Each row has a common input width and a common answer width. Signals match
the answers. Supply an input-sized `below` buffer or an empty view if all
active members accept omitted input signals.

Active members run forward in order. Each stack frame keeps its member
and tape together until the handler has seen all answers once. Rejecting
the request skips every backward call. On acceptance, backward runs in
reverse order and stops at the first failure without undoing earlier
writes. The trainer borrows one batch descriptor across forward and
reverse traversal. Empty members consume no recursive frames. Plan stack
space for one frame per active member plus its implementation-specific
tape, including alignment. The signal handler runs at maximum depth.
For large homogeneous groups, the fused path below avoids this recursion.

Both `train_group` and `train_group_controlled` accept a final
`max_active: u32` argument. Set it to the number of simultaneous tapes
the caller can accommodate. A member with several rows counts once.
Exceeding the limit returns `TrainingFailure.InvalidForward` before any
handler or block runs. Zero rejects every nonempty batch. Omitting the
limit accepts all counts representable by the row offsets. The limit
bounds active members per group, so callers must still account for tape
sizes, nested groups and the stack available to the calling thread.

For cooperative cancellation, install a static `Experts::GroupControl`
handler and call `Experts::train_group_controlled` with the same arguments.
The trainer calls `proceed(completed_rows)` once at zero after validating
the layout, then after each successful active forward pass. Empty members
add no calls. Returning false rejects the batch with
`TrainingFailure.InvalidSignals`, just like rejecting the signal request.
The handler can record the reason. Completed forward writes remain visible.
No signal request or backward pass runs after cancellation. Once the signal
request succeeds, reverse traversal runs without cancellation checks.
The ordinary `train_group` installs an always-continue handler.

For dense leaves that already have grouped rows, use
`DenseLayer::train_fused` from `src/experts/fused.elisa` with the same
`Experts::SupplySignals` handler. The caller lends a `DenseLayer::Fused`
block for the whole pass, keeping its activation workspace paired with
its backward kernel. The dense implementation is known at compile time.
The signal handler runs once for the grouped answers.

Use `DenseLayer::train_fused_controlled` to apply the same
`Experts::GroupControl` policy to fused groups. A rejected checkpoint
leaves completed rates and answers in place. It skips signal generation
and gradient accumulation. A member that fails during forward reports
`InvalidForward` without advancing the completed row count.

Use a positive depth for every member. Row offsets start at zero. Equal
adjacent offsets skip a member while preserving its gradient slots. Supply
one input and one answer row per routed place, a matching signal buffer,
and either an empty `below` buffer or one entry per input value. Use a
finite nonzero gradient share. The call accumulates gradients without
updating weights. Use `DenseLayer::step_team` to apply a single batch.
See `tests/experts/fused.elisa` for a sparse example.

## A learned choice among experts

For scored rows with supplied output signals, include `src/experts/routing.elisa`
and `src/experts/routed.elisa` alongside the fused trainer. Call
`Routing::train_routed` with the same start buffer in the choice and the
team. Supply one score and credit slot per row and expert. Credit doubles
as exploration scratch, so keep it separate from scores. The call replaces
answers and router credit, and accumulates expert parameter gradients.
The caller still runs the router and applies optimizer updates.

[`ExpertPasses`](../src/experts/passes.elisa) has the same steps one by one, for
teams in which some experts answer elsewhere: `route`, `answer` and `mix`, and
then `credit`, `reverse` and `settle`. `teach` does the last three where the
whole team is here. Every mixture runs through them.

`Routing::credit_shares` and `Routing::credit_rewards` read a choice as a
`Routing::Chosen`, which `Routing::made` turns a `Routing::Choice` into. When
supplying choices directly, keep at least one expert per row and use
zero-based expert indices within each row. Both calls check all indices
before adding to the signals. Share credit requires one share and one
worth per choice. Reward credit requires one cost per expert and one
reward per row. On a shape or index error, share credit returns `false`
and reward credit returns NaN. Both leave the signals unchanged.

For a mix of custom blocks, pass a `view[dyn TrainableBlock]` as the
first argument to `Routing::train_routed_group`. Its order matches the
score columns and awake mask. The remaining arguments are the same as
for `train_routed`, with an optional final `max_active` tape limit.
Use a finite, nonzero gradient share. Selection and gathering run once
for the batch. Each active block receives its selected rows together,
retains its own forward tape and consumes it in reverse group order.
The same static signal handler mixes answers and computes router credit
for both dense and heterogeneous groups. Input signals are summed back
into the original row order after all backward calls succeed.

For one optimizer update across several equally sized batches, call
`Routing::accumulate_routed_group` with a nonempty view of `RoutedRows`
and a writable `u64` usage counter per member. Supply independent output
buffers for each batch. The call reuses one grouped workspace, advances
the exploration step per batch and applies the same gradient share to
each. On success, usage counts selected rows across the whole window,
including zero for inactive members. Apply the block-specific optimizer
and check for a pause between windows.

For cooperative cancellation inside a window, install a static
`Experts::GroupControl` handler and call
`Routing::accumulate_routed_group_controlled` with the same arguments.
Completed row counts restart at zero for each batch. Returning false
raises `TrainingFailure.InvalidSignals`. The default entry always proceeds.

Both entries check every batch shape before training. Usage counts include
only completed batches once the first batch succeeds. Cancellation, a tape
limit or a block failure can leave partial outputs and gradients. Discard
the window's gradients and usage before retrying.

Use `Routing::train_routed_group_controlled` to supply a cancellation
handler. The active tape limit and stack considerations of
`Experts::train_group` apply after selection. See the two distinct tape
types and sleeping member in `tests/experts/fused.elisa`.

Install a static `Experts::GroupControl` handler and call
`Routing::train_routed_controlled` to cancel before mixing answers.
The initial check runs after selection and gathering. Later checks count
completed expert places, so a row routed to two members contributes two
places. Sleeping and unselected members add no checks. Cancellation
returns `TrainingFailure.InvalidSignals` and preserves mixed answers,
input signals and accumulated gradients. Selection, exploration scratch
and completed member outputs may already have changed. Once mixing
starts, the reverse pass has no cancellation points.

Keep the layer and model records across calls. Lend grouped input, answer
and signal buffers with one row per place, plus one worth slot per place.
To request input signals supply both original and grouped input-gradient
buffers, otherwise leave both empty. Size the fused rates buffer for the
selected layers. Choice and scratch contents may change on failure.

## Many batches in one call

A program that keeps its experts as an `ExpertMixture` learns from many examples with
`ExpertMixtures::practise_until` in
[`mixtures/practice.elisa`](../src/experts/mixtures/practice.elisa), by any aim that
compares rows. With `ExpertMixtures::contend` the experts compete for them, and the
call returns whenever they should change. An installed `Cancellation` handler ends
either between two batches.

Where the signals are known beforehand, `ExpertMixtures::follow_routes` in
[`mixtures/routes.elisa`](../src/experts/mixtures/routes.elisa) takes a catalogue of
batches and a list of routes. Each has the number of a batch and flags, which
`RouteFlag` names: whether to step after it, to draw the experts, and to say what
the signals ask of the inputs. A learning rate for each step is optional. The
mixture keeps the clocks, the usage and the place in the exploration order.

Below that, for layers in memory of any layout, include
`src/experts/training.elisa` and call `Routing::train_routes`, or
`Routing::train_packed_routes` in `src/experts/route_schedule.elisa` for such a
catalogue. The rest of this section is about these two.

A program can install a static `Routing::RouteControl` handler and
call `Routing::train_routes_controlled` with the same arguments.
`proceed(completed_routes, completed_updates)` runs before each accumulation
group, starting at zero. Returning false pauses before the next router
forward pass. The handler can save both counts for a checkpoint. No
callback interrupts a partial accumulation or follows the last update.
The sequence checks workspace dimensions and the full range of route
steps before the first callback. Keep the awake mask fixed throughout
the sequence. Change it between calls when resuming a paused sequence.

- `RouteStatus.Paused` leaves completed updates in place. Resume with the
  unprocessed suffix, the same seed, and the starting step advanced by
  the completed route count. Preserve layer state, optimizer buffers,
  usage and expert clocks. Pass
  `Routing::resume_update(update, choice.kept, completed_updates)` as the
  next update rule. It advances the Adam bias correction clock only for
  a trained router (multiple choices). Two routes accumulated into one
  update advance the route position by two and this clock by one.
  The correction saturates at 2³¹. Keep the full update count separately
  for checkpoint reporting.
- `RouteStatus.Complete` means the last update finished.
- `RouteStatus.Rejected` indicates invalid training data or a failed
  operation. Changes are not rolled back. Do not treat it as a pause.

The ordinary entry uses the static `AllRoutes` handler and answers whether
all was trained.

Elisa accumulates usage for all optimizers. The static `RoutedSchedule`
handler records each expert's new rows while building the update mask. An
expert with gradients from an earlier route remains scheduled even when it
receives zero new rows. Its usage stays unchanged in that case. The route
driver checks counter headroom before training and supplies validated row
partitions to the handler. Only awake experts need room for new rows and
Adam updates. A sleeping expert can retain a full counter until it wakes.

Each route supplies input rows, output signals, answer storage, optional
input-gradient storage and an exploration flag. Mark the final route of
each accumulation group with `update`. The sequence must end on an update.
Before processing any rows, training checks each expert's matrix dimensions,
model settings and optimizer buffers, including those of idle experts.
It also checks the router's optimizer buffers when the router learns. Each
nonempty velocity, second moment or plasticity buffer must have one entry
per weight and bias. Nonzero momentum requires a velocity buffer. Adam
requires both moment buffers even when its first decay is zero.
Use separate outputs when retaining intermediate results. The shared
choice buffer describes only the last route.

The router runs one ungated step per route. Set its timing batch to the
row count and its normalization to the router network batch size. Lend
one router credit slot per score and enough grouped workspace for the
largest route. For expert rates, add up the output widths of all layers
in each awake expert. Take the largest `kept` of these sums, add them
together and multiply by the batch size. This covers any selection the
router can make after an earlier update. Reserving the widest expert's
sum for every place also works and avoids temporary storage during
validation. The trainer rejects smaller buffers before the first
forward pass, even if the initial choices would fit.

The expert pending mask unions selections until the next
update. The trainer advances Adam counters only for participating experts.
Native `usage` counters accumulate across calls. Each awake expert's u64
counter must have room for one increment per row across the sequence.
An expert can appear only once in a row, even when the router keeps
several choices. Sleeping experts need no additional capacity.
The native `steps` buffer needs room in each u32 counter for every update
in the sequence. The trainer checks this before writing parameters.
The caller advances the router's initial Adam step by the number of updates
when using Adam with multiple choices, and the exploration step by the
number of routes.

Before the first update, the trainer checks that all routes have the same
input and answer lengths, signals match answers, and nonempty input
gradients match inputs and fit the shared workspace. A failure during
execution does not roll back previous writes. Restore a checkpoint before
retrying a failed sequence.

Split and fused passes reject partial rows and mismatched output widths
before running any member. Backward passes also reject a zero or nonfinite share or
a nonempty input-signal buffer of the wrong length before scaling signals
or accumulating gradients. Split passes allow zero-depth slots for nested teams.

Both ordinary entries have a form that ends in `_controlled` and takes the same
`RouteControl` handler. After a pause of a packed sequence,
`Routing::fixed_route_suffix(schedule, update, choice.kept, step, completed_routes)`
uses the original fixed update rule and starting step. For scheduled rates, use
`Routing::scheduled_route_suffix(schedule, update, choice.kept, step, completed_routes)`
with the original rate column. Both helpers validate the schedule and check
that the completed prefix ends at an update boundary. The continuation
borrows the remaining batches and output views and supplies the starting
step for the next call. When the router learns a mixture with Adam, its clock
advances by the completed update count. Resume with the same layer state,
optimizer buffers, and seed.
`Routing::packed_route_suffix(schedule, completed_routes)` provides just the
remaining schedule when only the views are needed.

## Learners that take turns

[`actor_teams.elisa`](../src/experts/actor_teams.elisa) has the native
form of an [`ExpertTeam`](experts.md#learners-that-take-turns) whose experts and
router are all actors. Its memory is one array that you own:

```elisa
cells: mutable darray[f64] = [0.0 for _ in 0..<Teams::cells(2, 1)]
team = Team{cells: cells[:]}
ways: darray[u32] = [SleepWay::Reset, SleepWay::Slow]
prices: darray[f64] = [0.0, 0.0]
try Teams::begin(team, ways[:], prices[:], 1, 10.0, 4.0)
# `members` has the experts and then the router, whose actions are the experts.
choice = try ActorTeams::choose(team, members[:], 0, TeamScene{seen: observation[:], called: nobody[:], amounts: nothing[:], charged: nobody[:]}, nobody[:])
found = try ActorTeams::reward(team, members[:], 0, TeamScene{seen: next[:], called: nobody[:], amounts: rewards[:], charged: nobody[:]})
```

Each `TeamMember` has an actor, its network in this environment, whose steps are
counted, and what `ActorNetworks::shared` lends the actor of it.

`charged` names the critics beside the first that the price of an expert is taken from.
`called` names the experts that an observation wakes. Where it names any, the
router chooses among those. An actor that refuses ends the call with its own
`PolicyError`. What the others did before in that call remains.

Learners of other kinds take part through the effect `Learners` in
[`teams.elisa`](../src/experts/teams.elisa): write a handler that says how each
of them chooses, learns, looks and rests, and call `Teams::choose` and
`Teams::reward` under it. A learner that refuses ends the call with
`TeamError.Refused`. What the learners before it did in that call remains.

`TeamCheckpoints` saves who acts and how long the others have slept. The actors
and their networks have checkpoints of their own. Restore them all, and the team
goes on as if it had never stopped.

## From Python

In Python, use `ExpertNetwork.train_routes` for experts that are networks.
Finish pending updates first. `TrainingRoute` checks that
`explore`, `update` and `input_signals` are booleans at construction.
Each result contains independent answers and the requested input signals
(otherwise `None`). The final choice remains inspectable, but the consumed
routes cannot be passed to `backward`.

```python
from elisa_learn.experts import TrainingRoute

results = team.train_routes([
    TrainingRoute(inputs, signals, update=False, input_signals=True),
    TrainingRoute(other_inputs, other_signals, explore=True),
], eta=0.001)
```

A producer that already has FP32 batches in contiguous storage can pass
`PackedTrainingRoutes` to the same method, which saves Python the packing.
Each route indexes a batch in the shared input and signal catalogues.
Batch indices and flags are copied when the schedule is prepared. Keep the
FP32 inputs and signals unchanged while training runs, and apart from the
weights that learn from them.

```python
from elisa_learn.experts import PackedTrainingRoutes, RouteFlags

schedule = PackedTrainingRoutes(
    packed_inputs, packed_signals, [0, 1, 0], batch_size=32,
    flags=[RouteFlags.INPUT_SIGNALS, RouteFlags.UPDATE, RouteFlags.UPDATE],
)
result = team.train_routes(schedule, eta=0.001)
```

Elisa checks the whole schedule before training. `result.answers` is a flat
FP32 buffer in route order. `result.input_signals` holds only the requested
signals, in their corresponding route order, or is `None`. Repeated calls can
reuse the same packed schedule and receive independent result buffers. A call
costs Python the same however many routes it takes, so give it many.

For a changing learning rate, pass `rates` when constructing
`PackedTrainingRoutes` and call `team.train_routes(schedule)`. The schedule
copies one FP32 rate for each route marked `UPDATE`. Elisa checks the full
rate column and the weight decay before training, then applies each rate
at the end of its accumulation group while keeping the optimizer clocks
and exploration order of a single training call.
