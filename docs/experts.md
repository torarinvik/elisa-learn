# Divide work among experts

One network that has to do everything gets in its own way. Learning one
task undoes another, and every answer costs as much as the hardest one.
`elisa_learn.experts` divides the work: a **router** decides
which **expert** answers, and the others do not run at all.

| You have | Use |
| --- | --- |
| Networks that answer rows of inputs | `ExpertNetwork` |
| The same, and no idea who should do what, or how many are needed | `SpecialisingExperts` |
| Learners that act, one step after another | `ExpertTeam` |

## Experts that answer questions

```python
from array import array
from random import Random
from elisa_learn import MultilayerGLE
from elisa_learn.experts import ExpertNetwork, SpecialisingExperts

def make(*widths, seed):
    return MultilayerGLE.from_widths(32, widths, seed=seed)

experts = ExpertNetwork([make(2, 12, 1, seed=1), make(2, 12, 1, seed=2)], make(2, 8, 2, seed=3),
                        keep=1, optimizer="adam")
answers = experts.rows(array("f", [0.5, -1.0, 1.0, 0.0]))    # two rows of two inputs
print(experts.chosen)                                        # who answered each row
```

The router scores every expert, and for each row the `keep` best answer.
Teach them in either way, or in both at once:

- **By signals** at the answers, as with
  [`RowTrainer`](signals.md#choose-a-trainer): fill in `experts.signals`
  and call `experts.learn(eta)`. They teach the experts that answered.
- **By rewards**, which teach the router whom to choose. Let it try things
  out with `rows(inputs, explore=True)`, and call
  `experts.learn(eta, rewards=...)` with a reward for each row.
  Exploration reuses one float per row and expert for random rankings.
  The original scores remain available for reward learning.

`price` makes each reward smaller by what the chosen expert costs to run,
so the router learns to send easy questions to a small expert. An expert
may itself be an `ExpertNetwork`, with a router and experts of its own.
Ordinary experts share a native pass for each of forward evaluation, backpropagation
and the optimizer step. For a sparse batch, the Python binding sends only
the selected layers and their configurations. Each expert keeps its original
gradient slots. Elisa checks the offsets and layer sizes before writing to
the buffer. When several batches contribute to a single update, the optimizer
uses a separate schedule with one entry per contributing expert. Elisa
builds this schedule in index order and skips idle experts even if they
answered a later inference request. At 80% coverage or above, the binding
reuses the full layer list to avoid repacking almost every layer.

Nested networks keep their own forward state and run separately. The native router lists active
experts in index order and sizes the shared forward tape for the current
batch. When only nested networks answer, the outer network skips dense
layer packing and both dense passes. The optimizer checks the full update
schedule so dense gradients from earlier batches still apply. Python uses the nested subset to call each selected child and updates
the public `usage` list only for experts that answered.

A selected nested network keeps the state of its latest forward pass. Finish
the parent's `backward` and `reward` calls before running that child independently.
If a selected descendant runs again, even unsuccessfully, run the parent again
before training. Stepping a selected child also invalidates the parent's
forward pass. An idle child can run independently.

To accumulate gradients, call `rows` and `backward` for each batch before a
single `step(eta)`. Pass the total number of rows as `over` to each
`backward` for a mean over the combined batches. Each expert that received
gradients steps once, including nested experts. An intervening inference
pass does not replace the pending updates. Keep the team layout fixed
until the step finishes. Pending updates belong to the child that received
credit. Replacing a list entry cannot transfer its update to another child.
Finish the update before routing new rows to a replacement.

A step that applies gradients consumes the forward
pass. Run `rows` again before the next `backward` or `reward`. Calling
`step` without new gradients leaves optimizer counters and weights unchanged.
Reward-only training steps the routers that received credit, even after a
later inference pass selects different children. Before a new route replaces
the current one, Elisa merges rewarded routers into the same schedule as
pending gradients. A child with both kinds of credit steps once. A dense
expert selected only during reward training keeps its optimizer state.

`sleep(expert)` keeps an expert from being chosen until `wake(expert)`.
`split(expert)` adds a slightly different copy of one, and
`remove(expert)` takes one out. Both operations reject pending gradients
before changing the team. Apply them with `step(eta)` first.

## Train a native block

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
whole team is here. A mixture of the [library](library.md#experts-from-c) and the
Python class run through them.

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

For a sequence of equally sized batches, include `src/experts/training.elisa`
and call `Routing::train_routes` (also exposed as `_cpu.train_routes`).

Native callers can install a static `Routing::RouteControl` handler and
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

The ordinary entry uses the static `AllRoutes` handler and keeps its
boolean result. When expert layers only specify activations, `Routing::train_activation_routes`
accepts one `Activation::Kind` per layer in place of the model records.
It checks the count before training. Python reads activation codes directly
from dense layers and defers full model records until interactive execution
or a layer with feedback or time buffers requires them. The transition
reuses validated parameter buffers.
For independent rows the Python binding calls `Routing::train_independent_routes`.
It borrows only weights, biases, learning-rate scales, optimizer buffers
and plasticity gates. The team workspace supplies the rates, so recurrent
state stays with each expert. The router still uses its full layer records.
For plain SGD with empty optimizer and plasticity buffers, the binding
uses `Routing::train_sgd_routes`, which takes only weights, biases and
learning-rate scales per expert layer. It checks emptiness again on
each call so in-place changes to plasticity gates take effect.
For Adam and momentum with empty gates, `Routing::train_moment_routes`
also borrows the velocity and second moment. The binding retains the
gate arrays and checks them on every call. A nonempty gate switches
the batch back to the independent-layer entry before any updates.
If a caller clears an optimizer buffer in place, the next training call
uses the saved layer offsets to find the affected experts and restore
their missing moments to zero. Other experts retain their optimizer
state. Replacing a buffer still triggers the regular layer checks.

Elisa accumulates usage in a private counter buffer for all optimizers.
The static `RoutedSchedule` handler records each expert's new rows while
building the update mask. An expert with gradients from an earlier route
remains scheduled even when it receives zero new rows. Its usage stays
unchanged in that case. The route driver checks counter headroom before
training and supplies validated row partitions to the handler.
Only awake experts need room for new rows and Adam updates. A sleeping
expert can retain a full counter until it wakes. Python stages the
bias-correction clocks privately on each call so an independent update
is visible and a rejected call cannot publish partial clock advances.
This does not roll back parameter changes.
Reading `usage` materializes a live list once. Subsequent updates preserve
its identity. For Adam, a change in a counter identifies a participating
expert. Its checkpoint clock advances by the number of optimizer updates
reported by Elisa, which can differ from the number of rows it processed.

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
Python keeps full checkpoint counts and passes at most 2³¹ prior steps
for FP32 bias correction, then adds the native increments.
The caller advances the router's initial Adam step by the number of updates
when using Adam with multiple choices, and the exploration step by the
number of routes.

Before the first update, the trainer checks that all routes have the same
input and answer lengths, signals match answers, and nonempty input
gradients match inputs and fit the shared workspace. A failure during
execution does not roll back previous writes. If native training rejects
a sequence or raises an exception, Python discards both router and expert
gradient buffers. The next call starts with fresh gradients. Restore a
checkpoint before retrying if the failed sequence may have changed
weights or optimizer state.

Split and fused passes reject partial rows and mismatched output widths
before running any member. Backward passes also reject a zero or nonfinite share or
a nonempty input-signal buffer of the wrong length before scaling signals
or accumulating gradients. Split passes allow zero-depth slots for nested teams.

In Python, use `ExpertNetwork.train_routes` for dense experts with reverse
credit. Finish pending updates first. `TrainingRoute` checks that
`explore`, `update` and `input_signals` are booleans at construction.
Use `True` and `False` even for flags read from numeric data.
Keep contiguous FP32 inputs and signals unchanged until training returns.
A route iterator borrows these buffers as it yields them, so resizing a
borrowed array raises `BufferError`. Yield copies when reusing scratch
storage for different batches.
Nested networks still use the
interactive interface. Each result contains independent answers and the
requested input signals (otherwise `None`). Clearing a required CPU moment
buffer on the router or an expert restarts that buffer from zero at the
next training call. Keep the buffer an FP32 array even when empty. Other moments and Adam step counts are preserved.
The final choice remains
inspectable, but the consumed routes cannot be passed to `backward`.

```python
from elisa_learn.experts import TrainingRoute

results = team.train_routes([
    TrainingRoute(inputs, signals, update=False, input_signals=True),
    TrainingRoute(other_inputs, other_signals, explore=True),
], eta=0.001)
```

A producer that already has FP32 batches in contiguous storage can pass
`PackedTrainingRoutes` to the same method. Each route indexes a batch in
the shared input and signal catalogues. `RouteFlags` specifies updates,
exploration and input signals. Batch indices and flags are copied when the
schedule is prepared. Keep the FP32 inputs and signals unchanged while
training runs.

```python
from elisa_learn.experts import PackedTrainingRoutes, RouteFlags

schedule = PackedTrainingRoutes(
    packed_inputs, packed_signals, [0, 1, 0], batch_size=32,
    flags=[RouteFlags.INPUT_SIGNALS, RouteFlags.UPDATE, RouteFlags.UPDATE],
)
result = team.train_routes(schedule, eta=0.001)
```

Elisa checks the whole schedule before training and borrows one batch at
a time through a static route handler. `result.answers` is a flat FP32
buffer in route order. `result.input_signals` holds only the requested
signals, in their corresponding route order, or is `None`.
Repeated calls can reuse the same packed schedule and receive independent
result buffers.

For a changing learning rate, pass `rates` when constructing
`PackedTrainingRoutes` and call `team.train_routes(schedule)`. The schedule
copies one FP32 rate for each route marked `UPDATE`. Elisa checks the full
rate column and the weight decay before training, then applies each rate
at the end of its accumulation group while keeping the optimizer clocks
and exploration order of a single training call. With prepared flat
parameters the Python binding shares the same workspace and update
conversion for both modes. An empty internal rate column selects the
fixed handler once per call. A supplied public schedule must still have
one rate per update.

Native callers can use the same `RouteControl` handler with
`Routing::train_packed_routes_controlled` or, for flat parameters and a
single scratch slab, `Routing::train_flat_routes_controlled`. After a pause,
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
remaining schedule when only the views are needed. The ordinary packed
entries install `AllRoutes`.

To keep a separate array for each layer, bind plain dense CPU experts
once for a sequence of packed calls with momentum or Adam and reverse
credit. Each call takes one rate for its entire schedule.

```python
with team.retain_route_parameters():
    for schedule in schedules:
        team.train_routes(schedule, eta=0.001)
```

Adam uses the same shared step counters as flat training. Each successful
schedule publishes its updated counters together when they fit the native
range. Larger checkpoint counts retain their exact values through the
per-expert path.

Elisa holds the array buffers for the scope. In-place edits are live.
Resizing a held array raises `BufferError`. Changing team membership or
switching to flat storage requires leaving the scope first. Replacing a
layer buffer invalidates the binding, so a subsequent call rejects the
change. Exiting the scope releases the buffers even on an exception.
Schedules must use storage disjoint from writable expert parameters.

For a stable team of plain dense CPU experts and a plain dense router, whose
layers may differ only in their activations, whether it trains by plain SGD,
momentum or Adam, call `team.prepare_flat_routes()` once before repeated
packed training. Preparation refuses a router with richer layers. Elisa packs
the weights and biases into a shared FP32 column and keeps a column for each
optimizer moment. A native `RouteParameters` value owns the storage. Each
lent view keeps that storage alive, even after the team is gone. Layer
sizes and learning-rate scales are read-only. Preparation retains the activation and
gate layout for the first training call. The same `train_routes` method then
borrows those columns and a read-only activation column in Elisa. It
also lends one reusable scratch buffer. Elisa divides the scratch into
the disjoint views needed for each call.
For Adam, it also advances a column of expert clocks. After a successful
sequence the team publishes the column for individual network calls and
checkpoints. Clocks above the bias-correction cap continue to use the
exact integer counts stored in checkpoints.

Layer edits and checkpoint restores invalidate the binding of each team
that uses that network. Changes to unrelated dense networks leave the
team’s checked binding in place.
A rejected flat training call retires its gradient scratch. The next call
uses fresh scratch and can still use the prepared layout if the layer
bindings are current.

The exposed expert buffers become fixed-size, writable views. Reacquire
them from the layers after preparation. Older references still point to
the previous storage. In-place writes through the current views are live.
The empty moment and plasticity arrays of the prepared layers are held at
their size as well: resizing one in place raises `BufferError`, so training
need not look for a gate on each call. Assign a new array to give a layer a
gate; that is a layer edit.
Layer edits that invalidate the binding, checkpoint restores and changes
to the team layout use the per-layer entry until you prepare the new
layout. Checkpoint contents and numerical training behavior are the same.

## Let them find their own specialities

`SpecialisingExperts` lets the experts compete for every row. Whoever
misses least learns most from it, and the router learns who that was.
Where the error stops falling and is not `good` yet, it splits the expert
that misses most in two, and takes the copy out again if that did not
help.

Elisa computes the misses, assigns credit and scales each expert's signals
in one call. After a successful update it follows the shares, errors and
progress in one array of doubles, and decides whether to split an expert or
take one out. Python then makes the change to the networks. Reading
`team.shares` or `team.errors` exposes a live list, which then synchronizes
with that array each lesson. A change in team size starts a fresh history.
Programs without Python do the same with
[`elisa_learn_mixture_compete`](library.md#experts-from-c).

```python
random = Random(0)
team = SpecialisingExperts(experts, good=0.002, most=4)

def lesson():
    inputs, targets = array("f"), array("f")
    for _ in range(64):
        side, value = random.choice((-1.0, 1.0)), random.gauss(0, 1)
        inputs.extend((side, value))
        targets.append(side * value)       # one rule or its opposite, and the first input says which
    return inputs, targets

for _ in range(1500):
    error = team.learn(0.01, *lesson())
print(error < 0.01)     # True
```

## Learners that take turns

Every expert of an `ExpertTeam` is an
[`ActorCritic`](delayed_rewards.md), and so is the router, whose actions
are the experts.

```python
from elisa_learn import ActorCritic
from elisa_learn.experts import ExpertTeam

def learner(actions, seed):
    return ActorCritic(MultilayerGLE.from_widths(1, (2, 8, 1), seed=seed), actions, dt=0.1, tau_m=0.1, tau_r=0.1,
                       actor_learning_rate=0.2, critic_learning_rate=0.2, gamma=0.9, lambda_actor=0.9, seed=seed)

team = ExpertTeam([learner(3, seed=1), learner(3, seed=2)], router=learner(2, seed=3), sleep="reset")
decision = team.select_action([[1.0, 0.0]])
print(team.acting(), decision.action)                   # which expert acts, and what it does
team.report_reward(1.0, [[0.0, 1.0]])
```

Use it as you would one `ActorCritic`. An expert that is not acting
**sleeps**, at almost no cost. A reward that comes while it sleeps still
teaches what it did before. `sleep` says what becomes of its memory
meanwhile:

| `sleep` | When the expert wakes |
| --- | --- |
| `"freeze"` | It goes on as if no time had passed |
| `"reset"` | It starts from rest |
| `"decay"` | It remembers less the longer it slept. Half is left after `half_life` steps. |
| `"slow"` | It has watched all along, at every `slowdown`th step |

`wake={1: alarm}` gives expert 1 a function of what is seen. Where the
function returns `True`, the router has to choose among those that did.


Native callers with flat dense parameters can use
`Routing::train_flat_moment_packed_routes` with a `FlatMomentLayers` record.
Keep one parameter column in layer order, with each layer’s weights followed
by its biases. The first and second moments use the same offsets in separate
columns. Momentum supplies an empty second-moment column. Supply one weight
count, bias count and learning-rate scale per layer. The native entry derives
the layer views, checks the complete layout, and updates the original buffers
in place. The packed route schedule retains its existing interface. The router
keeps its layer records and gives its models as one activation kind per layer,
from which Elisa builds plain models and refuses a column of the wrong length
or an unknown kind.

`Routing::train_flat_routes_with_workspace` accepts the same flat parameters
and schedule, plus a reusable FP32 workspace and separately owned gradients
and optimizer state. Let `batch` be the number of rows in a route, `kept` the choices per row,
and `places = batch * kept`. The workspace needs this many FP32 values.

```text
kept * (input_size + 2 * answer_size + below)
+ places * (1 + widest)
+ batch * (router_neurons + expert_count)
+ (below if kept > 1 else 0)
```

`input_size` and `answer_size` are the FP32 counts in one route, `below`
is `input_size` when any route requests input signals and zero otherwise,
and `widest` is the largest sum of layer output widths among the experts.
The entry checks capacity before training changes parameters or counters.
