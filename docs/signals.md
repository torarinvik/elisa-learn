# Teach a network from any signal

`network.train()` learns from targets: what each output should have been.
Often you know something else instead, such as that two outputs should
differ, or that an answer was one of several good ones. A **signal** says
it for one output at a time: how much better things would be if that
output were a little larger. A positive signal asks for more, a negative
one for less, and zero for no change.

`SignalTrainer` runs the network, hands you its outputs, and learns from
the signals you give back.

```python
from elisa_learn import MultilayerGLE, SignalTrainer

network = MultilayerGLE.from_widths(1, (2, 16, 1), seed=0)
trainer = SignalTrainer(network, dt=0.1, tau_m=0.1, tau_r=0.1, optimizer="adam")

inputs = [[[0.5, -1.0]], [[1.0, 0.0]], [[-0.5, 0.5]]]   # three steps of a batch of one
targets = [0.2, 0.6, -0.1]
for _ in range(300):
    outputs = trainer.forward(inputs)
    for step, target in enumerate(targets):
        trainer.signals[step] = target - outputs[step, 0, 0]
    trainer.learn(0.01)
```

`target - output` is the signal of half the squared error, so this loop
does what `train_blocks()` would. Any other signals work the same way.

- `forward(inputs)` runs a block of steps and returns the last layer's
  rates, with shape `(steps, batch, outputs)`. It starts from rest, or
  with `fresh=False` goes on from where the network was.
- `signals` is an empty buffer of the same shape, laid out flat. Fill it
  in, or pass a buffer of your own to `learn()`.
- `learn(eta)` moves every weight of every layer by its share of the
  signals. It is `backward()`, which works the shares out, and then
  `step(eta)`, which moves the weights. Call the two yourself to add up
  several blocks first, or to pass `input_signals=True` and learn what the
  block's inputs should have been.

The optimizers are those of `train()`: `momentum=`, `optimizer="adam"` and
`weight_decay=` mean the same here.

## Choose a trainer

| Your network | Use |
| --- | --- |
| Has a memory, or runs on a GPU | `SignalTrainer` |
| Answers each row of its inputs on its own | `RowTrainer`. It is simpler and faster: there is no time, and any number of rows may come at once. |
| Should keep a state of its own, or often misses some inputs | `LoopTrainer`, which feeds the network's outputs back to its inputs. |

```python
from array import array
from elisa_learn import RowTrainer

rows = RowTrainer(MultilayerGLE.from_widths(32, (2, 16, 1), seed=0), optimizer="adam")
answers = rows.rows(array("f", [0.5, -1.0, 1.0, 0.0]))   # two rows of two inputs
rows.signals[0], rows.signals[1] = 0.2 - answers[0], 0.6 - answers[1]
rows.learn(0.01)
```

When all the examples are at hand, `fit()` learns from them in small steps
without coming back to Python in between:

```python
from elisa_learn.objectives import SquaredError

examples = array("f", [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0])   # four rows of two inputs
targets = array("f", [0.0, 1.0, 1.0, 0.0])                        # one for each row
losses = rows.fit(examples, targets, SquaredError(), eta=0.03, epochs=300, batch=2)
print(losses[-1])     # close to 0
```

Each of the `epochs` goes through all the rows in a new order, `batch` of
them at a time, and `fit()` returns each epoch's mean loss. Any objective
that says [what the outputs should say](#ready-made-objectives) will do,
except `QuantileError`.

For early stopping, pass `patience=5, min_delta=0.001` to `rows.fit`.
The first completed epoch sets the baseline. Each later mean training loss
must beat the best by more than `min_delta` to restart the patience count.
Five consecutive misses end this example. The returned losses and optimizer
steps cover exactly the completed epochs. The network keeps its final
parameters. Python receives the result in one call, even when training
stops early.

Native callers can include `src/credit/rows.elisa` and install a static
`DenseLayer::EpochControl` handler around `DenseLayer::practise_controlled`.
Its `proceed(completed, loss)` receives the number of complete epochs and
the latest mean loss after the last batch, including a partial batch.
Returning false stops before the next shuffle. The function returns the
completed count and leaves the rest of the loss buffer untouched.
A rejected batch returns `null`. Earlier updates are not rolled back.
The row trainer checks workspace sizes before allocation and rejects
incomplete row copies before yielding a batch. Adam's correction step
saturates at 2³¹ across epochs, so long runs cannot wrap back to the
initial correction.

For ordered context training, install a static `DenseLayer::BatchControl`
handler around `DenseLayer::fit_contexts_controlled`. The arguments match
`fit_contexts`. After each successful gate update, including the last,
`proceed(completed, loss)` receives the number of batches completed in
this call and that batch's loss. Returning false keeps the update and
stops before the next batch. Only complete batches trigger the handler.
The result is the completed count. A handler that requests a pause
should record that decision to distinguish it from an incomplete fit.

To resume, keep the updated tables and pass the remaining full batches
of contexts, inputs, targets and loss slots. Counts restart at one.
The handler cannot interrupt an operation within a batch. The ordinary
entry always continues after successful updates.

Run `make test-native-rows` for a standalone example.

`SignalTrainer.fit(inputs, targets, objective, eta=, block=)` does the same for
networks with a memory: it runs, compares, reverses and steps one
block of steps after another, just as `forward()`, `objective.add()` and
`learn()` would, and returns each epoch's mean loss. The blocks keep their
order. With `fresh=False` each goes on where the one before it ended, which
only the CPU can do: on a GPU every block starts from rest.
Ctrl-C ends the call between two blocks, and `RowTrainer.fit()` between two
epochs. What was learned by then stays.

`LoopTrainer(network, feedback, ...)` takes a mapping from inputs to
outputs. An input that is not a number is filled in with the output it is
mapped to, as it was one step before. Give the network NaN for an input
that is always fed back, and for one that was not seen this time. Its
`fit()` learns from many blocks in one call too.

`SlowCopy(network)` is a copy whose weights follow the network's a little
at a time, each time you call `follow()`. Its outputs make steady targets
for a network that learns from its own predictions.

## Learn without looking back

By default the trainer reverses the whole block to find each weight's
exact share. `credit="traces"` keeps one fading trace for each weight's
input instead, so a network could learn this way without ever storing the
past. The shares are exact for a network that remembers nothing, with
`trace_decay=0`, and only roughly right otherwise. `trace_decay` says how
much of a trace is left after each step, as one number or one for each
neuron.

Credit by traces runs on the CPU. On a GPU, `SignalTrainer` reverses
blocks.

## Let only part of the input through

`forward(inputs, gates={layer: values})` multiplies what a layer reads by
a number for each of its inputs, or for each one in each row. Gates can
mask inputs, or change how a network works from one situation to the
next. After `backward()`, `gate_signals(layer)` says what the signals ask
of the gates, so that they can be learned too, as
[`FeatureGates` and `ContextAdapters`](plasticity.md#give-each-situation-its-own-gates)
do.

## Ready-made objectives

`elisa_learn.objectives` turns common aims into signals.

Native callers can use `Outcomes::normal` and `Outcomes::mixture` with
flat rows. Both reject empty targets or inconsistent dimensions with a
NaN loss before changing the signal buffer. The standalone tests in
`make test-native-objectives` cover both layouts and their shape checks.
`Objectives` adds several up under names of your own:

```python
from elisa_learn.objectives import Decorrelation, Objectives, SquaredError, VarianceFloor

network = MultilayerGLE.from_widths(8, (2, 16, 4), seed=0)
trainer = SignalTrainer(network, dt=0.1, tau_m=0.1, tau_r=0.1)
aims = Objectives(error=SquaredError(), variety=VarianceFloor(0.1), difference=Decorrelation(0.1))

inputs = array("f", (0.1 * place for place in range(5 * 8 * 2)))    # five steps
targets = array("f", [0.5]) * (5 * 8 * 4)
loss = aims.add(trainer.forward(inputs), trainer.signals, targets=targets)
trainer.learn(0.05)
print(aims.losses, aims.sizes)
```

The first number of each is its weight. `losses` then holds what each aim
found, and `sizes` how strongly it pulls, so each can be judged alone. Set
`aims["variety"].weight = 0` to turn one off.

Check `aims.native_batch` to see whether active objectives run in one native call.
A batch can contain any number of `Sparsity`, `Invariance`, `VarianceFloor`,
`NormalLikelihood`, `MixtureLikelihood`, `ChoiceLikelihood`, `YesNoLikelihood`, `QuantileError`,
`SquaredError`, `Decorrelation`, `TripletContrast`, `Recognition`, `DistanceContrast`
and `CosineContrast` objectives. Distance and cosine pair corresponding rows
in the two halves of each step. Supply one `alike` mark per pair, either
shared across steps or concatenated in step order.
Each step must split into three equal groups for active triplet objectives
and two equal groups of at least two rows for active recognition objectives.
Standalone and collected objectives use the same native comparisons. A
standalone call crosses into Elisa once for the entire block. Each step
compares only its own rows, and the returned loss averages the step losses.
Recognition reuses its likelihood workspace across the steps in a block.
Each member keeps its own parameters. Members that use the same named input
share its buffer, so its shape must satisfy all of them.
Elisa visits the objectives in declaration order and reuses a scratch buffer
for their signals. Disabled objectives require no inputs. Each squared error
borrows its own precision buffer unless the block supplies a shared one.
Elisa draws each active decorrelation permutation in the same native call,
reusing one index buffer across terms. Each term shares one numerical
workspace across its groups, sized for the largest group. Seeding preserves
the sequence of Python's `Random.shuffle`. Reusing one objective under two names draws
twice from its stream in declaration order. A zero weight or a group
covering the whole width consumes no draws.

Native callers can include `objectives/grouping.elisa`. Initialize a
625-word buffer with `Grouping::seed_shuffle(seed, state)` for an unsigned
64-bit seed. For wider seeds, `Grouping::seed_shuffle_words(key, state)`
takes the magnitude as u32 words, least significant first. An empty key,
a redundant high zero or a wrong state length returns false without writes.
The Python API uses native initialization for all plain integers and
preserves Python initialization for other supported seed formats. Use
`Grouping::permute` to fill a u32 index buffer or `Grouping::shuffle`
to reorder existing elements in place. Both take the same mutable MT19937
state (624 words and the next word index) and return false before writing
if the state shape or cursor is invalid. An empty or singleton shuffle
leaves the stream unchanged.

For independent blocks, call `Decorrelation.add_blocks(rates, signals, losses)`
with contiguous FP32 rates shaped `(blocks, rows, width)`, matching FP32
signals and a separate FP64 vector with one entry per block. Each block
needs at least two rows. Elisa adds to the signals and overwrites the losses
in order, reusing one workspace. Calling `add` on the same three-dimensional
input instead takes one covariance over all rows. Invalid shapes leave
the outputs and stream untouched. A numerical failure can leave partial
results and an advanced stream.

Active custom Python objectives and unsupported combinations use individual calls.
Setting all custom weights to zero restores batching for the built-in members.
Disabled members retain their report positions with zero loss and size.
Each active objective receives a zeroed scratch buffer. Write only the entries
you need and leave the buffer at its original length. Copy any values you need
after the call because the next objective reuses that storage.

To use custom objectives without the network or Python runtime, include
`std:elisacore_math.elisa`, `src/matrices/rows.elisa` and
`src/objectives/signals.elisa` in that order. Implement `SignalObjective`
and pass one borrowed implementation per weight to `Objectives::add_all`.
Each instance can carry its own inputs and configuration. The contribution
receives its zero-based position, including any disabled terms before it.
This path needs no selector buffer and supports more than 256 instances.

For repeated or reordered terms, choose the selector width for the table.
`Objectives::add` takes compact `u8` indices from 0 through 255.
`Objectives::add_indexed` takes `usize` indices into a table of any length.
Both validate every index before applying any contribution, including
indices for disabled terms. Static handlers select the lookup at compile time.

At a direct call to these helpers, grant
`can[Objectives::Contribution, Memory.Allocate, Abort.Panic]`. They install
the contribution handler internally. The expert teaching handlers declare
the same permissions on `request`, so their installation supplies those
grants to the training call.

All three paths add to the existing signal buffer and reuse caller-provided
scratch. For expert training, use `Experts::TeachAll` for declaration order,
`Experts::Teach` for byte indices or `Experts::TeachIndexed` for native indices.
These handlers clear the signal buffer first. Run `make test-native-objectives`
and `make test-native-experts` for examples.

The order array selects implementations by zero-based index.
The index passed to `contribute` is the position in that order, so one
implementation can serve several configurations. Write weighted signals and
return the unweighted loss. The collection computes each signal’s root mean
square and applies the weight to the loss when summing. A zero weight skips
the call and clears both report entries.

### Native objectives with persistent state

Implement `StatefulObjective` when a contribution depends on previous
terms or batches. Store configuration and state on each receiver. Declare
its associated `Input` type and implement two methods.

1. `prepare(index)` reads the receiver and returns the input for this
   position in the order array.
2. `contribute(input, rates, width, weight, signals)` consumes that input
   on the same receiver. It can update the receiver, writes weighted
   signals into zeroed scratch and returns the unweighted loss.

Pack each mutable receiver once with `dyn StatefulObjective(&objective)`.
Use `Objectives::add_stateful` with a `view[usize]` order, or install
`Experts::TeachStateful` for training. Repeat an index to use the updated
state of that instance. Separate instances of the same implementation
keep independent state. The caller owns the receivers across batches.

Invalid buffer lengths, row widths and indices fail before any receiver
runs. A zero weight skips both calls. A NaN loss stops accumulation and
leaves any earlier writes and state changes in place. See the two input
types in [the collection test](../tests/objectives/custom.elisa) and the
moving target in [the training test](../tests/experts/blocks.elisa).

### Mix read-only and stateful objectives

Build a table of `Objectives::Term` values with
`Objectives::Term.ReadOnly(dyn SignalObjective(&fixed))` and
`Objectives::Term.Stateful(dyn StatefulObjective(&moving))`. The table
borrows its receivers. The associated input stays bound to the stateful
receiver that prepared it. Choose or repeat entries with a native index.

Use `Objectives::add_mixed` for a single batch,
`Objectives::add_mixed_batches` for consecutive batches, or
`Experts::TeachMixed` during expert training. The mixed path selects the
protocol once per active term in each batch. Homogeneous collections can
use the existing read-only or stateful paths.

### Process consecutive batches in Elisa

When consecutive equal-size batches share weights, use
`Objectives::add_all_batches` for stateless objectives in declaration order
or `Objectives::add_indexed_batches` to select or repeat stateless instances.
Use `Objectives::add_stateful_batches` for stateful receivers, whose state
carries forward. All three calls pack the reports in batch order, use the
caller's rates and signals in that same order, and borrow scratch the size of
**one** batch. The term index starts at zero in each batch.

Supply an `Objectives::BatchReport` with one total per batch. For example,
four batches of three terms need four totals, twelve losses and twelve
sizes. The term reports for batch `b` begin at `b * weights.len`. All
report buffers must be disjoint. Input and output buffers must satisfy
the same borrowing rules as a single batch.

The call returns false before touching state or outputs for invalid shapes
or indices. A NaN total stops execution after recording that total. Earlier
contributions remain applied and later batches stay untouched.

For a fixed plan, install a static `Objectives::Contribution` handler and
call `Objectives::accumulate_batches` with the same buffers. Its `apply`
operation receives the term index, one batch of rates, the row width, the
weight and zeroed scratch. Call the concrete objective directly here to
avoid dynamic calls on small batches. The [benchmark](../benchmarks/stateful.elisa)
uses both paths for identical work. Run `python3 -m benchmarks.stateful
--mixed --cpu-budget 10` to check mixed dispatch against a static handler
with the same repeated receiver and fixed target.

**What the outputs should say.** Pass `targets` unless noted.

| Objective | The network learns to say |
| --- | --- |
| `SquaredError` | One value. `precision=` weighs each feature by how far its errors can be trusted. A NaN target is missing. |
| `NormalLikelihood` | A value and how uncertain it is. The last layer has twice as many outputs: all the values, and then all the spreads. |
| `MixtureLikelihood(parts)` | Several values that are each possible, and how likely each is. |
| `QuantileError(quantiles)` | How the values are spread out. |
| `ChoiceLikelihood` | Which of several answers is right. Pass `answers`: the probability each should get. With `any_right=True` several may be right, and any of them will do. |
| `YesNoLikelihood` | Yes or no, for each output on its own. |

`probabilities(scores)` and `variances(spreads)` read what such outputs
stand for, and `NormalLikelihood` keeps every variance above a `floor`, so
that no network can claim to be certain.

**What an inner representation should be like.** Use these on a layer
that other networks read. The first two keep one that learns its own
targets from giving the same answer to everything.

| Objective | Asks that |
| --- | --- |
| `VarianceFloor` | Every neuron varies |
| `Decorrelation` | Different neurons say different things |
| `Invariance` | Two views of the same thing look the same |
| `DistanceContrast`, `CosineContrast`, `TripletContrast`, `Recognition` | Alike things are closer together than unlike ones |
| `Consequences` | Two situations differ as much as what follows them does |
| `Sparsity` | Neurons stay quiet unless they are needed |
| `LocalObjective` | Neurons vary, differ and stay quiet, by rules that each can follow on its own, one step at a time |

Those that compare things split each step's batch in equal parts: row one
of the first half goes with row one of the second, and so on.

`LocalObjective.add` processes the entire block in Elisa. Each row updates
the running statistics before contributing to the signals. The update rate
is divided by the batch size of one step, even for a long sequence. The loss
is the mean shortfall of the final standard deviations below the floor.

`measure(rates)` says how a representation is doing: how many dimensions
it really uses, how many neurons hardly vary, and how much they repeat
one another.

`teach(network, inputs, objectives, method=..., ...)` teaches one block by
any of four ways of finding each weight's share, `"reverse"`, `"traces"`,
`"forward"` and `"dynamics"`, so that they can be compared.

## How it runs

On a CPU, a trainer runs each layer's whole block as a few large matrix
products. Small ones stay on one thread, and a large one is cut into four
shares for several. On a Mac, large ones go to Accelerate, the system's
own library, which is faster than any number of threads. `backward()`
takes a long block a few hundred rows at a time, the last rows first, so
that what one layer asks of the next stays in the processor's cache.

Inputs and outputs are not copied. A buffer you pass to `forward()` must
stay as it is until `backward()` is done, and the rates you get back
change with the next `forward()`. Calls that train on thousands of rows
at once spend about one part in a hundred in Python, and small calls
more. So gather rows into large blocks where you can, and where small
steps learn better, let `RowTrainer.fit()` take many of them in one call.

`threads=` never changes a result. A Mac's results can differ from another
machine's in the last bits.

### Native row training

For custom sampling or loss rules, include `src/credit/rows.elisa` from
the matching Elisa Learn source distribution. It defines the CPU row
operations without a Python module. Link Accelerate on macOS. Use
`DenseLayer::neuron_count` rates per row and start with
`DenseLayer::parameter_count` zero gradients. Call `run_block` for one
step, fill the output signals, then call `reverse_block` and `step_block`.
The latter divides by the supplied count and clears gradients. Advance
Adam with `later_step(pace.adam, offset)` at zero-based update offsets.

Python callers can use `trainer.fit_native(train, *args, eta=rate, steps=n)`
with a trusted compiled entry point. It receives the two dense layer
arrays (buffers and models), a `DenseLayer::Pace`, the network batch
count, thread count and update count (all three `usize`), then the extra
arguments. Validate inputs before training. The entry borrows all state
exclusively and must complete exactly n updates on success. Its return
value passes through to the caller. Exceptions leave the Python step
counters unchanged and do not roll back native writes.

For inference, `trainer.rows_native(predict, *args)` supplies the same
two layer arrays and thread count before the extra arguments. The native
predictor owns input preparation and forward passes. It may change
activations and must preserve weights and optimizer state. Each successful
call counts as one logical row step regardless of internal blocking.
