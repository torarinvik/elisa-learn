# Benchmarks

Each benchmark runs from the repository root as a module, with the devices
to compare as its arguments.

## Context adaptation

Run `python3 -m benchmarks.learning.context_budget --cpu-budget 10` with the
same compiler and runtime as the objective benchmarks below. Limits of 5
and 1 are also supported. Each sample fits 128 consecutive batches of 32
rows at one hidden width (48 or 256), using seed 5 and a fixed stream
of FP32 observations, targets and unsigned context indices. Data generation
is outside the sample. Each timed call includes validation, binding,
workspace allocation, gathering, inference, objective evaluation, reverse
credit, gate updates and loss construction. One warm-up precedes four
measured windows. The separate row API supplies a numerical reference
with 768 verified crossings per window. Its final gate tables must agree
with the one-call path.

## CPU budgets for objective batches

Run `python3 -m benchmarks.objectives --cpu-budget 10` for public objective
batches and `python3 -m benchmarks.stateful --cpu-budget 10` for direct and
dynamic stateful dispatch. Add `--mixed` to compare a static handler with a
runtime collection that evaluates a moving target twice around a fixed target.
Both paths must produce byte-identical signals, totals, losses and sizes.
Use `--cpu-budget 10` for the current milestone, `--cpu-budget 5` for the intermediate target and `--cpu-budget 1` for the strict check.
The instrumented mode requires a POSIX CPU clock, a C compiler, Python
headers, Stage1 (`ELISAC`) and its matching `ELISA_RUNTIME_OBJ`.
It builds a temporary optimized extension and checks results against
the same reference used by the ordinary benchmark.

The objective CPU gate also compares two single-call `RowTrainer.fit`
runs over 512 examples in batches of six. One requests 24 epochs. The other
requests up to 32 and stops after 23 epochs without a qualifying improvement.
Both must finish 24 epochs with identical losses, model state and Adam
step counts. Each policy has its own native entry and CPU samples.

Each sample records the calling thread's CPU around the control and inside
the selected Elisa call, both on the calling thread's CPU clock, and the
process CPU around the control. Argument conversion, result handling, timer
overhead and process CPU beyond the calling thread and accounted worker tasks
count against the allowance. The residual is an upper bound on Python CPU,
except that CPU on other threads below one tick of the process clock (1 µs on
macOS) can go unseen; the calling thread's clock resolves 42 ns there, so a
single call of tens of microseconds is gated without charging the coarser
clock's tick to it. Worker CPU must fit both the process sample alongside
the caller (allowing one process clock tick) and any measured native call
interval alongside the native part of the caller. The command checks the
expected crossings per sample and compares exact CPU ratios against 10%,
5% and 1%. Only displayed percentages are rounded. A single sample above
the selected ceiling fails the control. The first run of each
control warms up lazily bound symbols and caches: it is printed and its
crossings are checked, but it is not gated. Keep the default
workload sizes for comparisons. For objectives, stateful dispatch and estimation,
`--repeats` includes the warm-up and must be at least two in CPU budget mode. Stateful dispatch starts with packed
arrays and measures only that interface.

A control that is not itself a sustained native workload names the native
control a sustained caller uses instead, and passes only if that control
passes. Its kind is a reference implementation, a conversion of Python
objects, a single step dominated by its crossing, or setup. Its own shares
are still printed in full. The native control must be measured earlier in
the same run under exactly one name.

## Estimation and policy CPU budgets

Run `python3 -m benchmarks.estimation --cpu-budget 10` with the same build
requirements. It measures the batched public calls of Kalman filtering,
particle walks, categorical prediction and smoothing, mixture trust and the
UCB, Thompson and linear bandits, at the sizes of
`benchmarks/prediction` (including `bandits.py`). Each control runs once on the
installed extension for its reference state, then 32 times unmeasured on
the instrumented one before its samples, as a sustained caller would.

## Behaviour CPU budgets

Run `python3 -m benchmarks.behaviour --cpu-budget 10` after `make library`. It
builds the library's functions with clocks around them and measures small and
large models of a world, corrections and filters of contexts. Without a budget it prints the time of
each call.

## Multilayer CPU budgets

Run `python3 -m benchmarks.multilayer --cpu-budget 10` with the same build
requirements. Each configuration measures three consecutive calls on one
network, including the first binding. Both SGD and Adam run with and without
a recorded trajectory. The check compares every result and the final
checkpoint with the installed CPU extension. Unpacked controls include
conversion of individual frames. The packed control starts with immutable
FP32 inputs. The 2-3-1 network at 128 steps is a single step of the same
network run on 4,096 packed steps.

Two additional controls time five consecutive calls to `fit` on packed
sequences. Each call trains for two epochs on one CPU thread. A native call seeds
and generates the permutation. A second call applies the same order and
repetition to both input and target frames directly into the training
chunk. The third trains the sequence. The gate checks two calls to each
entry per fit, the losses and the final checkpoint.
The first call includes initial binding and has a separate allocation control.

Two host gathering controls start each sample with kept FP32 examples and
32 different packed index schedules. They include allocation of the first
output pair, snapshotting and checking each schedule, and gathering both
frames and targets. The gate verifies 32 validation calls and 64 gathers
per sample. These controls measure host preparation only. They do not
exercise device transfers or GPU execution.

Four replay controls alternate two distinct packed schedules for 16 calls
per sample. Each call snapshots mutable input or shares a complete immutable
buffer, checks the indices, counts observed successors and computes the
per-batch loss scales. Each sample requires 16 native calls. The controls
check scales against independent sums. They measure preparation
of fresh schedules, excluding device submission and GPU training. A fifth
control starts from signed 64-bit index buffers. Elisa narrows the words
into owned 32-bit storage and validates and normalizes the schedule in
one call per preparation. The same narrowing path accepts native-endian unsigned
64-bit buffers.

The FP32 replay history control calls `keep_replay` with contiguous
immutable and mutable-backed histories and with strided mutable views.
It includes shape checks,
target staging and preparation of the pointers passed to the backend.
A host fixture replaces device upload so the control can run without
a GPU. For strided input the timer credits only the block copy itself,
with buffer acquisition, bytes allocation and publication counted as host
work. The contiguous mutable case warms the bounded input staging
buffers before measurement, and includes both Elisa input copies on
each preparation.

To isolate timer cost, run
`python3 -m benchmarks.multilayer --cpu-budget 10 --compare-replay-clocks`.
This diagnostic links two bindings to the same optimized kernel object.
Both time process CPU around each complete sample and thread CPU inside
each kernel. One also reads process CPU before and after every crossing.
It runs both orders, includes the first sample and fails if either variant
exceeds the ceiling. Use the full multilayer command for acceptance.
No timer cost is subtracted from the results.

The ridge control fits 512 packed observations with 64 features and eight
outputs. It includes factor initialization, working copies, a batch update,
a coefficient solve, prediction and variance. Each sample checks the result
against sequential updates. This measures the regression component alone.
It excludes predictor snapshots and action selection.

The menu controls measure uncertainty, object forecasts and packed
forecasts separately on 512 actions. The composed case shares a learned
factor. The independent case learns one factor per action. Both compare
all results against single-action calls. Each timed sample uses cached
coefficients and includes snapshot checks and result construction.
The sustained form is `predict_into` from live activity with reusable
double arrays, measured first and compared to the scalar reference.
Fresh packed arrays, variance tuples and forecast objects are conversions
of it, and so are two more independent packed controls that read live
activity on every call: the direct control calls `predict_packed()` with
no snapshot and includes both layer copies, and the fresh control
constructs a public snapshot as well. Both require the native FP32
readout entry. The controls are stateless, so each runs 64 ungated calls
before its samples: CPython specializes the adapter's bytecode only after
several calls, and the first few cost several times as much as later ones. The ridge control above
measures the solve after an update.

Checkpointed CPU successor training compares action lists with pre-encoded
uint32 inputs on the same 4,096 steps and batch of 32. After one warm-up
update, each of five measured updates includes the public API, binding and
native training. For the two 4,096-row fixtures, materialized lists and tuples
first make one Elisa call to check exact row types without invoking Python
equality. The entire classification call counts as host CPU. Eight more
calls encode 512 rows each. Each encoding call validates
indices and encodes missing values in a slice of the final buffer. The replay target
controls count the same conversion before packing targets. Both include
Python binding conversion and any row snapshots in the CPU budget. Bindings
with `__elisa_stable_i64_rows__` read plain integer rows directly and
snapshot mutable rows before an index callback. Older bindings receive
tuple snapshots from the caller. The streaming control passes an iterator
over the same 4,096 rows. One call consumes the stream and a second trains
the model. Each row is consumed before the producer can reuse its storage.
The entire streaming call is charged to host CPU because it drives Python
iterators and index callbacks. Prefer packed codes for sustained training.
Both installed and instrumented training runs must match all six
losses and the final state of a list-based reference. A separate seventh
update measures peak traced allocation on the warmed predictor.

Six outcome controls use 32,768 transitions, five actions, eight distinct
events and missing observations. Two compare raw event objects and compact
codes through the public CPU training API on 1,024 steps of 32 examples.
Both runs must reproduce six losses and the final state of raw training.
After one warm-up, each measured call includes native schema validation
and training in one crossing. Raw input uses an additional call to match
immutable schema events. The full conversion call counts toward host CPU
because it reads Python objects.

The other four measure host preparation of direct and replay targets with
a retained staging buffer. Replay uses 1,024 histories of 32 steps each.
Both indexed and composed layouts must match dense one-hot targets byte
for byte and produce identical observation counts. Each preparation
validates the event schema and packs the targets in one native call. The compact controls
start with immutable codes prepared once. They exclude device transfer
and execution. The raw CPU control includes encoding on every update.
Each layout is gated on 64 back-to-back preparations; one preparation
alone is a single step of them. Replay targets from action lists are
conversions of the encoded control of the same layout.

Eight direct GPU target controls measure host preparation for 1,024 steps
of 32 examples, with five actions and eight features. They compare action
lists and encoded inputs for both dense masks and interleaved coefficients.
Each layout runs with fresh output allocation and with a retained staging
buffer. Fresh expansion fills private bytearray storage before publishing it.
The instrumented build times only the expansion kernel so allocation and
publication remain host costs. Each sample includes one expansion call. Lists also
require one row classification and two encoding calls; they are conversions of the encoded
control of the same layout. Each layout is checked against independent
per-action patterns. Device transfer and execution are outside these controls.

A temporary copy of the dense kernel times each worker's frame loop,
including its phase barriers. Each worker writes one duration to a separate
slot. The caller collects the slots after the nursery joins. The gate credits
the calling thread and these measured worker durations. Work performed
inline on the calling thread gets no second credit. Worker startup, teardown
and unrelated threads remain in the residual. The report retains the
calling-thread-only residual. Worker durations that, with the calling
thread's CPU, exceed the sample's process CPU invalidate the sample.
`--compare-replay-clocks` also reads the process clock around each call, a
diagnostic whose clock reads are charged to the host; the gate does not.

Wall times and median throughput use the installed extension. Separate calls on a fresh
network measure peak Python-traced bytes per call, excluding allocations
already live at the start of that call.

## Teams of experts

`python3 -m benchmarks.teams` trains teams of 3, 32, 128 and 512 experts, of
which each row uses two, on batches of 32 rows. It trains each team in four
ways that must end in the same answers, weights and moments, and prints the
time of an optimizer step and the rows per second of each:

- `whole`: 1,792 steps in one call of `ExpertNetwork.train_routes`, as a
  program trains that wants no more of Python than that;
- `packed`: 28 steps in a call, from a catalogue of batches;
- `listed`: the same from a list of `TrainingRoute`, which Python packs;
- `single`: a call for each part of a step.

`--accumulate` trains on two routes per step, one of which explores, and
`--optimizer adam` or `--momentum 0.8` changes how the weights follow.

Add `--cpu-budget 1`, `5` or `10` to check how much of the CPU time Python
takes. The command then trains the teams again through a library with clocks,
which must not change what they learn, and checks how often each function of
the library is entered. The limit binds `whole`. The other forms are reported
beside it: they cross into Elisa more often for the same work. This needs a C
compiler and the library and headers that `make library` builds, and no Elisa
compiler. `benchmarks/_library_budget.py` makes such clocks for any part of the
library: it wraps every function that the headers declare.

## Available benchmarks

| Command | What it measures |
| --- | --- |
| `python3 -m benchmarks.prediction.kalman` | Compare Kalman smoothing into reusable arrays with constructing belief objects. Measures the backward pass including Python preparation and output. |
| `python3 -m benchmarks.prediction.categorical` | Compare elapsed prediction with repeated single-step CPU kernels for two and sixteen states. Use `--steps` and `--repeats` to vary the workload. Peak Python allocations exclude native storage. CPU outside the extension excludes binding work and cannot certify the Python budget alone. |
| `python3 -m benchmarks.teams` | The time of an optimizer step and the rows per second of teams of experts as their number grows, in one call, in short ones and step by step. |
| `python3 -m benchmarks.stateful` | Build the native benchmark with Stage1 (`--compiler` or `ELISAC`). Compare direct and dynamic dispatch for three stateful terms per batch. Checks all outputs before timing. Set `--rows`, `--batches` and `--repeats` to vary the workload. One extension call runs all batches with prepacked input and one batch of scratch. |
| `python3 -m benchmarks.objectives` | Compare CPU signal batches and individual objectives with identical inputs. Use `--rows` and `--repeats` to change the workload. The separate timing pass includes validation, packing, reports and timer overhead outside the extension. Time inside the extension includes Python binding work, so this measure alone cannot certify the Python CPU budget. |
| `python3 -m benchmarks.devices cpu metal` | Training on each device, here the CPU and Metal; name `cuda` or `rocm` for those backends. `--sweep` compares batch sizes, and `--phases` times each phase of a GPU's training step. |
| `python3 -m benchmarks.equal_quality ridge`, `blocks cuda` | How long the processor and a GPU take to the same result: a ridge fit with the error of its weights against the serial FP64 fit, and block training until the processor's loss is reached. |
| `python3 -m benchmarks.population cpu --cpu-budget 10` | Two shuffled CPU epochs with held blocks and repeated frames. The C library takes each fit in one call. Checks full and split passes, with and without clocks: losses, final state, the number of calls, allocation peaks and CPU per sample. Needs what `make library` builds. |
| `python3 -m benchmarks.population cpu cuda` | A population against the number of networks trained together. |
| `python3 -m benchmarks.compare_torch cpu cuda` | The library beside the same training step in PyTorch, eager, compiled and, on CUDA, as one graph per chunk, and how far each one's weights end up from the library's. It needs PyTorch. |
| `python3 -m benchmarks.compare_backprop --device cuda` | A whole-sequence block update beside backpropagation through time in PyTorch, on one GPU. It needs PyTorch. |
| `python3 -m benchmarks.mnist1d_race --data mnist1d_data.pkl --arm ARM` | Training the MNIST-1D network to held-out accuracy with the library and with backpropagation in PyTorch, on one GPU. `--budgets 60,120,240` measures time to accuracy instead: the held-out accuracy each arm reaches in each budget of training seconds, its learning rate annealed within the budget. `--arm torch_fisher` takes the library's empirical-Fisher step in PyTorch ([`torch_fisher.py`](torch_fisher.py)), so that the library and PyTorch race on one algorithm. It needs PyTorch and the MNIST-1D pickle. |
| `python3 -m benchmarks.multilayer` | A multilayer network's training step on the CPU. |
| `python3 -m benchmarks.estimation --cpu-budget 10` | CPU outside Elisa for batched filters, smoothing, mixture trust and bandit policies. |
| `python3 -m benchmarks.behaviour --cpu-budget 10` | CPU outside Elisa for learning, following and planning with world models, for learning corrections and for recognizing contexts. |
| `python3 -m benchmarks.hidden_reward` | What a hidden layer learns from delayed rewards, beside one that stays fixed. `--start random` gives it ordinary initial weights instead of ones blind to the cue. |
| `python3 -m benchmarks.learning` | Whether the ways to learn do what they are for, each beside the same learner without it: rewards that come late, detail that does not matter, tasks that conflict, rules that change back, noise that cannot be learned, things out of sight and poor sensors. It takes about a minute. Name one, such as `conflict`, to run it alone, and use `--seeds` for more runs or `--json` for figures. |
| `python3 -m benchmarks.two_layer` | The median microseconds per step of a two-layer network. |

`torch_reference.py` is the library's training step in PyTorch, and
`backprop_reference.py` the network block learning trains, trained by
backpropagation through time. The tests check the first against the
library where PyTorch is installed. The library itself never needs
PyTorch.
