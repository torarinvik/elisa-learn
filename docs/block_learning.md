# Block learning

`train_blocks()` on a `MultilayerGLE` or a `GLEPopulation` holds the
weights still for `block` steps, runs the exact reverse of those steps,
and then moves the weights once. It runs on Metal, CUDA and ROCm.
`BlockLearner` in [the native library](library.md#learning-in-blocks-and-on-a-gpu)
does the same on the CPU too, and keeps the whole training out of Python.
[Backends](backends.md#block-learning) describes how the GPU kernels run a
block.

## Settings

| Setting | What it does |
| --- | --- |
| `boundary="calibrated"` | What later steps owe a block's last step is the error neurons' estimate, scaled by a gain per neuron that the next block's exact reverse fits. `forgetting` weighs earlier blocks down. `"zero"` leaves that credit out, which is truncated backpropagation through time. |
| `whiten=`, `whiten_cut=` | Scales each frequency of a neuron's credit as GLE's error neurons would, without shifting it in time. `whiten=1.0` with `whiten_cut` at the layer's `tau_r` gives GLE's gain. |
| `whiten_band=` | Smooths the credit with this time constant, forwards and backwards, so the whitening does not amplify what lies above the signal. |
| `optimizer=` | `"sgd"` with `momentum=` and `nesterov=`, `"adam"`, `"gauss_newton"`, or `"empirical_fisher"`. |
| `damping=`, `curvature_decay=`, `probe_every=` | For `"gauss_newton"`: each layer's gradient is divided by a Kronecker-factored Gauss-Newton matrix estimated from random probes of the block's reverse, one every `probe_every` blocks (4 by default), with running means that decay by `curvature_decay`, and damped by `damping` (0.1 by default), relative to the mean curvature. `"empirical_fisher"` takes the same step with the empirical Fisher in place of the Gauss-Newton matrix: every `probe_every` blocks its factors take in the block's own training gradient instead of a probe's, so no probe runs. Device steps can run without NumPy. The Learn CPU extension can recover refused device inversions without NumPy. Install NumPy for host steps and factor inspection. |
| `trust=` | For `"gauss_newton"` and `"empirical_fisher"`: replays each block and keeps its step only where the block's loss is lower; the damping halves after a kept step, down to `damping_floor`, and quadruples after a refused one. Off by default, since the replay costs a forward pass per block. |
| `damping_floor=`, `step_bound=` | For `"gauss_newton"` and `"empirical_fisher"`: the least damping, relative to the mean curvature (0.01 by default), and the largest root mean square of a layer's step before `eta` (0.005 by default; `None` for no bound). A few probes leave directions of little curvature poorly measured, and an unbounded step along them can throw a layer into saturation. With the bound met, `eta` times `step_bound` is how far a layer moves per block, so the two are set together for each task. |
| `invert_every=` | For `"gauss_newton"` and `"empirical_fisher"`: inverts the damped factors after the first fold of a gradient into them and after every `invert_every`th fold from it, counted across calls, and the steps between reuse the inverses taken last. Every probe still updates the factors, and a change of damping, as the trust region makes, inverts them at once. Inverting a wide layer's factors can cost as much as the rest of a block, so `invert_every=2` or more makes the step cheaper at the price of steering by a curvature that is up to `invert_every - 1` probes old. As with `curvature_block`, the first Gauss-Newton call's value holds for the network from then on. 1, the default, inverts after every probe. |
| `curvature_block=` | For `"gauss_newton"` and `"empirical_fisher"`: a positive value reads each Kronecker factor as its diagonal blocks of about that many rows alone, as Distributed Shampoo does, so the inversion takes about the factor's rows times the block's rows squared in work instead of the rows cubed, and each probe's fold and each step's products a layer's weights times the block's rows instead of times the rows. A factor of `n` rows splits into `n // curvature_block` blocks, at least one and at most 16, of `n` divided by their count rows each, the last also taking the rows left over. Weights that the blocks set apart no longer share their curvature, so the step is cheaper but reads less of it; 0, the default, keeps every factor whole. Each factor keeps its diagonal blocks alone, zeroes elsewhere, and `learner.curvature` shows it so. |
| `matrix_precision=` | `"half"` lets the matrix products of blocks that run as spans, on CUDA, ROCm and Metal, read their operands rounded to half precision and sum in single precision, so that the matrix library can take them on a GPU's half-precision matrix units. The forward pass's products also add back what rounding each layer's inputs left out, so the inputs reach every layer as closely as single precision keeps them; the weights, and the reverse's and the gradient's operands, are read rounded alone. `"plain_half"` reads the forward's inputs rounded alone too, as PyTorch's automatic mixed precision does, which halves the forward products' work. See [the backends' notes](backends.md#block-learning). With `optimizer="gauss_newton"` or `"empirical_fisher"` on CUDA, ROCm and Metal, the products that fold a gradient into a wide layer's factors and those of its step read half-precision operands too, while the factors' inversion stays in single precision. The tapes, unless `tape_precision="half"`, the scans along time and the step's bound stay in single precision. `"single"`, the default, keeps every product in single precision. The passes of blocks that run as wavefronts or a layer at a time take no matrix products, so the precision leaves those passes as they are, while Gauss-Newton's products take it whatever the passes. `run_blocks()` takes it too. |
| `tape_precision=` | `"half"` keeps the rates that blocks running as spans tape on CUDA and ROCm as halves, in half the device memory, for the reverse and the gradient to read back; the scans along time still take each neuron in single precision, and the credits stay in single precision. It needs `matrix_precision="half"` or `"plain_half"`, whose products read the rates as halves anyway, and blocks of at least 64 steps, which run as spans, and raises `ValueError` naming what a call lacks, as it does on Metal, which keeps its rates in single precision. See [below](#rates-kept-in-half-precision). `"single"`, the default, keeps every rate in single precision. `train_sequences()` and `train_examples()` take it too. |

## Gauss-Newton steps

With `"gauss_newton"`, whitening and the band shape the gradient that the
curvature divides; the probes, and so the curvature, come from the plain
reverse. By default the damping stays where `damping` sets it and the
curvature is probed every fourth block; the trust region replays every
block instead and moves the damping by what the replay shows:

```python
loss = model.train_blocks(inputs, targets, block=90, dt=0.05, tau_m=0.05, tau_r=0.05, eta=1.0,
                          optimizer="gauss_newton")
# The trust region, starting from a damping of 1 and probing every block.
loss = model.train_blocks(inputs, targets, block=90, dt=0.05, tau_m=0.05, tau_r=0.05, eta=1.0,
                          optimizer="gauss_newton", trust=True, damping=1.0, probe_every=1)
```

A population keeps one curvature per network: each network probes with its
own noise, and the trust region judges each network's step alone.

## The empirical Fisher

`optimizer="empirical_fisher"` divides each layer's gradient by a
different curvature: the outer products of the training gradient itself,
which is called the empirical Fisher. A Gauss-Newton probe reruns the
block's reverse on random output errors to learn how the outputs move
with the weights; the empirical Fisher skips that pass and folds the
gradient the block has just taken, so a block that folds costs no more
than one that does not. Everything else is as for `"gauss_newton"`: the
same factors, damping, trust region, step bound, `curvature_block` and
`invert_every`, with `probe_every` saying how many blocks apart the folds
come. `probe_seed` does nothing, since there is no probe to draw noise
for.

```python
loss = model.train_blocks(inputs, targets, block=90, dt=0.05, tau_m=0.05, tau_r=0.05, eta=1.0,
                          optimizer="empirical_fisher")
```

The two curvatures measure different things. The Gauss-Newton matrix
measures how strongly the outputs respond to each direction the weights
could move in, whatever the targets; the empirical Fisher measures how
strongly the training gradient has pointed along each direction, so it is
large only where that gradient has been large. With whitening or the band,
the empirical Fisher folds the shaped gradient, the same one it divides.

### Choosing a curvature

Start with `"empirical_fisher"`. It folds the gradient the block has
already taken, so it needs no probe pass and folds faster than
Gauss-Newton does, and on classification its step steers at least as well
as the Gauss-Newton step. Since both take the same
settings, trying the other is a change of `optimizer` alone. The
Gauss-Newton probe is still the better choice:

- where the gradient grows small or noisy beside the curvature, as near
  a close fit to squared-error targets or with few samples to a block:
  the empirical Fisher shrinks with the gradient, and the step then leans
  on the damping alone;
- where directions the gradient has not yet taken matter, as when a
  network is trained on targets unlike those it has seen: the empirical
  Fisher is large only along directions the gradient has taken, while the
  Gauss-Newton matrix measures how the outputs respond to every direction.

`step_bound` bounds the root mean square of a layer's step per weight, and
a step of that size moves a neuron's weighted input by about the bound
times the root of the neuron's inputs. A bound that suits a network
therefore moves the neurons of a wider one further: when the layers grow
`k` times wider, divide the bound by the root of `k`.

On CUDA, ROCm and Metal the curvature and the step's products stay on the
device, for either curvature, while `damping_floor` is at least 0.001,
and where `invert_every` or a change of damping calls for an inversion
the device inverts the factors too; [the Gauss-Newton
notes](gauss_newton.md) say how, and how `matrix_precision="half"` or
`"plain_half"` takes a wide layer's fold and step with half-precision
operands on each of them.

There [the native library](library.md) takes all the blocks of a call at once,
so a checkout needs `make library`. Python goes from block to block only with
`before_step`, where the host keeps the curvature, and for a `curvature_decay`
outside [0, 1).

## Many sequences in one call

Training on a dataset of independent examples is a loop of
`reset_state()` and one `train_blocks()` call per example, and each call
crosses from Python to the GPU and back. `train_sequences()` on a
`MultilayerGLE` takes the whole loop in one call:

```python
# inputs: (sequences, steps, batch, inputs); targets: (sequences, steps, batch, outputs)
losses = model.train_sequences(inputs, targets, dt=0.05, tau_m=0.05, tau_r=0.05, eta=[0.004, 0.003, 0.002],
                               optimizer="adam")
```

Each sequence is one block with the zero boundary from a fresh state, and
one update, so the call ends where the loop would, to rounding. `eta` is
one learning rate for every sequence or one per sequence. The other
settings are those of `train_blocks()`, the trust region aside. The
inputs and targets may be NumPy arrays of FP32, which the call reads where
they lie, or iterables of sequences. When streaming sequences or whole
networks, the call copies each yielded block before requesting the next.
A producer may reuse or resize its FP32 storage between yields.

A network trained on the same examples epoch after epoch can keep them on
the GPU and send it only which examples make up each sequence:

```python
# inputs: (examples, steps, inputs); targets: (examples, steps, outputs)
examples = model.keep_examples(inputs, targets)
# batches: (sequences, batch), each sample's example number
losses = model.train_examples(examples, batches, dt=0.05, tau_m=0.05, tau_r=0.05, eta=0.002, optimizer="adam")
```

An example is one sample's sequence: its frames and its targets at every
step. `keep_examples()` copies them to the device once and returns them as
`DeviceExamples`. `train_examples()` is `train_sequences()` on the
sequences the numbers name, value for value, with the same settings, but
the device gathers each sequence's frames and targets from the kept
examples, so the host builds and copies no sequences at all. Any network
of the same widths on the same device trains on the same kept examples.

A `GLEPopulation` takes each network's own sequences, with shapes
`(networks, sequences, steps, batch, inputs)` and `(networks, sequences,
steps, batch, outputs)`, or one network's sequences for each network, and
returns each sequence's losses network by network. Every network learns
as it would alone, all in the same launches.

On CUDA, ROCm and Metal the GPU runs every sequence in turn: it zeroes
the neurons' dynamics before each, scales each one's learning rate, counts
Adam's steps, and runs Gauss-Newton's probes, inversions and steps between
a sequence's passes. Python's work is the same for one sequence or a
thousand. Where the device finds a damped curvature factor that is not
positive definite, it inverts the factors anew with their diagonals raised
a little, on CUDA and ROCm a little more for each refusal after, and only
where that fails too does Python invert them and the device go on from
the step it stopped before. Where Gauss-Newton's products
stay on the host, each sequence is a `train_blocks()` call of its own.
[The backends' notes](backends.md#block-learning) say how the device runs
the sequences.

## A forward pass in blocks

`run_blocks()` on a `MultilayerGLE` advances the network over inputs in
blocks and returns a layer's rates, without targets and without moving a
weight. Each block is the forward pass `train_blocks()` tapes, so it costs
what that pass costs: where the backend takes a block's layers as spans, a
long sequence takes a few launches per layer however many steps it has.
That makes it the way to score a network trained in blocks:

```python
model.reset_state()
rates = model.run_blocks(inputs, block=len(inputs), dt=0.05, tau_m=0.05, tau_r=0.05)
```

`rates` is a read-only FP32 snapshot of shape `(steps, batch, width)` of
the layer `record_layer` selects, the output layer by default. It agrees
with `run()` on silent signals with `record_layer` set, to rounding. The
network's state moves on over the sequence, so `reset_state()` starts the
next one afresh.

## Training at a coarser time step

A block costs what its steps cost. Where a task's inputs change slowly
against its time step, the network can learn from the same sequences at
`factor` times that step, in a `factor`th of the steps, and still run at
the task's own step afterwards. Three things go with the longer step:

- The inputs and targets, sampled at the longer step.
- Every time constant the task ties to its step, such as a `tau_m` or a
  `tau_r` equal to `dt`, whether a layer keeps it or a call passes it.
- Every longer membrane constant, matched so that one long step leaves of
  a neuron's potential what `factor` of the task's steps leave under a
  steady drive. Left as they are, the slower neurons forget too little in
  a long step, and the weights fit a network that the task's step does not
  run.

```python
def matched(tau, dt, factor):
    """The membrane constant at `factor` times the step `dt` that stands for `tau` at `dt`."""
    return factor * dt / (1.0 - (1.0 - dt / tau) ** factor)
```

A constant equal to `dt` comes out as the longer step itself, so the one
function serves every membrane constant. The network is built with the
matched constants and trained as any other; `with_time_constants()` then
gives a copy with the trained weights and the task's constants, to run at
the task's step:

```python
factor, dt = 3, 0.05
coarse = factor * dt
# `model`'s layers keep matched(tau, dt, factor) for each neuron's membrane constant.
loss = model.train_blocks(inputs[::factor], targets[::factor], block=len(inputs) // factor,
                          dt=coarse, tau_m=coarse, tau_r=coarse, eta=1.0, optimizer="gauss_newton")
# `task_tau_m` and `task_tau_r` hold, for each layer, the task's constant for each neuron.
fine = model.with_time_constants(tau_m=task_tau_m, tau_r=task_tau_r)
fine.reset_state()
rates = fine.run_blocks(inputs, block=len(inputs), dt=dt, tau_m=dt, tau_r=dt)
```

Score the network at the task's step, as above, and at the training's own
step too. While the two scores agree the step is short enough for the
task; once the score at the task's step falls behind, the step is too long
for the inputs. A longer step can also want more damping than the task's
step does, so set `damping` and `damping_floor` anew for it.

## Rates kept in half precision

With `tape_precision="half"` a span on CUDA or ROCm keeps its tape of
rates as halves, two to each word of the tape, in half the room
([`TapedRates`](../src/gpu/blocks/block_span.elisa)). The scans still take
each neuron in single precision: the forward pass's product writes a
layer's weighted inputs into the layer's credits, which the forward pass
leaves unused, and the scan reads them from there and writes each rate as
a half. The rates are kept without a power of two of their own, since a
half holds the rates of a hyperbolic tangent or logistic layer, which lie
within one in magnitude, to eleven bits down to about six in a hundred
thousand. The reverse reads each rate's slope and each output's distance
to its target from the halves, and a product whose inputs are a layer's
rates narrows them from the halves with kernels that read halves
(`from_halves` in
[`src/gpu/blocks/block_halves.elisa`](../src/gpu/blocks/block_halves.elisa)).
Their low halves are zero, so with `matrix_precision="half"` only the first
layer's inputs, which come from the examples, keep the bits a split adds.

## Between the gradient and the step

A block's step moves the parameters along the gradient the block summed.
`before_step=` splits the two: each block's gradient is summed on the
device, then your function is called with a `BlockPause`, and the step
follows once it returns. Without it, every block of a call goes to the
device in one submission; with it, each block is a submission of its own,
and a function that changes nothing leaves the parameters exactly as they
would have been.

```python
def before_step(pause):
    gradient = pause.gradient()             # FP32, layer by layer: the weights' row by row, then the biases'
    pause.set_gradient([value * 0.5 for value in gradient])

loss = model.train_blocks(inputs, targets, block=90, dt=0.05, tau_m=0.05, tau_r=0.05, eta=0.002,
                          before_step=before_step)
```

A pause says what has just happened in `kind`: `"gradient"` before the
step; with curvature steps also `"replay"`, after the trust region
replayed the block; and with `"gauss_newton"` also `"probe"`, after a
probe's gradient and before the curvature takes it. `"empirical_fisher"`
draws no probe: it folds the gradient the `"gradient"` pause saw. `block`
counts the call's blocks from zero, `steps` is the block's length, `batch`
its batch, and `networks` how many networks trained in it: one for a
network, every network for a `GLEPopulation`.

| Member | What it does |
| --- | --- |
| `gradient(network)`, `set_gradient(values, network)` | Read and replace a network's gradient |
| `calibration(network)`, `set_calibration(values, network)` | Read and replace what the calibrated boundary keeps: for each neuron, layer by layer, the running sum of products its gain is fitted from, then the sum of squares, then the gain the next block starts from |
| `losses` | Each network's loss over the block; a list you replace changes what the call returns and what the trust region compares |
| `memory` | A `BlockMemory`: the block buffer's address, its length in FP32 values, the CUDA or HIP stream or Metal command queue that orders work on it, how many values each network keeps there, and how many of those are its gradient |

Device access through the pause and its copies ends when `before_step`
returns or raises. Later gradient, calibration and memory access raises
`RuntimeError`. Block metadata, losses and arrays already read back remain
available. Keep a copy of the gradient if you need it for later analysis.

The setters check that every value is finite before writing to the device.
The CPU extension scans packed FP32 arrays without copying them. GPU-only
builds without that extension warn and use Python for this check.

The address in `memory` lets code that works on the device itself, such as
a library that adds gradients across GPUs, read and write the gradient
without copying it to the host. On Metal it is memory the host shares with
the GPU; on CUDA and ROCm it is device memory, ordered by the stream. It
holds until the next block runs. The raw address cannot be revoked. Order
all work on the supplied stream or finish it before returning.

### A batch split among processes

Several processes can train one network together by each taking part of
every batch: each process sums its part's gradient, the processes add
their gradients in `before_step`, and every process takes the same step.
Each gradient is a mean over its own part, so the whole batch's gradient is
the parts' gradients weighted by their share of the batch. The calibrated
boundary's sums are sums over the batch too, so they are added in the same
way, and the gains recomputed from them.

Gauss-Newton's probes draw noise for each sample. `first_sample=` and
`whole_batch=` say that the call's batch is the samples from `first_sample`
on of a whole batch of `whole_batch`, so each sample draws the noise it
would draw in the whole batch, and the parts' probes add up to the whole
batch's.

