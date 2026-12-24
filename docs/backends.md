# How the backends share out a training step

Every backend computes the step the README's "How a training step works"
describes. This page says how each one spreads that work over threads or
GPU dispatches, and how it keeps the bits of taking the work in order.

## CPU

On macOS the system matrix library handles large products when every
dimension and leading stride fits its signed 32-bit interface. Before
calling Accelerate, Elisa checks the last accessible element of each
matrix, accounting for padding and transposition. Other layouts use
the native row kernels. `MatrixProducts::fits` checks strided row, scale
and output extents without overflowing offset calculations. The serial
and threaded row entry points reject invalid layouts before writing.
Zero scale strides broadcast a factor across runs or terms. Run `make test-native-matrices` to check these
bounds and the padded multiplication example.

The CPU backend runs a chunk in Elisa. A layer with enough work spreads
over threads: samples are independent while the neurons advance, and
outputs are independent while the drives are summed and while the weights
learn. Each phase splits into runs, and every thread takes the next run
nobody has taken, so a faster core takes more runs. The threads start once
per chunk and wait for each other at a barrier between phases, so even a
layer of a few dozen neurons is worth sharing; a layer with too little work
is stepped by one thread while the others wait. A layer with many weights
is shared even for a sample or two, since each thread then reads only its
share of the weights. A network whose layers are
all small sweeps the whole network instead: each run of samples advances
through every layer, then every layer learns at once, so the threads meet
twice a step rather than after each layer's phases. Meeting less often,
such a network is shared on less work, though never by more threads than
it has runs of samples. Backward weights that
learn keep a network layer by layer. `threads=` on `run()`
and `train()` caps how many are used, and defaults to the available cores
up to sixteen. The result is the same bits on any number of threads. The
drives, the feedback and the weight gradients each take four samples, or
four outputs, at a time, so every weight row loaded serves four totals;
each total still adds its rows in order, so the bits match taking them
one by one. A layer as narrow as four inputs takes them this way too.
Once a sample's drives are written, its neurons advance eight at a
time: a block loads all it reads before it stores anything, so the
eight updates run side by side, each the one its neuron makes alone.

A population's networks share nothing, but each one's steps follow each
other, so no two threads step one network at once. Each network's chunk is
cut into pieces of four steps, and a thread claims the unfinished network
with the fewest pieces done that no other thread holds, steps it through
one piece and lets it go. A piece carries on the squared error its network
has summed so far and draws the noise of its own steps, so the bits match
stepping each network alone. A population with more networks than
sixteen whose chunk fits in half the shared cache takes, by default, a
thread for every available CPU, up to thirty-two and one per network,
rather than sixteen: its networks share nothing to wait on, and a core's
second thread hides the waits of the first. A larger chunk keeps the usual
default, since two threads on one core would then evict each other's data.

A layer with sixteen outputs or more keeps a copy of its weights with
inputs as rows, grouped into panels of sixteen outputs whose rows sit side
by side. A run sums the drives of one panel for every group of four
samples, a chunk of inputs at a time, so the chunk's rows stay in the
nearest cache while each group adds them. A run also learns one panel,
four inputs at a time, from the panel's errors copied side by side. Such a
layer fuses each product into its sum.

A narrower layer rounds each product before adding it. With fewer than 64
inputs it sums each drive over its own row of the weights, four samples'
sums side by side, so each addition waits only on the one before it in its
own sum, and writes the four samples' drives before advancing their neurons.
With more, each of those sums would be one long chain of additions, each
waiting on the one before, so the layer keeps a single panel and each run of
four samples sums its own drives by input, which gives the same bits.

With `vectorized=True`, a layer of 64 inputs or more sums each drive over
its own row in any order and keeps no copy. Each run of four samples sums
the drives of two outputs at a time, so every row of the weights is read
once for the four samples rather than once for each. Samples past the last
group of four sum their drives one at a time. A plain layer that is not
swept with its network writes these drives in a phase of their own, ahead
of its neurons: each run there takes four samples and a block of 64
outputs, so even a small batch has many runs to share out, and the runs of
one block read the same rows of the weights one after another. A batch of
fewer than four samples keeps its drives with its neurons.

The trainers that learn from signals [share out their work in their own
way](signals.md#how-it-runs).

## Metal

Metal, CUDA and ROCm run the full update
on the GPU and reuse model state and workspace across calls. A GPU
loss-only call returns one scalar. Requesting a trajectory also reads
back the recorded rates.

`fit` is one call to the library, which hands the GPU one pass after another
([`src/networks/gpu_fit.elisa`](../src/networks/gpu_fit.elisa)). The host takes
a pass in one call too
([`src/gpu/passes.elisa`](../src/gpu/passes.elisa), which the three hosts
share): it gathers the chunks in the pass's order, repeats frames, and
counts Adam's steps, and looks between chunks for a Ctrl-C. A pass that leaves
the weights still, and the frames that a score needs, run forward in blocks
of steps. With `timed=True` the passes that learn take each phase of a step
apart, which is slower and comes to the same up to rounding, and
`device_metrics` has the time of each phase over the whole fit. `run` and
`train` take `timed` too. CUDA and ROCm can do so for a single network of
layers that take the matrix path. For any other, `phase_seconds` stays None. A
model with a `train` of its own goes through that chunk by chunk instead, to
the same result.

The Metal host is written in Elisa
([`src/gpu/metal/metal.elisa`](../src/gpu/metal/metal.elisa)). It calls Metal through the
Objective-C runtime
([`src/gpu/metal/objc_runtime.elisa`](../src/gpu/metal/objc_runtime.elisa)). The kernels
([`src/gpu/metal/metal_training_kernels.elisa`](../src/gpu/metal/metal_training_kernels.elisa))
are Elisa too, and run the work the CUDA and ROCm kernels share
([`src/gpu/training.elisa`](../src/gpu/training.elisa)). They are compiled
to Metal Shading Language with `-emit msl`, which the device compiles when
the first Metal model of a process is created. Every later model, copy and
population reuses those compiled kernels, and each holds its own reference
to them, so a model stays
usable however long it outlives the others. `"metal"` opens the system's
default GPU; `"metal:1"` opens the second GPU `MTLCopyAllDevices` lists, and
each numbered device compiles the kernels once for its own models.

A chunk's work on Metal is a list of segments: each layer's forward pass,
feedback and updates, step after step. The host
([`src/gpu/metal/metal_schedule.elisa`](../src/gpu/metal/metal_schedule.elisa)) puts every
segment in the earliest dispatch that follows all earlier segments it shares
written state with. Segments in one dispatch therefore run side by side, the
later layers of one step beside the first layers of the next, and the result
is the same as running them in order. A chunk with a layer large enough to
fill the GPU alone gains nothing from sharing, so each of its segments gets a
dispatch of its own, as does every segment under phase timing.

A dispatch tells all networks of a population the same step. Where they have
taken different numbers, a kernel of its own takes every dispatch, and reads
from a table which noise and which of Adam's corrections each network's step
has. A chunk asks once whether the numbers make a difference, so the kernels
of all others know nothing of it. On CUDA and ROCm such a chunk also has a
kernel of its own, which works both out from the numbers of each network.

The kernels take a network's velocities and second moments as they find them. Where
a call goes on by another kind of descent than the one before, the library empties
those of the networks concerned on the device before the first step. A library that
drives a lent trainer itself asks for that with
`elisa_learn_device_network_begin_descent`.

A lone network of layers of at most 64 neurons, with little work in a
step, sweeps instead. Each step's forward passes and feedback, through every layer, take
a single dispatch, in which each threadgroup takes a few samples through
the layers in order, its threads sharing out each layer's outputs and then
its inputs. A sample's neurons need nothing of another sample's, so the
threadgroups never wait on each other, and a step costs one dispatch for all
its layers rather than one or more for each. The updates, which sum over the
batch, follow in a dispatch of their own. A population, or a network with
more work in a step, keeps the GPU busier when the later layers of one step
run beside the first layers of the next, so it does not sweep, and phase
timing takes the layers one at a time.

In a large segment each Metal thread takes a group of up to sixteen
samples, or of up to sixteen outputs while the weights learn, so every
weight or input it loads serves the whole group. A segment takes the
largest groups that still leave it enough threads to keep the GPU busy, and
a small one takes one item per thread. A thread loads the values it sums
four at a time, and a small group loads several fours before adding any,
so its loads wait on memory together. Where a layer's outputs leave its last
group short, that group's weights learn one at a time. A thread that sums
alone, such as the one that adds up a network's squared errors each step or
one that learns a bias or a small layer's weights, loads sixteen values
before adding any. Each sum still adds its terms in order, so the bits match
taking the items one at a time.

What a population's `to_device()` or a network's `keep_examples()` keeps
on Metal lies in a buffer of its own that the CPU and GPU share
([`src/gpu/metal/metal_kept.elisa`](../src/gpu/metal/metal_kept.elisa)).
Each one holds its own claim on the device, so it stays valid however long
it outlives the trainers that read it. On Metal neither a kept chunk nor a
host's crosses to the device, so a chunk copies its frames and targets from
a kept buffer as it copies them from the host's memory; the host refuses a
kept buffer that holds fewer values than the chunk reads.

A chunk's dispatches are recorded into one command buffer, which is then
committed to the device and waited for before its results are read
([`src/gpu/metal/metal_commands.elisa`](../src/gpu/metal/metal_commands.elisa)).
Metal stops the process if a dispatch is recorded into a committed buffer
or a buffer's encoder is let go without being ended, and a wait for a
buffer that was never committed never returns. So the host gives a
command buffer a type for each of its states, recording, committed and
completed. A buffer moves from one state to the next only by being handed
to the call that takes it there, and only a completed buffer tells how
the device ran it. The compiler refuses a program that records into a
committed buffer, waits for one that was not committed, or reads the
outcome of one that has not completed. Phase timing commits each timed
piece in a buffer of its own and reads the pieces' times only once the
chunk's buffer, committed after them all, has completed.

Matrix products, which Metal Performance Shaders takes
([`src/gpu/metal/metal_matrices.elisa`](../src/gpu/metal/metal_matrices.elisa)),
and copies between buffers are encoded into the command buffer itself, and
Metal stops the process if anything is encoded there while a compute
encoder is open. So a recording buffer may pause, which ends its encoder
and leaves it in a fourth state, between encoders, that takes matrix work
and copies but no dispatch; it then resumes recording with a new encoder
that has the trainer's buffers bound again. The Metal command buffer is a
private field of the buffer's type, which only the module that encodes
matrix work, copies and dispatches reaches, so the compiler refuses matrix
work encoded while an encoder is open and a dispatch recorded while none
is. The device runs everything in one command buffer in the order it was
encoded. Where the device cannot make the command buffer, an encoder, a
matrix kernel or a copy, the buffer remembers which, records nothing
more, and the call fails with that reason once the buffer has completed.

Block learning has [kernels of its own](block_kernels.md).

## CUDA and ROCm

The CUDA and ROCm backends are written in Elisa and share their host and
kernels. The host
([`src/gpu/gpu_session.elisa`](../src/gpu/gpu_session.elisa),
[`src/gpu/gpu_copies.elisa`](../src/gpu/gpu_copies.elisa),
[`src/gpu/gpu_host.elisa`](../src/gpu/gpu_host.elisa) and, for wide layers,
[`src/gpu/gpu_matrices.elisa`](../src/gpu/gpu_matrices.elisa)) reaches the GPU
through a `Driver` module: the CUDA driver API, cuBLAS and cuSOLVER
([`src/gpu/cuda_driver.elisa`](../src/gpu/cuda_driver.elisa)) for NVIDIA
GPUs, HIP, hipBLAS and rocSOLVER
([`src/gpu/hip_driver.elisa`](../src/gpu/hip_driver.elisa), with the
inversions in [`src/gpu/newton/hip_inverse.elisa`](../src/gpu/newton/hip_inverse.elisa))
for AMD GPUs.
[`src/gpu/cuda.elisa`](../src/gpu/cuda.elisa) and
[`src/gpu/rocm.elisa`](../src/gpu/rocm.elisa) each pair one driver with
the host. A model opens the GPU its device names, `"cuda:1"` the driver's
device 1, and `"cuda"` alone device 0; on CUDA it takes that device's
primary context, which every model on the device shares.

The host queues copies and launches on a trainer's stream and goes on
while the device runs them. Until the stream has run them, host memory a
copy fills still holds its old values, and host memory a copy reads must
not change. So work queued has a type of its own
([`src/gpu/gpu_queue.elisa`](../src/gpu/gpu_queue.elisa)), queued or
arrived. Only waiting for the stream turns queued work into arrived work,
and whatever reads the losses, solver reports or event times that copies
and launches leave takes the arrived work. The compiler then refuses a
read before the wait, and since queued work must be used up, it also
refuses an entry point that returns before waiting. The wait happens
even after a failure, so a failed chunk's leftover work has drained
before the trainer is used again.

The solvers that invert the Gauss-Newton step's wide factors work on
streams of their own, the lanes, which meet the trainer's stream twice in
every inversion: the lanes start only after the work queued before them,
and the trainer's stream goes on only once every lane is done. A round of
the lanes has a type of its own as well
([`src/gpu/newton/newton_lanes.elisa`](../src/gpu/newton/newton_lanes.elisa)),
forked or joined. Work goes onto the lanes only with a forked round in
hand, and a round must be used up, which only a joined round can be, so
the compiler refuses an inversion that leaves the lanes unjoined.

The kernels ([`src/gpu/gpu_kernels.elisa`](../src/gpu/gpu_kernels.elisa))
use the standard library's GPU module, so the same source compiles for
both. For CUDA they are compiled to PTX, which the NVIDIA driver compiles
for the installed GPU when a model is created; `CUDA_KERNEL_TARGET` on the
build command sets the oldest GPU generation they support, `sm_70` by
default. For ROCm they are compiled to a code object for one GPU, which
HIP loads as it is; `ROCM_KERNEL_TARGET` names that GPU, the installed one
by default.

Both pick one of two paths per chunk. Small layers, every population of more
than one network, and every network with a softmax layer or a layer with
time constants or backward weights of its own run the whole chunk in a
single kernel launch. Once any other network's largest forward pass reaches
about a million multiply-accumulates, or its largest layer has 16,384
weights whatever the batch, each phase becomes a cuBLAS or hipBLAS matrix
multiply, whose summation order can differ from the CPU's in the last bits.
Phase timing uses the matrix path, whatever the size, so it covers a single network without those kinds of layers. A layer that
keeps moments for momentum or Adam has its summed weight gradients written
by one multiply, and a kernel then moves each weight through its moments.
The matrix path keeps each step's squared errors apart and adds up the loss
once the chunk's steps have run: one block per step sums that step's errors,
all steps side by side, and one thread then adds the steps' sums in order.

Each chunk's inputs and targets are copied to the device ahead of its
kernels, on the same stream. A population's `to_device()` copies them once
into device memory of their own, which later chunks copy from on the
device instead of from the host.
