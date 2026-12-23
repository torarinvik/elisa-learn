# How a GPU takes a block of steps

[Block learning](block_learning.md) runs many steps before it moves the weights
once. This page says how the GPU kernels share a block out, and what they keep
between calls. [The backends](backends.md) have the rest.

`train_blocks()` runs kernels written in Elisa
([`src/gpu/blocks/block_kernels.elisa`](../src/gpu/blocks/block_kernels.elisa)), which
the compiler writes as Metal Shading Language with `-emit msl` for Metal,
and as PTX or an AMD code object of their own for CUDA and ROCm, which a
trainer loads the first time it learns in blocks, so that a network that
never does loads only the other kernels. They share the
neurons' arithmetic with the CUDA and ROCm kernels
([`src/gpu/training.elisa`](../src/gpu/training.elisa)). The Metal host
([`src/gpu/metal/metal_blocks.elisa`](../src/gpu/metal/metal_blocks.elisa)) encodes a
whole chunk in one command buffer; the CUDA and ROCm host
([`src/gpu/gpu_blocks.elisa`](../src/gpu/gpu_blocks.elisa)) queues the
same launches on its stream and waits once, after the chunk's last block.
Both lay out the block buffer and the table of layers as
[`src/gpu/blocks/block_host.elisa`](../src/gpu/blocks/block_host.elisa)
says, and each block takes at most one launch per phase, spans aside. Each launch
covers every network of a population: the table of layers holds each
block's layers network by network, each entry pointing at its network's
state and its share of the block buffer, and a thread finds its network
from its place in the launch. A threadgroup below is what CUDA and ROCm
call a block of threads; there a wavefront's threads are bounded by what
the kernel itself allows in one block.

1. The forward pass takes every sample through the block's steps and
   tapes each layer's rates. One threadgroup has one sample. Where no
   error neuron hears from the layer above, as with the zero boundary, and
   the network has at most 1,024 neurons and the device allows a thread
   for each in one threadgroup, the pass runs as a wavefront
   ([`src/gpu/blocks/block_wavefront.elisa`](../src/gpu/blocks/block_wavefront.elisa)):
   a thread per neuron, and every layer advances at once, each a step
   behind the layer below. Each tick every layer reads the rates the layer
   below left in the threadgroup's memory on the tick before. Where two
   ticks' rates of every neuron fit there, the ticks take turns and each
   neuron leaves its rate as it computes it; a network of more than 512
   neurons keeps one rate per neuron, which each neuron leaves after the
   tick's first barrier. A block of S steps through L layers then takes
   S + L − 1 rounds of barriers rather than S × L.
   Otherwise its threads share out each layer's neurons and meet at a
   barrier before the next layer reads what they wrote, the layer's rates
   passing up through the threadgroup's memory too; a layer wider than 256
   neurons is read from the tape. Before the pass a thread per weight
   copies each layer's weights transposed, input by input, so that the
   threads summing neighbouring neurons' inputs read neighbouring weights.
2. The reverse walks the tape backwards and leaves every neuron's credit
   at every step. It starts from the boundary: zero, or the error
   neurons' estimate times each neuron's gain. Where the network fits a
   wavefront it runs as one from the output layer down, each layer a step
   behind the layer above; otherwise layer by layer. Either way each
   layer's credits reach the layer below through the threadgroup's
   memory, and both orders give the same bits.
3. Calibration fits each neuron's gain to what this block's reverse found
   for the last step of the block before.
4. Whitening filters each neuron's credit along the block, one thread per
   sample and neuron.
5. The gradient sums credit times input over the block and the batch as a
   matrix product per layer ([`src/gpu/blocks/block_gradient.elisa`](../src/gpu/blocks/block_gradient.elisa)),
   with the biases as one more input that is always one. A threadgroup of
   64 threads computes one of eight parts of a tile of 16 outputs by 16
   inputs: the part's eighth of the block's steps and samples passes
   through the threadgroup's memory 32 at a time, and each thread adds up
   a square of two by two. A thread per parameter then adds the eight
   parts in order and divides by the batch.
6. The step moves the parameters, plainly, along their velocities or by
   Adam.

## Long blocks as spans

On CUDA and ROCm a block of 64 steps or more with the zero boundary takes
its forward pass, its reverse and its gradient as spans
([`src/gpu/blocks/block_span.elisa`](../src/gpu/blocks/block_span.elisa) and
[`src/gpu/gpu_spans.elisa`](../src/gpu/gpu_spans.elisa)), and on Metal
such a block does where the network has too many neurons for a wavefront
([`src/gpu/metal/metal_spans.elisa`](../src/gpu/metal/metal_spans.elisa)):
each layer in turn is taken over the whole span of the block's steps. The
weights stay still over a block and a layer hears only from the layer
below, so cuBLAS, hipBLAS or Metal Performance Shaders multiplies the
layer's weights with the taped rates of the
layer below for every step and sample at once, which leaves every neuron's
weighted inputs where its rates go. A launch then scans each neuron of
each sample through the steps: its soma follows its weighted inputs by a
first-order linear recurrence, with nothing left to sum. A softmax output
layer's rates and every step's squared failures depend on no other step,
so a thread for each step of each sample takes them, and a scan of the
samples only adds up each one's failures in order. The reverse takes
the layers from the output down the same way, a multiply carrying the
layer above's credits through its weights and a scan joining them with
what each membrane is owed. The gradient is one batched multiply per
layer, of each part of the block's inputs with its credits, and a launch
that sums the biases' share; a thread per parameter adds the parts in
order as it adds a tile's eight. Where the block's rows make one part,
as wide layers' blocks do, the multiplies write straight into the
gradient, which that thread then divides by the batch where it lies, so
no separate copy of the gradient's parts is kept. Unless the credits are
whitened between the reverse and the gradient, each layer's multiply
runs inside the reverse, right after the multiply that carries its
credits down, so the two read the layer's credits while they are fresh. The reverse scan then
also adds up each neuron's credits of each sample as it works them out, so
the biases' share only adds those sums over the samples instead of reading
every credit again.

A scan's recurrences are linear, so a neuron's steps need not run in one
go. Where a layer has too few neurons and samples to keep the GPU busy,
each neuron's steps are shared out among up to 64 threads of one block of
threads. Every thread first finds what its segment alone would leave from
a start of nothing, the threads meet at a barrier, and each then starts
from what the segments before it left and takes its own steps for good.
What a neuron starts the block from is read before the barrier: the last
segment's thread leaves the block's end in the same place, the forward
scan in the model state and the reverse on the tape, and after the barrier
it may do so before another segment's thread has read the start. A
block of threads takes at least 8 neighbouring neurons, a segment's
threads side by side, so neighbouring threads read neighbouring values of
each step. A thread loads its steps in runs of eight: it asks for all
eight steps' values before it uses the first, so eight loads are under way
at once rather than one. Only the reverse at the output layer, which works
out what each step is owed from the targets, takes its steps one at a
time. Each segment reads its steps twice, so a scan takes only as many
segments as leave all of its threads running at once: the driver says how
many of its blocks of threads a multiprocessor runs together. Every host
shares this rule
([`src/gpu/blocks/span_plan.elisa`](../src/gpu/blocks/span_plan.elisa)),
given how wide its blocks of threads are and how many threads its device
runs at once. A scan keeps
one thread per neuron where that alone keeps the GPU busy. For the
reverse, whose steps are a multiply and an add, that is where the loads
its threads keep under way fill the GPU. For the forward pass, whose every
step also works out an activation, it is only where its threads fill half
the GPU.

## Half precision

With `matrix_precision="half"` every product of a span reads half-precision
copies of its operands and sums its terms in single precision into the
single-precision tapes
([`src/gpu/gpu_halves.elisa`](../src/gpu/gpu_halves.elisa),
[`src/gpu/blocks/block_halves.elisa`](../src/gpu/blocks/block_halves.elisa),
and [`src/gpu/blocks/half_places.elisa`](../src/gpu/blocks/half_places.elisa)
for where the copies go).
Credits late in training are far smaller than half precision's smallest
normal value, and probes' credits can be far larger than its largest, so
each operand is first multiplied by a power of two of its own, taken from
its largest magnitude at that moment, that brings that magnitude between a
quarter and a half of the largest finite half. Three launches narrow an
operand: one finds each block of threads' largest magnitude, one folds
those into the power and its inverse, kept on the device, and one writes
the narrowed copy, each of its threads loading four values at once so that
their loads overlap. The rates of a hyperbolic tangent or logistic layer lie
within one in magnitude, so a layer above one takes its inputs' power as
the one a magnitude of one gives, and narrows them in a single launch. The
reverse scan that tapes a layer's credits leaves each block of threads'
largest credit magnitude beside the scales, so the narrowing of those
credits that follows it skips the launch that would search them.
Multiplying by a power of two changes no normal half's digits, so these
copies keep as many bits as a power found from the rates would leave. A
last launch multiplies the two operands' inverses into the scales the
product reads, so the host never waits for a power.

A half keeps eleven significant bits. A nearly saturated neuron's rate
tells what it does by how far it stays from its bound, of which a half
keeps only a few bits, so the forward pass's products split each layer's
inputs in two: high halves, the narrowed copy, and low halves that hold
what the high halves missed, multiplied by 2,048 so that they keep all of
a half's bits. Each such product sums the weights' halves times the
inputs' high halves and times their low halves, divided by 2,048. The
matrix library takes both in one product over rows twice as long: each
row of the inputs' high halves is followed by its low halves, and each row
of the weights' halves by the same halves divided by 2,048, so the result
is read and written once. The inputs thus reach the next layer as closely
as single precision keeps them, while the matrix units take every term. A
weight's last bits carry no such meaning, so the weights are narrowed to
high halves alone, as are the operands of the reverse's and the
gradient's products, whose credits and sums learning tolerates rounding
in.

`matrix_precision="plain_half"` leaves the low halves out, as PyTorch's
automatic mixed precision does: the forward pass narrows each layer's
inputs to their high halves alone and multiplies them by the weights' high
halves in a product half as long, so its products take about half the time
and the inputs reach the next layer with a half's eleven bits. Everything
else runs as with `"half"`.

The forward pass splits each layer's inputs and narrows its weights, the
reverse narrows the credits it carries down, and the gradient narrows
what neither left it. Each layer keeps the joined halves of its weights
from the forward pass on, so the reverse reads them without narrowing them
again; no step comes between the passes of one call, so only a reverse
without a forward pass narrows the weights itself. The inputs' joined
halves and the credits each take one region, with room for the largest
layer, that every layer and network uses in turn, since the products run
one after another and the gradient reads a layer's credits right after
the carry narrows them. Each layer also keeps the high halves of its
inputs from the forward pass to its gradient, a copy of every layer's
inputs over the whole block. Where the device has no room for that copy,
the inputs' high halves take one shared region too, and the gradient
narrows each layer's inputs anew from the tape of rates, by the same
power of two and so into the same halves, except the last layer's of a
lone network, whose inputs are still in their region when the reverse
takes that layer's gradient first. That saves the copy at the cost of
one more pass over each layer's inputs, a few percent of an update, so
the library shares the region only where it must. The half buffer keeps
nothing from one call to the next, so on CUDA and ROCm, where a later
reservation finds no room, as the Gauss-Newton step's first may after a
block call kept every layer's inputs, the host frees the half buffer and
tries again, and the next call reserves it anew with the inputs' halves
shared. Each copy starts on a boundary of 64 values, as do the tapes, so
the matrix library takes its fastest paths.

Spans take a few launches per layer whatever the block's length, where a
wavefront's rounds of barriers grow with it. Shorter blocks, and blocks
whose error neurons hear from the layer above, keep the passes above. The
sums of a product are not taken in the order of a pass a layer at a time,
so spans agree with the other passes to rounding and not to the bit.

On Metal a network that fits a wavefront keeps the wavefronts for long
blocks too, since a wavefront takes each pass of a block in one launch,
with no matrix products and no pause of the command buffer; only a network
too big for a wavefront, which would otherwise take its passes a layer at
a time, takes spans. A product goes into the command buffer between compute
encoders, so for each layer the host pauses the buffer, encodes one
product for each network, and resumes the buffer for the scan. Metal
Performance Shaders batches products only where each matrix of a batch
starts a whole number of rows after the one before, which the partial
gradients do not, so the gradient takes one product for each part of
each layer. Metal does not tell a host how many threads its device runs at
once, so a scan's segments are sized for a fixed room of 16,384 threads,
and each of its threadgroups is as wide as the largest power of two the
kernel allows, up to 512.

With `matrix_precision="half"` or `"plain_half"` Metal's spans narrow
their operands with the same kernels, into the same places, as CUDA's
([`src/gpu/metal/metal_halves.elisa`](../src/gpu/metal/metal_halves.elisa)).
Metal Performance Shaders fixes a product's scale when the product is
encoded, before the device has found the operands' powers of two, so each
product sums at a scale of one and a dispatch then multiplies its result
by the two inverse powers. Every network's products share the half
buffer's first regions, so each network's come one after another. Each
row of a layer's narrowed inputs, and each part of a row of its weights'
joined halves, is padded with zeros to a multiple of eight halves, which
the reported memory counts, so that every forward product sums over a
multiple of eight terms; the zeros add exactly nothing, whatever the
matrix library does with the tail of a sum. A device that does not allow
the narrowing kernels 512 threads a threadgroup keeps single precision.
Gauss-Newton's fold and step narrow a wide layer's operands the same way
([`src/gpu/metal/metal_newton_halves.elisa`](../src/gpu/metal/metal_newton_halves.elisa));
[the Gauss-Newton notes](gauss_newton.md#half-precision-products) say how.

## From call to call

Each call that runs blocks reports the passes it settled on, spans,
wavefronts or a layer at a time, through an output of its own, which it
writes whether the call succeeds or not; Python keeps it as the trainer's
`settled_passes`. Passes settled as wavefronts run a layer at a time where
the network does not fit a wavefront. The tests read it, so that a test of
spans fails, rather than passing on other passes, on a host that lacks the
span kernels or its matrix library.

`run_blocks()` asks for the forward pass alone with a layer recorded. A
pass a layer at a time and a wavefront write that layer's rates to the
chunk buffer step by step; a span leaves them on its tape of rates, in the
same order, and the host copies them from there after each block.

`train_sequences()` on CUDA and ROCm runs a loop of the host's own
([`src/gpu/gpu_sequences.elisa`](../src/gpu/gpu_sequences.elisa)). The
sequences lie one after another in one chunk, a block each, and the table
of layers holds every block, each with its learning rate scaled by its
sequence's share. For each block the host queues the zeroing of the
neurons' dynamics, the block's launches and the copy of its losses to the
host's pinned memory, and it waits once, after the last block. With
Gauss-Newton steps it queues the moves Python would otherwise ask for
between a block's passes: the hold of the gradient, the probe and its
fold into the factors, the inversion of every network's damped factors
and the step's products. After an inversion it waits to read what each
factor reported. Where one was not positive definite it inverts that
network's factors anew with their diagonals raised, and again with a
larger raise each time, as [the Gauss-Newton
notes](gauss_newton.md#when-a-decomposition-fails) say, and where
that fails too it stops before that block's step and says so, for the
caller to have the processor invert that network's factors and to call
again from the step.

On Metal `train_sequences()` runs the same loop
([`src/gpu/metal/metal_sequences.elisa`](../src/gpu/metal/metal_sequences.elisa)),
and both hosts take what they share, from the buffers a call is handed to
which Gauss-Newton moves each block takes, from
[`src/gpu/blocks/sequence_plan.elisa`](../src/gpu/blocks/sequence_plan.elisa).
Before each block a copy encoder zeroes the neurons' dynamics, and after
the block's credit another copies each network's losses to a buffer of
the sequences' own. Without Gauss-Newton steps every block goes into one
command buffer, and the host waits once. With them a command buffer runs
up to each inversion: the step of the block the buffer before it inverted
for, the whole turn of every later block, probes included, and the credit,
probe and the device's share of the inversions of the next block that
inverts. The host waits for it, inverts the wide factors on its CPU and
mirrors every inverse in a buffer of its own, as [the Gauss-Newton
notes](gauss_newton.md#inverting-the-factors) say, and reads the reports.
Where one refuses a network's factors it inverts them anew the same
way, in command buffers of their own, with a larger cover each round, as
[the Gauss-Newton notes](gauss_newton.md#when-a-decomposition-fails) say,
before it stops or goes on as on CUDA. A call over kept
examples first gathers its sequences from them in a buffer of its own,
with the kernel CUDA and ROCm launch.

Every buffer Python hands the call arrives with its length, as a view,
and the host checks each against the call before it reads any of them:
the frames and signals fill the chunk, each sequence has its share of the
learning rate and room for its losses, each zeroed range lies inside the
model state, and each example number names a kept example. A buffer that
does not fit is refused with a message rather than read past its end.

The same holds for every other host buffer on every GPU backend: the
initial model state a trainer is created from, a kept copy of frames, and
each read, write and zeroing of the model state, the block buffer and the
curvature buffer. Each is a view parameter of the exported function, which
C and Python pass as a pointer and a length, and the host checks it
against both its own length and the device buffer before the copy runs
([`src/gpu/host_views.elisa`](../src/gpu/host_views.elisa) holds the
checks). The room for a failure's message, every entry point's last
parameter, is a view as well: a message is cut to fit it and ends in a
zero byte inside it.

With kept examples (`train_examples()`) the call's chunk is not copied
from the host. The host copies only the example numbers of each
sequence's batch, and one kernel
([`src/gpu/blocks/block_examples.elisa`](../src/gpu/blocks/block_examples.elisa))
writes every value of the chunk from its example. The kept examples lie
example by example and step by step, and the chunk is laid out as the host
would lay it out, sequence by sequence, step by step and sample by sample,
so the rest of the call reads it as it reads any chunk.

On Metal, a chunk that leaves the weights still, as `predict`, `evaluate`
and any call with `eta=0` and no momentum, Adam or alignment do, runs only
the forward pass, in blocks of 64 steps, with every layer's error neurons
hearing from the layer above. It ends in the same state as running the
chunk step by step, with one dispatch per block rather than per step.
CUDA and ROCm run such a chunk as they run any other, in one launch or as
matrix multiplies.

Each network's gradient, sums for the gains and the gains themselves stay
in a block buffer between calls, every network's first. Each network's
samples' features, adjoints and losses follow, then its transposed
weights, and the tapes come last,
tape by tape and network by network within a tape. A call allocates only
the tapes it uses: the rates always; the credits where it reverses, whitens
or sums a gradient, or runs as spans, whose forward pass leaves each
step's squared failures on the output layer's credits; and the smoothed
credits where whitening lifts the credits above them. Where a call runs as
spans and its reverse takes each layer's gradient as soon as it has
carried the layer's credits down, as plain descent, Adam and Gauss-Newton's
probes do, no more than two layers' credits are needed at once: the layers
take turns at two stretches of the tape of credits, each as long as the
widest layer needs, so a deep network's tape of credits takes about two of
its layers' room rather than all of them. A span call that only tapes or
only steps lays its credits out the same way, so that the calls of one
update keep the buffer at one size. Since the tapes come last in that
order and the rates come first, what a call leaves for the next one stays
where the next one reads it, whichever tapes either holds. A call that needs a longer buffer than the last one gets a
new buffer of zeroes, which takes over everything the last one held, its tapes too, so that a call that
asks for more tapes than the call before, as a reverse after a call that only taped does, reads what
that call taped.

For Gauss-Newton, [the Gauss-Newton notes](gauss_newton.md) say how a probe
reruns the reverse, where each backend keeps the curvature, and how the
device folds the probes into it, steps along it and inverts it.
