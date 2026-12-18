# Activations, time constants and learned feedback

A layer is linear by default, takes its time constants from each call, and
sends errors to its inputs through its transposed weights. Each of these
can be changed per layer:

```python
DenseGLE(batch, inputs, outputs, weights,
         activation="tanh",              # or another name from the table below
         tau_m=membrane_times,           # one per neuron
         tau_r=prospective_times,        # one per neuron
         learns_time_constants=True,     # let eta_tau move tau_m and tau_r
         backward_weights=backward)      # shape (inputs, outputs)
```

| Activation | Rate |
| --- | --- |
| `"linear"` | the potential itself |
| `"tanh"` | hyperbolic tangent |
| `"logistic"` | 1 / (1 + e^-x) |
| `"relu"` | max(x, 0) |
| `"leaky_relu"` | x above zero, 0.01 x below |
| `"elu"` | x above zero, e^x - 1 below |
| `"softplus"` | log(1 + e^x) |
| `"softmax"` | normalised exponentials over the layer |

`"softmax"` is for a last layer trained on targets; its error is the
difference between target and rate. Backward weights carry errors in
place of the transposed weights. With `eta_backward=` on `run()` or
`train()` they learn to carry what the forward weights imply, from each
error potential and its second difference in time. The loss stays the mean
squared distance between rates and targets for every activation.

Every device runs these layers. The GPUs' activation functions can differ
from the CPU's in the last bits. `python3 -m examples.sequence_classification` trains such a network to
classify sequences that arrive one value per step. Pass `--data` with the
MNIST-1D pickle its authors publish to train on that instead of the
built-in shapes, and `--device` to pick where it runs. Every step takes a
gradient step, carried by momentum or taken by Adam when a call asks; the
example takes plain steps, or with `--blocks` and a GPU `--device` learns
from exact credit over blocks with Gauss-Newton steps.

On the CPU, `MultilayerGLE.run` and `train` attach newly allocated momentum
and Adam buffers only after the sequence passes validation. If a later layer
has an invalid buffer shape, correcting it and retrying starts with the same
optimizer state.

## Time constants that learn

A layer built with `learns_time_constants=True`, which needs time constants
of its own, moves them toward a lower loss whenever a call passes a positive
`eta_tau=` to `run()` or `train()`:

```python
network.train(inputs, targets, dt=0.1, tau_m=1.0, tau_r=1.0, eta=0.1, eta_tau=0.003)
```

- Each step a neuron estimates how the loss changes with its two time
  constants, online and without going back through time. It keeps how its
  membrane potential depends on `tau_m` in a trace, and pairs the error it
  receives with how its prospective potential depends on each time
  constant. An output neuron's estimate is the exact gradient of the step's
  loss with the layers below held; a hidden neuron's is as good as the
  errors the layer above sends it.
- `eta_tau` moves each time constant's logarithm by Adam, so a step changes
  it by about that fraction of itself. Time constants stay between `dt` and
  2^23 steps; past that a step moves a membrane potential by less than an
  FP32 value resolves.
- `eta_tau` acts every step. Within a sequence of n steps a time constant
  can change by about a factor of e^(n·eta_tau) before the sequence's loss
  shows whether that helped, so keep `eta_tau` near 0.4/n or below. In
  `examples/hold_cue.py`, which holds a cue over up to 250 steps, that rate
  learns reliably, while 0.01 over 250 steps learns the task and then loses
  it.
- `time_state` keeps each sample's traces and `time_moments` each neuron's
  Adam averages. `reset_state()` clears the traces, and checkpoints keep
  both. Every device runs the same rule.

`python3 -m examples.hold_cue` trains networks to name a cue after a noisy
delay. Neurons that keep the time constants they start with, about half a
time unit, are at chance after 60 steps; those that learn theirs reach 0.99,
with a median hidden `tau_m` near ten time units.

## Phaseless Alignment Learning

PAL makes learning the backward weights local. Neurons below a layer with
backward weights receive a little noise at every step. The forward weights
carry that noise into the layer's own rates, so its correlation with how
those rates change follows the forward weights. Each layer with backward
weights keeps `aligned_weights` that learn from this correlation. The
backward weights then learn against the aligned weights wherever the VLE
rule would read the forward weights.

```python
network.train(inputs, targets, dt=0.1, tau_m=0.4, tau_r=0.4, eta=0.01,
              eta_backward=0.02, pal_noise=0.1, pal_rate=2.0, pal_seed=0)
```

- `pal_noise` is the standard deviation of the uniform noise added to each
  such neuron's drive. Zero, the default, turns PAL off. The noise also
  reaches the forward pass and the loss, so keep it small next to the rates.
- `pal_rate` is the learning rate of the aligned weights, and `pal_decay`
  how fast they decay. `pal_decay` defaults to `pal_noise` squared. With
  linear neurons and `tau_r` equal to `tau_m`, the aligned weights then
  settle at the transposed forward weights. Activation slopes scale them down.
- Each step draws fresh noise, and the layer above correlates it with how
  its rates changed over that step. This is PAL with its noise and
  high-pass time constants equal to the step: noise reaches the layer above
  within the step it is drawn.
- The noise depends only on `pal_seed`, the network's step count, the layer
  and the neuron, so the same calls repeat on any device and any number of
  threads. Checkpoints keep the step count, so a resumed run draws the noise
  it would have drawn. The networks of a population draw the same noise.
- Aligned weights start as a copy of the backward weights unless
  `DenseGLE(aligned_weights=...)` gives them, and checkpoints keep them. The
  first layer's inputs are data, which receive no noise, so its aligned
  weights do not learn.
