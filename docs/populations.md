# Train many networks together

A *population* is a set of independent networks of one shape, each
trained on its own data. `GLEPopulation` trains them together:

```python
from elisa_learn import GLEPopulation

population = GLEPopulation(networks, device="cuda")
losses = population.train(inputs, targets, **settings)
```

## Building one

- `GLEPopulation(networks, device=...)` takes over CPU `MultilayerGLE` models
  with the same batch size, layer widths and activations, whose layers have
  the same options set. On a GPU they must also share each layer's
  learning-rate scale. The networks then live in the population: using one of
  them by itself raises an error that says so. To keep a network as it is, give
  the population `network.copy()`.
- `GLEPopulation.from_widths(count, batch, widths, seed=0)` builds `count`
  networks as `MultilayerGLE.from_widths` does, each from its own seeds,
  for an ensemble or a sweep over starting weights.
- `copy()` makes an independent population, and `network(position)` takes
  a copy of one network out as a `MultilayerGLE`, for example the best one
  of a sweep.

## Training

Inputs and targets hold one chunk per network: an FP32 buffer of shape
`(networks, steps, batch, width)`, or a sequence of the chunks
`MultilayerGLE.train()` accepts. An FP32 buffer backed by `bytes` is
uploaded to a GPU without copying.

- `train(inputs, targets, **settings)` returns one loss per network. With
  `momentum=` or `optimizer="adam"` each network keeps moments of its own.
  Each also goes by its own count of steps, here, in `fit()` and in
  `train_blocks()`, so networks that have trained apart go on as they would
  alone. If only some of them kept moments, the others start theirs at zero.
  Plain descent then writes its steps to these, and momentum after it starts
  from the last one.
- `to_device(inputs, targets)` packs a chunk once and keeps it on the
  population's device as two `DeviceChunk`s, which `train()` takes in
  place of buffers. A chunk trained on again and again then crosses to a
  CUDA or ROCm device once rather than with every call.
- `train_blocks()`, on a GPU, trains every network with exact credit over
  blocks, as `MultilayerGLE.train_blocks()` does, with gains, moments and
  Gauss-Newton curvature of its own, and returns one loss per network. The
  trust region keeps or refuses each network's Gauss-Newton step by its
  own loss.
- `fit(inputs, targets, epochs=..., **settings)` trains every network for
  several passes as `MultilayerGLE.fit()` does and returns each pass's
  losses, one per network. `verbose=True` prints each pass's lowest, mean
  and highest loss, and `shuffle`, `hold`, `seed`, `repeat`, `validation`,
  `score`, `patience`, `restore_best` and `checkpoint` work as they do for
  one network. Each validation entry holds one loss per network, and a
  score function takes the population and returns one number per network.
  Patience, `restore_best`, checkpoints and `reduce_on_plateau` follow the
  mean over the networks. For shuffled passes, Elisa applies the same
  block order to inputs and targets while repeating frames directly into
  the packed buffers for each training chunk. A chunk can end partway
  through a block or a repeated frame. Keep borrowed input and target
  buffers unchanged throughout the call, including during callbacks.
- `set_eta_scale(layer, scale)` freezes or scales a layer in every network.

`predict(inputs, **settings)` returns each network's output rates for its
own inputs, and `evaluate(inputs, targets, **settings)` returns each
network's loss with learning off; both leave the population unchanged.

## Saving

`state_dicts()` and `GLEPopulation.from_state_dicts()` save and restore
the whole population, and `save(path)` and `GLEPopulation.load(path)` keep
it in a JSON file. `load_state_dicts(checkpoints)` puts checkpoints into a
population of the same shape on its own device.

## How the networks share a device

On a GPU every network trains in the same kernel launches, so a network
too small to fill the GPU alone costs little more as part of a
population. On the CPU each thread takes networks a few steps at a time:
the one that has come least far that no other thread holds. The networks
advance together, and a slower core holds a network for a few steps
rather than a whole chunk.

## Reusing the epoch loop

`PopulationFitting` is the epoch loop behind `GLEPopulation.fit`. A class
of your own that trains many networks of one shape, such as one that
spreads them over several processes, gets the same `fit`, with patience,
the best epoch, checkpoints and schedules, by subclassing it. The library
decides about the passes and asks the class to learn and to judge. Its
docstring lists the methods the loop calls. elisa-distributed's
`DistributedPopulation` is one such class.

## Example

`python3 -m examples.ensemble` trains eight differently seeded networks on
the two-moons set together, restores the epoch with the lowest mean
validation loss, and averages their votes on held-out samples.
