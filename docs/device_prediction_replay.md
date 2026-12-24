# Replay predictive histories on the GPU

`SuccessorPredictor.keep_replay` uploads a collection of equal-length
histories once. `train_replay` then selects the examples for each batch
by index. EVLE resets the recurrent activity for each batch, runs the
masked successor objective, and takes one optimizer step per batch.
Earlier observations still receive credit from targets later in the
same history.

Use a GPU predictor with independent action heads or with
`action_descriptors`. Each kept history contains an observation, an
executed action or `None`, and the actual successor features at every
step. Histories can be padded after their final transition with `None`
actions. Each requested batch needs at least one observed successor.

```python
from elisa_learn import SuccessorPredictor

predictor = SuccessorPredictor(
    2, 2, (16,), 8, 3, device="cuda", dt=0.125, tau_m=0.75, tau_r=0.125,
)
# Each input is example-major. Two or more examples, all with the same step count.
replay = predictor.keep_replay(observations, executed_actions, successor_features)
batch_losses = predictor.train_replay(replay, [(0, 1), (1, 0), (0, 0)], eta=0.003)
```

`keep_replay` reads the histories before it converts the actions, so a caller's
own index objects cannot change what is kept.

For an existing numeric action log, pass `encoded_actions=True` to
`keep_replay` and supply a contiguous native unsigned 32-bit buffer of
shape `(examples, steps)`. Zero means missing and code `k + 1` selects
action `k`. The default remains zero-based indices with `None` for missing
actions. The library validates the log and the observed features, counts the
observations of each example and packs the targets for the device. It ignores
feature values at missing steps.

For `N` examples with `T` steps, input width `I` and feature width `F`,
independent heads store one action index and one feature vector per
step. The device expands the targets for each gathered batch. The
resident data occupies `4 * (1 + N*T*(I+F+1))` bytes.

A composed readout stores the successor features and `B` coefficients,
where `B` includes the intercept. The resident data occupies
`4 * N*T*(I+F+B)` bytes. The active GPU block also uses the compact
rows. It reduces all basis contributions into a single residual per
feature, then shares that residual with the reverse pass.

The device owns the buffers after upload. A replay object can outlive
its original predictor and train another compatible predictor on the
same device at a different batch size. A composed replay requires the
same action descriptor catalog because its coefficients are packed
during upload.

A device submission gathers as many training batches as fit in 64 MiB
of scratch memory. Set `max_batches` to bound that number. Small values
use less scratch memory. Larger values combine more optimizer steps in
each submission. The setting leaves the
order of the updates and the returned losses intact. Reported losses
are mean squared error over the observed coordinates in each batch,
using the same gradient normalization as ordinary predictive training.
Each update follows the predictor's own optimizer settings, such as those of
the file it was loaded from.

The library checks all indices before the first update, and refuses a schedule
with an example that does not exist or a batch without an observed successor.
For a stream of batches, each row is converted to unsigned indices and
checked for width before the next row is requested. A producer can reuse
its row buffer and index objects between yields.

For repeated training, pass the result of
`predictor.replay_batches(replay, batches)` to `train_replay`, which spares
converting the numbers again. The schedule has its own copy of them, belongs to
that replay and batch size, and holds neither the history nor the network alive.

Each call has a fixed cost in Python, so list several passes in one schedule
instead of calling once per pass. Elisa programs keep and train on histories with
[`device_replay.elisa`](../src/prediction/device_replay.elisa), and C programs with
[`device_replays.elisa`](../src/interface/device_replays.elisa).

```sh
PYTHONPATH=src python3 -m benchmarks.prediction.device_replay --device cuda --seeds 3
PYTHONPATH=src python3 -m benchmarks.prediction.device_replay --device cuda --seeds 3 --max-batches 1
```

Both arms train on the same histories and batch indices. The benchmark
includes the upload in training time and compares held-out loss, final
weights, payload size, and training buffers. Payload counts observations,
targets, and example indices. It excludes launch metadata. Scratch and
model memory come from the trainer's device accounting, with the replay
object's allocation added separately.
