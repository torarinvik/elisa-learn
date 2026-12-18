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

Contiguous FP32 histories backed by immutable bytes can be borrowed for
host preparation. Mutable histories, including read-only views over
mutable storage, are snapshotted before action conversion. Buffer
snapshots are compact FP32 bytes. When the steps and features of each
example are contiguous, Elisa copies whole examples in logical order,
including reversed or gapped example axes. Other layouts use the
general Python buffer snapshot. A predictor can retain up to 64 MiB of
combined observation and successor input storage for contiguous mutable
histories. Reentrant uploads use separate staging storage, and reuse
begins after the upload returns.

For an existing numeric action log, pass `encoded_actions=True` to
`keep_replay` and supply a contiguous native unsigned 32-bit buffer of
shape `(examples, steps)`. Zero means missing and code `k + 1` selects
action `k`. The default remains zero-based indices with `None` for missing
actions. The Elisa CPU backend validates the log and observed features,
counts observations per example, and packs the device targets before
upload. It ignores feature values at missing steps. The two target layouts
use static handlers selected once per upload. For dense features, Elisa
fills fresh storage directly and publishes it only after validation and
packing succeed. After a successful upload,
the predictor may retain one host target buffer of up to 64 MiB for reuse.
Smaller uploads reuse only the required prefix and retain the full capacity.
Device histories and their observation counts remain independent.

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
Device submissions append FP32 losses in schedule order. After the last
submission, the Elisa CPU backend widens each loss to FP64 and applies
the corresponding scale before Python constructs the result tuple.

Elisa checks the indices and computes one loss scale per batch in a single
native call. For a borrowed contiguous schedule, Elisa checks each index
as it copies it into the schedule's private buffer. Failed checks discard
that buffer and preserve the previous schedule. Python still packs general
iterables.
For a stream of batches, each row is converted to unsigned indices and
checked for width before the next row is requested. A producer can reuse
its row buffer and index objects between yields.
A contiguous native unsigned 32-bit buffer of shape (sequences, batch)
backed by an entire immutable bytes object shares that storage until the
first device submission needs a writable address. Each checked schedule
owns one index buffer at submission time. Changing `max_batches` partitions
that buffer into views without copying the indices again.

A replay can retain one spare pair of index and scale buffers, up to
64 MiB combined. Scales can be reused alone when a private index snapshot
would exceed the remaining space. Shared immutable indices never count
against this limit. A schedule releases its buffers only when its last owner
is gone. Copies, pending submissions, their remaining slices and exported
device-call indices all retain the storage until released. A new schedule
reuses matching sizes and checks the incoming
indices again before replacing the cached schedule.

For repeated training, pass the result of
`predictor.replay_batches(replay, batches)` to `train_replay`. The schedule
belongs to that replay and batch size and holds neither the history nor
the network alive. The replay caches the last successful schedule. Reusing a
contiguous mutable buffer still requires a content comparison, but a match
against either immutable or writable storage avoids another copy. Passing the checked
schedule directly skips the comparison too. The history stores the signal width
and number of coordinates per sequence once. A checked schedule allocates
its cache of device submissions only when training first needs it.

Each device submission also has a fixed cost in Python, so list several
passes in one checked schedule instead of calling once per pass.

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
