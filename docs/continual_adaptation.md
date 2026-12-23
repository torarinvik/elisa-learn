# Adapt successor predictions across contexts

`SuccessorAdapter` learns a small correction to a trained
`SuccessorPredictor` from real transitions. EVLE keeps its learned
representation and its ordinary recurrent forward pass. The adapter
uses a regularized linear model over a bias and selected hidden rates.
With action descriptors, the model also uses their products with the
selected features, so observations of individual controls can update
forecasts for unseen combinations. Independent action heads keep a
separate correction per action and allocate it when that action is
first observed.

Use a batch-one CPU predictor. Keep its base weights and timing fixed
while its adapter is in use. Capture the current observation after one
forward pass, and use that snapshot to forecast or learn from the
action that was actually executed.

```python
import json

from elisa_learn import SuccessorAdapter, SuccessorPlanner

adapter = SuccessorAdapter(predictor, prior_precision=1.0, observation_variance=0.01)
planner = SuccessorPlanner(predictor, adapter=adapter)

predictor.observe([observation])
snapshot = adapter.capture()
actions = (0, 1, 2)
forecasts = adapter.predict(snapshot, actions=actions)

# Optional calibration decision from the host's allowed probes.
variances = adapter.uncertainty(snapshot, actions=actions)
probe = actions[max(range(len(actions)), key=variances.__getitem__)]
next_features = execute_probe(probe)
adapter.update(snapshot, probe, next_features)

# Store alongside the application's context identifier.
saved = json.dumps(adapter.state_dict())
# On return to that context, restore before consuming its next observation.
adapter.load_state_dict(json.loads(saved))
predictor.reset_state()
```

`adapter.save(path)` and `adapter.load(path)` keep the same evidence in a file
that C and Elisa programs can [carry on from](library.md#predictions-from-c).

`capture`, `predict`, and `update` all use the activity from the original
observation. They never advance it. The adapter treats the submitted
next features as an observation, including a final observation when
available. Skip updates where the environment did not return the
actual successor. `adapter.follow(hidden, rates, executed_actions,
next_features)` learns from a recorded stretch of steps in one call, with a row
of the two layers' rates and of the next features for each step, one after
another. The planner reads the correction at each imagined
state while using its separate rollout buffers.

For large action menus, `means, variances = adapter.predict_packed(snapshot,
actions=actions)` returns two flat, read-only FP64 memoryviews. Features
are contiguous within each action, in the requested order. There is one
variance per action, or `None` when `uncertainty=False`. Both buffers
remain valid across later predictions and updates. Omit the snapshot to
score the current activity without advancing the network. This freezes
both layers before consuming the action menu and avoids building a Python
tuple of independent readout values.

For repeated queries, `adapter.predict_into(means, variances, actions=actions)`
writes into distinct `array("d")` buffers. Allocate one feature vector per
action in `means` and one value per action in `variances`. Omit the second
argument for means alone, or pass `None` as the first argument for variance
alone. Pass `snapshot=` to reuse captured activity. Each successful call
overwrites the requested results. Discard the outputs after an error.

Composed actions share one correction factor. Elisa scores the entire
menu using one reusable design vector protected by the adapter lock.
Only the selected hidden coordinates and intercept cross the binding.
The returned buffers never share this scratch space. After an update, the first
prediction also solves for the shared coefficients.

For independent heads, Elisa scores a menu in one call. A slot table
maps actions to compact copies of learned factors. Unseen actions use
the baseline readout and prior variance. A variance query needs no
coefficients. The first mean query after an update solves only the
requested heads, replacing each cached target with weights after a
successful solve. Updating one head refreshes only its slot. Restoring
a context discards the table. The adapter retains the latest independent
FP32 readout alongside its public tuple. Static Elisa handlers widen the
selected values directly, while older snapshots and externally supplied
FP64 tuples keep double precision.

The adapter adds each observed row to a square-root ridge fit. Elisa's
`SquareRootRidge` applies Givens rotations and solves for the correction
and variance. The upper triangle is packed by row. Targets and feature
batches use row-major order. Native callers supply writable scratch
buffers for observations and responses and must discard partial updates
on error. The adapter updates a copy, preserving its factor and cached
prediction if a numerical error occurs.

For independent batches with identical feature and response coordinates,
native callers can apply `SquareRootRidge::share_prior` once to a copy
of the initial state and duplicate the result across the specified number
of shards. Scaling both R and Z by the inverse square root of that count
preserves the total prior contribution. Update each copy separately.
`SquareRootRidge::merge` combines disjoint summaries into its left input
and consumes the right target buffer as scratch. Solve once after all
merges. Use a fixed tree when floating-point reproducibility matters.

The variance measures uncertainty about the fitted correction under the
specified prior and noise scale. It excludes observation noise and
depends on the chosen features. Repeated observations of one feature
direction reduce uncertainty there. New directions may still be
uncertain. The application owns action safety, utility, and the choice
between gathering information and acting on an existing goal.

Use `hidden_indices=()` for action-only corrections, or select a subset
when a smaller adapter is sufficient. For design width `D` and successor
feature width `F`, each trained factor stores `D(D+1)/2 + DF` doubles.
The independent menu cache adds one such copy per learned head, a
slot per action and shared scratch for one solve. Storage does not
grow with the number of transitions. The saved state
contains factors and a compatibility fingerprint. Keep one per context
and load it into the shared adapter when that context returns. The
application identifies which context to load.

## Reproduce adaptation on unfamiliar controls

```sh
PYTHONPATH=src python3 -m benchmarks.prediction.continual_adaptation \
  --seed 60 --seeds 5 --contexts 4
```

The predictor starts with 384 logged transitions for the ordinary
controls. Each held-out layout permutes, reverses, and offsets the
actuator effects. Calibration sees only individual controls and the
idle action, with noisy successor observations. Evaluation asks the
policy to select a previously unseen combination of three controls in
fresh positions. The baselines use the frozen model, stochastic
gradient updates on the same features, and ridge updates with random
probes. Uncertainty-guided calibration selects the legal probe with
highest epistemic variance.

For each layout the benchmark reports the first probe count at which
success stays at or above 90% through the remaining checkpoints. It also
reports success after eight probes and after the full budget, probe-time
compute, and the size and load time of the eight-probe correction.
Calibration time includes the simulated transition, observation forward,
probe selection, and update. The shared predictor's fitting time is
reported separately. Evaluation time is outside the adaptation timing.

When the application lacks a context identifier, use
[action evidence to recognize a saved correction](context_recognition.md).
