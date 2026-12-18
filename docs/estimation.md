# Estimate what cannot be seen

A ball rolls behind a box. A sensor drops out. A camera is blurred. The
tools in `elisa_learn.estimation` keep a **belief** about
what is really so: a best guess, and how unsure it is.

## Follow something you cannot see

Every estimator works in the same two steps:

- `predict(action, dt)` moves the belief on, as time passes and something
  is done. The belief becomes less sure.
- `correct(observation)` takes in what was seen, and the belief becomes
  surer. Pass `None` where nothing was seen.

`belief()` returns the guess at any time.

```python
from elisa_learn.estimation import KalmanFilter

ball = KalmanFilter([[1.0, 1.0], [0.0, 1.0]], [[1.0, 0.0]], mean=[0.0, 0.0],
                    covariance=[1.0, 1.0], noise=[1e-4, 1e-4], observation_noise=[0.01])
for place in (0.0, 0.5, 1.0, 1.5, None, None):      # it rolls behind a box
    ball.predict()
    ball.correct(None if place is None else [place])
print(ball.belief().mean)        # near [2.5, 0.5]: where it must be by now, and how fast it rolls
```

| Estimator | Use it where |
| --- | --- |
| `KalmanFilter` | Things move and are seen in straight lines |
| `ExtendedKalmanFilter` | You have functions for both that are nearly straight |
| `ParticleFilter` | You have any functions, and the belief may be several guesses at once |
| `CategoricalFilter` | There are a few situations, and the question is which of them it is |
| `MixtureEstimator` | Several estimators might be right, and the question is which to trust |
| [`WorldModel`](world_models.md) | You have none of these functions, and they have to be learned |

The first four are also what to compare a learned estimator with: where
their assumptions hold, nothing does better. `smooth()` looks back over
everything that was seen, before and after each step.

For a fixed linear `KalmanFilter`, `filter_into` predicts and corrects one
step per observation row in a single Elisa call. Supply flat contiguous
double buffers. Use NaN for a missing component. A fully missing row still
predicts and has zero log likelihood. The filter keeps its history for
smoothing, including across calls. After a single batch, `reset()` forgets
the estimates but retains one batch of storage for reuse. Changing the
sequence length or transition replaces that storage. A scalar prediction
or an appended batch ends reuse of the previous fixed layout.

```python
from array import array

observations = array("d", [0.5, float("nan"), 2.25])  # three scalar observations
scores = array("d", [0.0]) * 3
ball.filter_into(observations, scores, dt=1.0)
```

With a control matrix, pass `actions=` with one action row per step. The
same `dt` scales process noise throughout the batch. For a callable transition
or nonlinear model use `predict` and `correct`. If a correction fails, the
filter retains its state and history from before the batch. Discard the
partially written likelihoods in that case.

Native Elisa models can run a nonlinear sequence with
`can Kalman::Linearize with MyModel(...)` around `Kalman::filter_extended`.
At each zero-based step, `move` fills the predicted state from the previous
mean and action. Then `observe` fills the predicted measurement from the
predicted state unless every measurement is missing. Each operation must
overwrite its whole output and return a borrowed row-major Jacobian with
one row per output and one column per state variable. Keep its storage
valid until the next operation. The fixed linear model uses the same loop.

Use disjoint buffers. The likelihood count sets the step count. Each
filtered row holds the state before prediction and each expected row holds
the prediction before correction. To smooth later, reserve row zero in the
smoother's transition array and save each move Jacobian at step + 1.
An empty or incorrectly sized Jacobian stops filtering with `false`.
Native callers must account for partial writes, including to the live belief.
See `tests/estimation/extended.elisa` for a complete model.

For a `KalmanFilter` or `ExtendedKalmanFilter`, smoothing includes the initial
state and one state per prediction. It leaves the current filter unchanged.
To reuse output storage, call `smooth_into(means, covariances)` with two
separate `array("d")` buffers. For a state of width `n` and `k` predictions
since reset, allocate `(k + 1) * n` means and `(k + 1) * n * n` covariance
entries. Each covariance matrix is stored row by row. Both interfaces use
one native backward pass with three square matrices of temporary storage.
Elisa loads the latest state and then each saved estimate directly into its
output slot. Output arrays must be disjoint from each other and the filter.

`python3 -m benchmarks.prediction.kalman` measures end-to-end latency without
instrumentation. A separate run times calls into the extension. The one-state
control includes Python validation, buffer conversion and the endpoint write.
It estimates fixed call costs and cannot certify total Python CPU share.

For a `CategoricalFilter`, use `predict(action, dt=steps)` when the action stays
the same and there are no observations between steps. The filter applies the
transition once per whole step in a single native call, reusing two probability
buffers. A zero duration selects the action for the next observation without
changing the probabilities.

`smooth(observations, actions)` starts from the prior and runs both passes
in one native call. The first action selects the observation model. Each
later action also selects the transition into that step. Supply one action
per observation or omit the actions to use the default model. The result
contains a tuple of probabilities per step. The filter retains the final
filtered distribution for the next prediction.

For repeated sequences with a fixed action, `smooth_into` accepts contiguous
unsigned 32-bit codes and writes directly into a reusable double buffer.
Zero means missing and each other code is the observation index plus one.

```python
from array import array

codes = array("I", [1, 0, 2])  # observations 0, None, 1
rows = array("d", [0.0]) * (len(codes) * len(model.belief().probabilities))
model.smooth_into(codes, rows)
```

Run `python3 -m benchmarks.prediction.categorical` to compare the ordinary
and prepacked interfaces. Time inside the CPU extension includes binding
and validation. The reported outside percentage alone cannot establish
the full Python CPU share.

A `MixtureEstimator` needs one prior weight per estimator. On prediction,
each member shares a fraction `switch` of its trust equally among the others.
On correction, each member supplies a log likelihood. Elisa combines that
evidence with the prior weights and normalizes them in one call. A
`ParticleFilter` uses the same calculation and skips likelihood callbacks
for particles with zero weight. Custom estimator and likelihood callbacks
still run in Python.

When members have already processed a batch independently, call
`mixture.combine_into(likelihoods, scores)` with separate double arrays.
Concatenate one row of log likelihoods per member in registration order.
Each row has one entry per step, matching the length of `scores`. The call
applies switching before each correction and writes the combined log
likelihoods. It updates only trust. If normalization fails, trust stays
unchanged and the caller should discard the partial scores.

For a stream of equal-sized batches, pass `block=steps_per_batch`. Store
each batch as consecutive member rows and place the next batch immediately
after it. For two members and two steps per batch the layout is
`[a0, a1, b0, b1, a2, a3, b2, b3]`. Trust carries across batch boundaries.
The number of scores must be a multiple of the block length.

For repeated updates with fixed buffers, bind them once with
`update = mixture.prepare_combination(likelihoods, scores, block=1024)`.
Fill the likelihoods in place and call `update()` for each new batch.
The operation reads the current trust and overwrites the scores.
It holds both buffers at their original lengths until released.

### Independent estimators in Elisa

Use `Mixtures::filter` when the members can process a whole sequence
independently. Each member sees the same actions and observations. The
mixture checks every member's shape before advancing any of them. It then
calls each member once per batch and updates trust in time order. Even a
member with zero initial trust must advance because switching can restore
its weight. Use the single-step API when a member depends on another
member's intermediate predictions or on the mixture's current trust.

Implement `SequenceEstimator` for a model that accepts an `EstimatorShape`
and writes one log likelihood per step, plus its final mean and marginal
variance. Keep `accepts` free of state changes. `LinearEstimator` and
`WalkEstimator` adapt fixed Kalman models and scalar particle walks.
Their checked `Filtering` permissions account for internally installed
handlers. The caller supplies no additional model callbacks.

For `m` independent models, `t` steps and state width `n`, supply the following
disjoint buffers. The registry borrows each concrete estimator exclusively.

| Buffer | Entries |
| --- | --- |
| Trust and workspace evidence | `m` each |
| Workspace log likelihoods | `m * t`, one row per model |
| Workspace means and variances | `m * n` each, one row per model |
| Output log likelihoods | `t` |
| Output mean and variance | `n` each |

The output variance includes the variance within each model and the
variance between model means. Reuse the workspace for subsequent batches.
A numerical failure can leave model state or trust partially advanced.
See `tests/estimation/mixtures.elisa` for the buffer layout and a worked
two-model example. Run `make test-native-estimation` to check it.

### Particle walks

For scalar random walks with Gaussian measurement noise, use `ParticleWalk`
to process a sequence in a single native call. Supply one increment per
particle per step in step order. Each observed step consumes one uniform
draw in [0, 1) for systematic resampling. A NaN reading advances the
particles without correction and ignores that draw. Use separate double
arrays for inputs and scores.

```python
from array import array
from elisa_learn.estimation import ParticleWalk

walk = ParticleWalk([0.0, 1.0], variance=0.25)
scores = array("d", [0.0, 0.0])
walk.filter_into(array("d", [0.1, -0.2, 0.3, 0.1]),
                 array("d", [0.4, 0.7]), array("d", [0.6, 0.2]), scores)
```

In Elisa, pass a `Beliefs::Particles` cloud and a
`Beliefs::ParticleWorkspace` to `Beliefs::filter_walk` under
`can Beliefs::Filtering`. The scalar walk takes one increment per particle
per step in step-major order, one reading and one draw per step, the
variance, the renewal threshold and the output scores. It checks all
buffer lengths before moving any particle. A NaN reading skips correction
and ignores the corresponding draw.

For other models, install a static `Beliefs::ParticleModel` handler around
`Beliefs::filter_particles` in Elisa. Provide normalized nonnegative weights,
equal-width state rows, one score per step and disjoint reusable workspace
buffers. Prediction updates each row in place. A failed correction leaves
that prediction and the prior weights intact. Earlier steps remain applied.
See `tests/estimation/particles.elisa` for a two-dimensional model.

## Find out how far to trust a number

```python
from random import Random
from elisa_learn.estimation import ChangeDetector, NoiseEstimate

random = Random(0)
noise = NoiseEstimate(2)
for _ in range(500):
    noise.observe([random.gauss(0, 0.1), random.gauss(0, 2.0)])
print(noise.precision())       # the first feature counts for nearly everything

watch = ChangeDetector()
for step in range(400):
    change = watch.observe([random.gauss(0 if step < 300 else 1.5, 1.0)])
    if change:
        print(step, change.features)     # soon after step 300, {0: 'size'}
        break
```

- `NoiseEstimate` keeps the mean and variance of each feature's errors.
  Its `precision()` fits `SquaredError(precision=...)` and
  `SuccessorPredictor.train_blocks(precision=...)`, which then learn less
  from features that are mostly noise.
- `ChangeDetector` tells a lasting change from a wild value. Give it
  prediction errors, and it notices when the world has changed.
- `Calibration` learns whether the variances that a model predicts are
  the errors it then makes.
- `UncertaintyReport` keeps one calibrated figure for each kind of
  uncertainty: where things stand now, how they change, the sensors, the
  situation, and the forecast.
- `disagreement(predictions)` compares several models. Where they differ,
  there is something left to learn. Where they agree and are all wrong,
  it was chance.

Four questions are easy to mix up, and each has a setting of its own.
*Can I trust it?* is precision. *Should I change?* is
[plasticity](plasticity.md). *Is it worth working out?* is an expert
[router's price](experts.md). *Does it matter to the goal?* is for your
program to say.

## Fit a straight-line map

`least_squares(design, targets)` finds the map that turns each row of
`design` into the matching row of `targets` with the least squared error.
Where the rows do not settle the map, for example because two columns always
agree or there are fewer rows than columns, it gives the map of least size
and leaves the unsettled directions at nought. It also returns how many
directions the design settles, its rank:

```python
from elisa_learn.estimation import least_squares

solution, rank = least_squares([[1.0, 1.0], [2.0, 2.0]], [[2.0], [4.0]])
# solution == [[1.0], [1.0]] (up to rounding), rank == 1
```

Directions much weaker than the strongest count as unsettled. By default
that means weaker by more than the FP64 spacing at one times the longer side
of the design, the rule NumPy and LAPACK use; `cutoff=` changes the ratio. An
Elisa program can call `LeastSquares::solve` from
`src/estimation/least_squares.elisa` directly with its own working space.

For regression with an intercept fitted separately, include
`src/estimation/centered_fit.elisa` and call
`LeastSquares::solve_centered(design, targets, columns, cutoff, solution)`.
The solver subtracts each design and target column's mean before finding the
least-norm slopes. It returns the rank and writes the slopes row by row into
`solution`. The design and targets must have the same positive row count,
with at least one column each. Compile with `-fstrict-fp` so the compiler
preserves the small terms recovered by the floating-point expansion. The
caller should use `solution` only on success.

`Centering::dot` and `Centering::mean` reuse the same expansion for a packed
dot product and a scalar mean. Pass scratch space for one partial per input.
Both return an empty optional if the inputs or computed result are non-finite
or the supplied views have incompatible lengths.
