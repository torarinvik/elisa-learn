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
and validation.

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
member's intermediate predictions or on the mixture's current trust: that is
`Trust` in [`trust.elisa`](../src/estimation/trust.elisa). `Trust::predict` and
`Trust::correct` perform the effect `Candidates` once for each member, whose
handler moves it on and answers its log likelihood.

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

`ParticleFilter` calls `move` and `likelihood` once for each guess, which takes about half a
microsecond a call before they do anything. With many thousands of guesses, handle the effect
`GuessModel` in Elisa, as [below](#beliefs-with-memory-of-their-own-in-elisa).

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

## Stop and go on

`CategoricalFilter`, `KalmanFilter`, `ExtendedKalmanFilter`, `ParticleFilter` and
`ParticleWalk` write what they believe to a file with `save(path)`. A filter made with the same model
takes it up with `restore(path)`; a Kalman filter then also has every earlier step
for `smooth()`. The matrices and functions of the model are not in the file. That of a
`ParticleFilter` or a `ParticleWalk` also holds `renew` and the random numbers, so a restored
one draws what the saved one would have drawn. A `MixtureEstimator` writes with `save_trust(path)`
how far it trusts each estimator, and reads it with `restore_trust(path)`; save its
estimators by themselves, each to a file of its own. In Elisa and in C a file is the same:
`BeliefCheckpoints` in
[`belief_checkpoints.elisa`](../src/estimation/belief_checkpoints.elisa) saves a
`StateTrack`, a cloud of guesses, the shares that `Trust` works with, or a
`SituationBelief`, which
[`situation_filter.elisa`](../src/estimation/situation_filter.elisa) follows step by step, and
[`keeping.elisa`](../tests/estimation/keeping.elisa) is a complete program.

### Beliefs with memory of their own in Elisa

[`owned_beliefs.elisa`](../src/estimation/filters/owned_beliefs.elisa) makes each of these as a
value that holds its own memory, and `OwnedValues` lends, saves and loads it. A track makes room
for further steps by itself:

```elisa
include "src/estimation/filters/owned_beliefs.elisa"

owned: mutable Owned[StateTrack] = try OwnedBeliefs::track(start)
try OwnedBeliefs::predict(&owned, motion, control[:], action[:])
score = try StateTracks::correct(OwnedValues::lent[StateTrack](&owned), seen[:], noise[:], readings[:], expected[:])
try OwnedValues::save[StateTrack](&owned, "track")
again = try OwnedValues::load[StateTrack]("track")
```

`OwnedBeliefs::situation` and `trust` make the values for `Situations` and `Trust`, whose
`belief` pools what the estimators believe. `OwnedBeliefs::cloud` makes what `ParticleFilter` is
in Python. `GuessClouds::predict` and `correct` perform the effect `GuessModel` for each guess: its
handler moves the guess on, with draws from the cloud's own generator, and answers the log
likelihood of what was seen. The file of such a cloud holds its settings and its generator too,
so a loaded cloud draws what the saved one would have drawn. `BeliefCheckpoints::load_cloud`
does not read it, but `OwnedBeliefs::resume_cloud` goes on from the files of both.
`GuessClouds::walk` follows a number that walks at random in one call, `Situations::retrace` looks
back over steps from what is believed now, and `OwnedValues::copied` makes another of any such value
that goes its own way. [`owned_beliefs.elisa`](../tests/estimation/owned_beliefs.elisa) is a complete program.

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

`NoiseEstimate`, `ChangeDetector`, `Calibration` and `UncertaintyReport` have `save(path)` and
`load(path)`, and go on from a file as if they had never stopped. In Elisa they are values
that hold their own memory:

```elisa
include "src/estimation/uncertainty/owned_estimates.elisa"

owned: mutable Owned[NoiseEstimate] = try OwnedEstimates::noise(2, 0.01)
noise = OwnedValues::lent[NoiseEstimate](&owned)      # what every function of NoiseEstimates takes
try NoiseEstimates::observe(noise, errors)
try OwnedValues::save[NoiseEstimate](&owned, "noise.checkpoint")
again = try OwnedValues::load[NoiseEstimate]("noise.checkpoint")
```

`OwnedEstimates::detector`, `calibration` and `report` make the other three, for the
functions of `ChangeDetectors`, `Calibrations` and `UncertaintyReports`, whose `told` says what
seeing normally distributed numbers is expected to tell. Python reads and writes the same files.
[`owned_estimates.elisa`](../tests/estimation/owned_estimates.elisa) is a complete program.
A program can also lend cells of its own, as
[`watching.elisa`](../tests/estimation/watching.elisa) does.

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

## Elisa modules for other projects

Learn can train and run models independently of Elisa Agent. Applications
own their observation streams, routing decisions, replay selection and model
admission policies. Learn provides the reusable numerical operations.

Pass the source distribution's `src` directory as an Elisa include directory.
Use `estimation/linear.elisa` for Cholesky factorization and solving,
`estimation/least_squares.elisa` for minimum-norm fits,
`estimation/centered_fit.elisa` for centered regression,
`estimation/polynomial.elisa` for monomial evaluation, polynomial fitting and
projection, `estimation/softmax.elisa` for scaled score differences, weights
and log normalizers, `estimation/partitions.elisa` for fitting ordered labels
to intervals, and `objectives/grouping.elisa` for reproducible shuffling.
Include these files by their paths relative to `src` and call their public
module functions. For log scores with negative infinity marking excluded
entries, `Softmax::weights_in_place` writes unnormalized weights and returns
their sum. It returns `null` without writing if no score is finite or if
any score is NaN or positive infinity.

For incremental FP64 ridge regression, include
`estimation/ridge_factor.elisa` and call `RidgeFactors::add`, which gives the
same bits as `SquareRootRidge::update` in less time. Lend it two more arrays of
nought and it [keeps what rounding takes](#what-rounding-takes) there.
`RidgeFactors::merge` joins two factors of one kind.
For larger batches, `matrices/ridge_qr.elisa` supplies `RidgeQR::update`
using unpivoted LP64 LAPACK QR. Compile with `-fstrict-fp` and link
Accelerate on macOS or an LP64 library exporting `dgeqrf_` elsewhere,
such as the one in the package `liblapack-dev` of Debian and Ubuntu.
Build the optional Python module with `make ridge-qr PYTHON=python3`
and import `ridge_qr` from `elisa_learn`. Run `make test-ridge-qr` to
compare against incremental updates. For profiling, `ridge_qr.measured_update`
takes two additional arguments, `time.CLOCK_THREAD_CPUTIME_ID` and a
writable one-element `array("Q")` for elapsed nanoseconds. This counts
the calling thread only. Use single-threaded LAPACK for CPU comparisons.

For width W, O outputs and N observations, pass the packed upper
triangle, transformed targets, W, row-major N×W features and N×O
responses. Supply three separate writable FP64 scratch buffers for
the (W+N)×(W+O) panel, at least min(W+N,W+O) reflector coefficients
and at least W+O workspace entries. Use 64×(W+O) workspace entries
for blocked operation. Pass disjoint buffers. The prior updates in
place with a positive diagonal. Discard scratch after a failed call.
The panel method changes rounding and needs more memory. Check the
result against the incremental path for the intended workload.

To merge two existing square-root states, `ridge_qr.merge` accepts the
same arguments as `update` with the right packed triangle and its
transformed targets in place of the features and responses. Use N = W
for the scratch layout. Both states must share the same feature and
output ordering. Divide any common prior across shards before fitting.

### What rounding takes

A ridge learner rounds each number of its factor and its targets once for every
row that changes it. `Rounding`, which is chosen when the learner is made, says
what becomes of what that takes away:

| | `Rounding.Dropped`, the default | `Rounding.Kept` |
| --- | --- | --- |
| What it does | Lets it go. | Keeps it beside each number and adds it again with the next row. |
| For | Ordinary data. | Features that nearly repeat each other, or a very small penalty. |
| Largest error of a weight, features alike to 1 part in 100 | 5e-13 | 4e-14 |
| Largest error of a weight, features alike to 1 part in 1,000,000 | 5e-7 | 3e-8 |
| Time for a row, 1 row a call | 1 | 0.6 to 1.7 |
| Time for a row, 8 rows a call | 1 | 1.0 to 1.7 |
| Time for a row, 32 rows a call or more | 1 | 1.1 to 1.6 |
| Memory | 1 | about 2 |
| Checkpoint | Every version reads it. | Only versions that know the choice read it. |

The errors are those of 32,768 rows with 256 features and 8 outputs, against the
answer to 32 digits. The times are processor time on an Apple laptop for 8 to
256 features and 4 outputs, dense or with 5% of them filled.

A learner cannot change its kind, and only learners of one kind can be merged.
Within a kind, how rows are divided into calls does not change a bit. The
corrections of a successor predictor always keep what rounding takes.

Choose `Kept` where features nearly repeat each other and the penalty is too
small to tell them apart, or where a very small penalty is all that holds the
weights in place. In the second row of errors above, features came in pairs
that differed by one part in 1,000,000, with a penalty of 1e-6. Stay with the
default where features are about independent, or alike to one part in 100 as in
the first row of errors. If you cannot tell, teach both kinds the same rows and
compare the weights.

### What is proved about merging

[`RidgeMerging.lean`](../lean/ElisaLearn/Estimation/RidgeMerging.lean) proves
in exact arithmetic what lets rows be divided among learners:

| Theorem | What it says |
| --- | --- |
| `merged_is_factor_of_all_rows` | Merging the factors of two sets of rows gives the factor of all the rows, number for number. |
| `reduction_is_unique` | The order and the grouping of the merges do not matter. |
| `prior_counts_once` | Learners that `share_prior` began, however the rows are cut among them, merge to what one learner with the whole prior has. A part may be empty. |
| `solves_iff` | The weights solve the normal equations of the ridge regression. |

The rest is assumed. The proofs take each update and merge as an orthogonal
change that leaves an upper triangle with a positive diagonal. They show this
for the numbers of a single rotation. That the loops in `square_root_ridge.elisa`
and the QR of a backend apply only such changes, one after another, is read
from the code. Rounding is not modelled: in floating point, order and grouping
do change the last digits, and only tests and measurements say by how much.

Check the proofs with `cd lean && lake exe cache get && lake build`.

For CPU profiling, `ridge_qr.measured_update` and
`ridge_qr.measured_coefficients` append a thread CPU clock ID and a
single writable u64 nanosecond counter to the corresponding operation.
The same convention applies to `ridge_cuda.measured_update_batch`.
These intervals exclude binding conversion, other threads and device time.

### Optional CUDA ridge panels

On a Linux CUDA host with the driver, cuSOLVER and cuBLAS available,
build `make ridge-cuda PYTHON=python3 CUDA_LIBRARIES=/usr/local/cuda/lib64`.
Use `make test-ridge-cuda` with the same settings for numerical checks.
The dynamic loader must find the toolkit libraries. The separate
`make cross-ridge-cuda` target only compiles Linux host objects for
x86-64 and ARM64. It does not link vendor libraries or validate a GPU.

`elisa_learn.ridge_cuda.update` and `.merge` take the same first six
arguments as the CPU panel functions through the host panel. Follow
them with a CUDA device ordinal, a writable FP64 solution scratch
buffer, writable row-major weights and three writable FP64 metrics.
For a final solve, supply W×O entries each for solution and weights.
Use two empty buffers for an intermediate factor. The metrics report
QR milliseconds, solve milliseconds (zero if omitted) and explicitly
allocated device bytes. Pass disjoint buffers and discard working
copies on any error. A backend failure raises `RidgeError.Backend`.

Elisa packs the panel on the host. cuSOLVER factors it on the device,
then cuBLAS optionally solves against the same resident factor. Only
the leading W rows, solver status and requested solution return to
the host. The call releases its buffers and handles before returning.
Separate merges therefore still cross the host boundary. There is no
implicit CPU fallback or multi-device scheduling in this interface.

For independent fits of identical shape, use `update_batch(count, ...)`
or `merge_batch(count, ...)` with a positive count followed by the same
arguments. Concatenate the factors, targets, input arrays, weights and
metric triples in fit order. Supply only one panel and one solution
scratch buffer. The call processes fits sequentially using one context
retention, one pair of library handles, two events and one pair of
device buffers. Device bytes in each triple describe the same allocation.
Each input panel still crosses the host boundary. For merges each left
factor pairs with the corresponding right factor. If any fit fails,
discard the entire batch of working copies, including earlier results.

For one group of row-major FP64 observations, include
`estimation/prototypes.elisa` and compile with `-fstrict-fp`.
`Prototypes::fit` writes at most the smaller of the requested limit and
the row count. Supply that many complete rows of output storage and use
only the returned prefix on success. Discard the output on error.
A limit of one fits the mean. Larger limits start with the first row,
add farthest observations until no positive distance remains or the
limit is reached, then perform at most the requested refinement steps.
Empty clusters keep their centers. `Prototypes::closest` breaks ties in
input order. `Prototypes::certified` returns a negative result when
outward distance intervals cannot establish a unique winner.

For a scalar affine fit, `LeastSquares::fit_scalar` in
`estimation/centered_fit.elisa` takes aligned, nonempty FP64 columns and
one scratch element per row. It writes the slope and offset only on
success. Constant inputs select zero slope and the mean target. A zero
variance for distinct inputs signals numeric failure. Compile with
`-fstrict-fp` to preserve the rounding of intermediate statistics.

For a binomial lower tail, include `estimation/confidence/binomial.elisa`
and call `BinomialBound::cdf_above(k, n, rate)` with a nonnegative trial
count and a probability in [0, 1]. It bounds the probability of at most
`k` events from above. Compile with `-fstrict-fp` and preserve subnormals.
The calculation uses constant storage, repeated squaring and one recurrence
step per count up to `k`. For a one-sided Clopper–Pearson upper endpoint,
call `BinomialBound::clopper_upper(k, n, alpha)` with the observed event
count and a tail probability in (0, 1). The confidence level is 1 − alpha.
For repeated comparisons against a fixed level, `BinomialBound::markov_threshold`
rounds the mean divided by one minus the level upward. Above this threshold
the CDF is at least the level by Markov's inequality. The threshold alone
cannot prove that a smaller count passes a lower-tail test.

`BinomialBound::lower_cutoff(trials, level, rate)` returns a count whose
CDF upper bound is strictly below the level, or −1 if none was verified.
Bisection can return a conservative count if rounding makes successive
bounds nonmonotone. For several nonincreasing levels, use
`BinomialBound::lower_cutoffs(levels, cutoffs, trials, rate)` with an
equally long mutable output view and a positive trial count. Levels in
[0, 1] share midpoint evaluations and give the same results as separate
scalar calls. A zero level always gives −1.

For outward rounding, include `estimation/confidence/probability.elisa`
directly. Compile with `-fstrict-fp` and preserve subnormals.
`ProbabilityBound::sum` and `ProbabilityBound::product` give upper bounds
capped at one for inputs in [0, 1]. Use `add_above` when a running total
can exceed one.

`ProbabilityBound::successor` advances the binary64
encoding of nonnegative finite values with a clear sign bit. It uses
`nextafter` toward positive infinity for the remaining encodings.

Under strict floating-point evaluation, `ProbabilityBound::add_above`
rounds nonnegative sums upward without capping at one or advancing exact
sums. `divide_below` rounds a total in [1e-280, 1) down after division
by a positive integer up to 2⁵³. `negative_log_above` accepts levels in
(0, 1) and assumes the system logarithm is accurate to one adjacent value.

For probabilities in [0, 1], `pair_sum_above` bounds the sum of all
unordered pair products, capped at one. `separated_pair_sum` uses ordinary
binary64 arithmetic and includes pairs at least a positive index gap
apart. It returns zero for a nonpositive gap. Both reductions take linear
time and constant space.

For independent trials with different probabilities, include
`estimation/confidence/poisson_binomial.elisa` under the same floating-point
conditions. Pass matching binary64 views of probabilities and complements
to `PoissonBinomial::mass` for the ordinary distribution indexed by count.
For an upper bound on the probability of at least `k` events, pass upper
bounds in [0, 1] on **both** the probabilities and their complements to
`PoissonBinomial::tail_above(probabilities, complements, k)`. Subtracting
an inflated probability from one can underestimate its complement.
Mismatched lengths return an empty distribution or the conservative
tail bound one.

For the hyperbolic tangent of a whole row of binary64 numbers, include
`matrices/hyperbolic_tangent.elisa` and compile with `-fstrict-fp`.
`HyperbolicTangent::apply(row)` replaces every number of the row, and
`HyperbolicTangent::of(number)` gives the same bits for one. Neither calls
the C library. A result lies within four units in the last place of the true
value for every input. The furthest one found was 2.4 units from it, and two
units from what the macOS library returns. Zeros keep their sign, infinities
give one with theirs, and NaN gives NaN. The bits do not depend on where a
number stands or how long the row is. They can differ between ARM64, which
rounds a product and a sum once, and other processors. Rounding can put
the results of two neighbouring numbers in the wrong order.
Run `make test-native-matrices` to compare with the C library.

For finite binary64 vectors of equal length, include `estimation/similarity.elisa`
and compile with `-fstrict-fp`. Pass `Similarity::cosine(left, right, left_norm, right_norm)`
the results of `Similarity::norm_hint` on the corresponding vectors. Reuse a hint
only while its vector is unchanged. The cosine is clamped to [−1, 1] and
is zero if either vector is zero. Extreme magnitudes use scaled coordinates.

For unnormalized log weights, include `estimation/log_weights.elisa` and
compile with `-fstrict-fp`. `LogWeights::valid` accepts empty inputs and
sequences containing only finite values or negative infinity. It checks
neither normalization nor the presence of positive mass.
For valid weights and an in-range index, `LogWeights::excluding(weights, index)`
returns the log of the remaining mass. It uses a shifted compensated sum
and returns negative infinity when no positive mass remains.
`LogWeights::add_present` combines two finite
log weights. `add` and `checked_add` also accept negative infinity for
zero mass. `product_accurate(x, y, tolerance)` checks whether the sum of
two finite log weights is finite and its absolute rounding error is strictly
below the positive tolerance. Use it when the caller needs to classify
failure separately. `checked_product` takes finite log weights. Both checked
operations take a positive absolute tolerance in log units and return NaN
on overflow or when the final addition loses at least that much precision.
This local bound excludes errors in the inputs and transcendental functions.

For mixtures stored as log probabilities, include `estimation/log_mixture.elisa`.
`LogMixture::mix_losses` consumes one finite nonnegative loss per component and
a separate scratch row. It updates the normalized log weights only on success.
For fixed-share sequences, validate the prior with `checked_mass`, call
`spread` with a share in [0, 1) before each observation, add the observed log
likelihoods and call `normalize` to recover the negative log evidence.

To accumulate mutual information in nats, start with zero and call
`LogMixture::add_information(gain, log_priors, log_likelihoods, peak)`
once per outcome. Supply normalized log priors and one conditional log
probability per component in the same order. The caller computes `peak`,
the largest sum of a log prior and its log likelihood, while scoring.
Use negative infinity for zero probability. An outcome with no joint mass
leaves the accumulator unchanged. The function allocates no workspace
and assumes the caller has validated the distributions.

For temperature calibration, include `estimation/temperature.elisa`.
`Temperature::losses` accepts flat row-major logits, one group label per
row, one group index per column, the number of groups and a temperature
grid. It returns mean negative log-likelihoods in grid order. Set
`recover_overflow` to retry overflowing sums with scaled contributions.
Invalid shapes, group indices and nonfinite inputs raise `TemperatureError`.

For prediction, use `Temperature::grouped_into` for packed binary64 rows
or `Temperature::selected_into` with a row width and ordered column indices.
An empty selection uses all columns. Supply one group index per selected
column and space for one binary64 result per row and group. Selection
widens only the scores it reads. Negative infinity masks a score. Each row
needs finite mass. Empty groups receive zero probability or negative
infinity in log mode. For FP32 inputs and probability outputs, use
`Temperature::probabilities_f32_into`. It rounds each completed group
sum once after binary64 accumulation. Discard the entire output on error.

The Python wheel does not supply this source tree.
