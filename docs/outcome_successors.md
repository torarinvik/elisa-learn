# Learn which screen or state comes next

A button can open either of two dialogs. Averaging the dialogs can predict a
screen that never occurs and leave the planner without a useful next move.
`OutcomeSuccessor` learns a distribution from the screen that actually
appears after each executed action. A contingent plan can then take
different actions for the two dialogs.

## Train on individual transitions

Describe the possible events for each action once. An event holds the visible
successor, immediate reward, and terminal flag together. Event order defines
the readout columns, so retain the schema with the weights when saving a run.

```python
from elisa_learn import OutcomeSuccessor, SuccessorEvent

left = SuccessorEvent((-1.0,))
right = SuccessorEvent((1.0,))
paid = SuccessorEvent((), reward=1.0, terminal=True)
missed = SuccessorEvent((), reward=0.0, terminal=True)
schema = ((left, right), (paid, missed), (paid, missed))
model = OutcomeSuccessor.from_widths(
    6, 1, (12,), schema, dt=0.125, tau_m=0.125, tau_r=0.125,
)

# Six individual records. The first two presses opened different dialogs.
observations = [[(0.0,), (0.0,), (-1.0,), (-1.0,), (1.0,), (1.0,)]]
actions = [(0, 0, 1, 2, 1, 2)]
events = [(left, right, paid, missed, missed, paid)]
model.train_blocks(observations, actions, events, block=1, eta=0.03, start=True, passes=100)
```

Use canonical observation tuples. An action's set can include different
rewards or boundary flags for the same visible features. Continuous
observations or rewards need a finite encoding chosen for the task. Include
rare outcomes in the schema when they are known. A schema limits what the
model can represent, and a finite log cannot establish the rate of an
unseen outcome.

The model encodes each logged event as a one-hot target. EVLE learns
squared error through the same block path as numeric successor features,
including credit for earlier observations in the same block. Use paired
`None` values for an action and event when a frame has no observed target.
On CPU, Elisa builds the one-hot targets from compact action and event
indices. Supply several independent histories in one call with
`reset_each_block=True`, and set `passes` to repeat the same ordered
histories. See [CPU block training](predictive_learning.md#train-several-cpu-blocks-in-one-call).

For lists and tuples of integer actions and immutable schema events, Elisa
matches objects against the action's catalog and writes both code arrays.
Every call reads the current rows. Equal but distinct events, custom indices,
and iterators retain Python's value lookup and conversion semantics. Elisa
checks the resulting codes against the events allowed for each action.
Rows can be iterators that reuse their current item. When the same log
trains more than once, encode it once and pass the result in place of the
actions and events:

```python
log = model.encode(actions, events)
for _ in range(epochs):
    model.train_blocks(observations, log, block=1, eta=0.03, reset_each_block=True)
```

Encoded logs keep their event schema and work with both CPU and GPU
training. The CPU trainer checks that each event is allowed for its executed
action before updating any block. Logs from `encode` reuse immutable buffers.
Training copies caller-supplied buffers backed by mutable storage before
checking them.

On GPU, omit `reset_each_block`. Both direct training and replay uploads
read the event codes directly. Encoded logs are checked against the event
schema in the same native call that prepares the targets. A static Elisa
handler supplies each one-hot value as the target layout writes it, without
a temporary feature row.
Action codes mask missing events. Pack the observations into one FP32
buffer of shape (steps, batch, width) as well, so a call does no
per-row Python work at all.
The decoder projects the selected action's scores to probabilities on its
allowed events. Its output estimates likelihoods from the log and can
benefit from calibration on independently collected transitions.

`keep_replay` accepts equal-length GPU histories in example-major order.
For repeated uploads, call `histories = model.encode(actions, events, example_major=True)`
once and pass `model.keep_replay(observations, histories)`. The two-dimensional
buffers retain the example count and history length. These histories and the
step-major logs used by `train_blocks` have distinct layouts.

`train_replay` uses the same sampling indices as
[ordinary successor replay](device_prediction_replay.md). A kept history
retains its ordered event schema so another same-width model cannot
accidentally train on a different interpretation of the targets.

## Branch a plan on the observed result

```python
from elisa_learn import ContingentSuccessorPlanner

actor = model.with_batch(1, device="cpu")
planner = ContingentSuccessorPlanner(
    (actor.predictor,), max_outcomes=actor.max_outcomes,
)
actor.predictor.observe([(0.0,)])
plan = planner.plan(
    (0.0,), (1.0,),
    actions=lambda observation: (0,) if observation == (0.0,) else (1, 2),
    outcomes=lambda _, action, scores: actor.distribution(action, scores),
    horizon=2, max_evaluations=32,
)
```

After executing `plan.decision.action`, supply the visible result and
terminal flag to `plan.decision.after`. Use the continuation when its
action is still legal. Keep a fallback for an unmodeled or unexpected
result. With multiple outcome models, use the hypothesis index to choose
the corresponding decoder. The planner merges outcomes with the same
visible features and boundary flag, so include any visible reward evidence
in the observation key when it is available to the acting policy.

## Reproduce the stochastic routing comparison

```sh
PYTHONPATH=src python3 -m benchmarks.prediction.outcome_planning --seeds 7
PYTHONPATH=src python3 -m benchmarks.prediction.outcome_planning --device cuda --replay --seeds 5
```

Two commands open recoverable or blocked screens with identical mean
observations. Their probabilities vary across held-out cues. The planner
can also settle immediately for partial reward. Both arms fit from the
same individual transitions and use the same search budget. The benchmark
integrates the true outcome distribution to score the chosen policy. It
reports reward, probability error, forecasts, imagined steps, training
time, retained device buffers, and decision latency.
