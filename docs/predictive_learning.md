# Predict action consequences with EVLE

`SuccessorPredictor` learns to predict fixed features of a future observation
from the current hidden activity and an executed discrete action. A compact
linear readout has one group of output rows per action. The squared error for
the observed action trains the readout and EVLE's hidden layers using the
existing exact block reverse. Targets can be sensor features, a fixed encoder's
outputs, or other features available after a transition.

## Train a batch of transitions

Build the CPU extension with `make`, or build the Metal, CUDA, or ROCm backend and its block kernels. Each observation
frame has shape `(batch, observation_width)`. At each frame, supply the batch
of actions taken at that observation and the fixed features observed after
those actions. Use `None` for a row with no eligible target. The example has a
cue, a final decision, and a successor observation whose fixed feature is 1. The CPU backend uses the exact block reverse in single precision.

```python
from elisa_learn import SuccessorPredictor

predictor = SuccessorPredictor(
    1, 2, (8,), 2, 1, dt=0.125, tau_m=0.5, tau_r=0.125, device="cpu",
)
observations = [[(1.0, 0.0)], [(0.0, 0.0)]]
loss = predictor.train_blocks(
    observations,
    [(None,), (1,)],
    [[(0.0,)], [(1.0,)]],
    block=2, eta=0.01, start=True,
)
```

`start=True` starts a batch of fresh episodes. Otherwise the next call keeps
each row's EVLE state. Use the actual final observation when it is available
and belongs to the ending episode. Mark the target missing if the only
observation available is an auto-reset frame. With independently timed
episodes, pad finished rows with `None` targets until the next batch, or form
batches of trajectories of similar lengths. The loss is mean squared error
over the feature coordinates whose actions were supplied. Updates use the
existing EVLE convention of a batch-mean gradient summed over the block.

The same alignment can train a longer horizon. Put the fixed feature at that
horizon in the target for the earlier action, and mark it missing where the
episode ended first. To learn two horizons together, concatenate their fixed
features. Both should describe the consequence of the annotated action under
the observed continuation. For inference-time rollouts, see [successor planning](successor_planning.md).

## Run or share a forward pass

`with_batch(1, device="cpu")` copies learned parameters to an independent
inference network at rest. For each live observation, call `encode` once to
record its hidden rates. `predict(hidden, actions=(0, 1))` scores any requested
actions from those rates without advancing the network. When using an
`ActorCritic` on the predictor's `network`, read its pending decision with
`decision_features()` and pass the vector to `predict` so the two readouts
share the same hidden state.


To train a policy that values predicted effects, pass `action_features=-1`
to `ActorCritic` on the predictor's CPU network. It uses the final layer
that the same forward pass already computed. Each available action gets
a score from the **same** trainable linear weights applied to that
action's predicted successor features. These weights learn from the task
reward. The critic still reads the hidden layer. This lets the policy
reuse a preference when a different action has the preferred effect.

```python
from elisa_learn import ActorCritic

policy = ActorCritic(
    predictor.network, 2, dt=0.125, tau_m=0.5, tau_r=0.125,
    actor_learning_rate=0.1, critic_learning_rate=0.02,
    lambda_actor=0.9, action_features=-1,
)
decision = policy.select_action(observations)
policy.report_reward(1.0, terminated=True)
```

A custom action-feature function can be used on either backend, for example
`action_features=predictor.action_features, action_feature_width=1`.
It receives the decision's hidden activity and the available action IDs, and
returns one feature vector per ID in the same order. The policy saves the
gradient computed from the features at decision time for delayed credit.

The training path is for transitions with known successors. Live acting can
keep its own state on CPU or GPU and train on batches of already collected
experience. The default readout stores one group of rows per discrete action.

`predictor.save(path)` keeps the predictor in a file, descriptors, time constants and
running histories included, and `SuccessorPredictor.load(path)` brings it back. Programs
in Elisa and C [use the same file](library.md). It holds the weights with their optimizer's
moments, and one optimizer with its settings that such a program goes on learning by:

- the one that all training calls used, or Adam with its default settings if there were none;
- the one you name with `predictor.save(path, optimizer="sgd")`. `save` asks for it where the
  calls used different ones, or where the network took steps of Adam without the predictor.
  Name it too if you train `predictor.network` itself by plain descent, which leaves no trace.

The file does not hold a learning rate, which every training call names. A training call in
Python names its optimizer too, and `"adam"` or `"sgd"` keep the settings that a loaded file
has for them. A GPU trains by them too, but `train_replay` takes only the default ones.

## Generalize to new action combinations

When actions have a known description, pass one `action_descriptors` row
per action to `SuccessorPredictor`. EVLE learns a shared prediction for
each descriptor coordinate and an intercept. At a decision it adds the
shared predictions weighted by the requested descriptor. This keeps the
size of the trainable readout proportional to descriptor width as the
action catalog grows. The same descriptor can represent an action seen
under a different identifier.

```python
predictor = SuccessorPredictor(
    1, 2, (8,), 3, 1, dt=0.125, tau_m=0.5, tau_r=0.125,
    action_descriptors=((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
)
# After training on the catalog's three actions:
rates = predictor.encode(observations)
hidden = tuple(rates[-1, 0, feature] for feature in range(rates.shape[-1]))
combined, = predictor.predict_descriptors(hidden, ((1.0, 1.0),))
```

For descriptor-conditioned training, pass the executed action indices and
observed successor features to `train_blocks` on CPU, Metal, CUDA, or ROCm.
EVLE compares the composed prediction with the observed features once.
Each readout group receives that residual scaled by its descriptor
coefficient. Reverse credit carries the error through the shared readout
and EVLE's hidden layers. Each real observation advances the trajectory
once. On GPU, the composed objective supports a linear readout and
[device-resident replay](device_prediction_replay.md).

If actions interact, include meaningful interaction features in the
descriptor and collect transitions that identify those features. For
example, appending `x * y` to `(x, y)` lets the model learn a separate
effect when both parts are active. The model can only generalize effects
described by its features and supported by the combinations it has seen.
For an effect-scoring actor, use `action_features=predictor.action_features`
with the feature width, or call `predict_descriptors` from a custom
callback for a menu outside the training catalog.

```sh
PYTHONPATH=src python3 -m benchmarks.prediction.action_composition \
  --interactions --seed 21 --seeds 8 --cases 256
PYTHONPATH=src python3 -m benchmarks.prediction.action_composition \
  --device cuda --interactions --replay --seed 21 --seeds 8 --cases 256
```

The benchmark logs actions with at most two active components. It evaluates
held-out contexts and menus of actions with three or four active
components. The baselines use independent action heads or compose
independent predictions of observed subsets by inclusion–exclusion. A
second check teaches a scalar reward preference using only observed
actions and measures how that preference transfers to the unseen menus.
Omit `--replay` to compare ordinary host batches on the same GPU, using the
same histories and update order. The benchmark counts the initial upload
in training time and reports input payload and device buffers held at the
end of training. With replay enabled, use `--max-batches` to measure the
tradeoff between submission size and scratch memory.

`build_fingerprint(device)` identifies the installed Python code and matching
native backend artifacts by SHA-256. A consumer can record the fingerprint
at build time and check it before training.

## Train several blocks in one call

Supply observations, actions, and targets in time-major order. Combine
independent, equal-length histories along the time axis and set `block` to
their length. `reset_each_block=True` starts each history with fresh
activity while keeping the weights and optimizer state across histories.

```python
# Shape of observations is (40 time steps, 16 environments, input width).
# The 40 steps contain ten independent batches of four-step histories.
loss = predictor.train_blocks(
    observations, executed_actions, next_features,
    block=4, eta=0.01, reset_each_block=True, passes=5,
)
```

`passes` repeats the same block order inside Elisa and returns the mean
squared error over all observed targets and passes. Use separate calls
when you want to reshuffle between passes. `precision` weighs each
feature's errors by how far to trust them, such as
[`NoiseEstimate.precision()`](estimation.md#find-out-how-far-to-trust-a-number)
finds them. For continuous histories,
omit `reset_each_block`. Activity then carries between blocks, and
`start=True` resets it at the beginning of each pass. On a GPU, blocks that
start with fresh activity must all have the same length, and `precision` takes a
single block. To train there on the same histories again and again, keep them on
the device for [replay](device_prediction_replay.md).

## Reproduce the delayed-cue comparison

```sh
PYTHONPATH=src python3 -m benchmarks.prediction.delayed_cue \
  --device cpu --seed 21 --seeds 10 --evaluation-seed 88019 --replay-passes 12
```

The benchmark runs each arm in a separate process for peak RSS measurement.
Prediction arms collect the same 128 reward-free episodes, counted in total
interactions, and optionally replay them without collecting more. Evaluation
uses a fixed held-out panel and greedy choices without reward updates. The
run records the first 80% checkpoint, the first checkpoint after which
success stays at or above 80% through the last evaluation, decision latency,
peak RSS, and EVLE-owned device bytes. It compares a direct actor with a
shared actor that scores predicted effects. The `reward_trained` arm skips
prediction and lets
[rewards teach the hidden layer](delayed_rewards.md#let-rewards-teach-the-hidden-layers),
also during transfer. The success curves are indexed
by both interactions and training time.
Evaluation time is excluded from training time. Transfer trains a fresh actor
with the representation fixed and the two controls reversed. The cue-removal
control checks whether the agent can solve the task from later screens alone.

## Train long histories with less tape memory

For repeated CPU or GPU training, pass `encoded_actions=True` to `train_blocks`
with a contiguous native unsigned 32-bit buffer shaped `(steps, batch)`.
Use zero for a missing target and the action index plus one otherwise.
Elisa checks the codes before updating the model. Keep the buffer unchanged
until the call returns. Missing observations contribute no loss. Invalid codes and
nonfinite observed features are rejected before training changes the model.
GPU replay uses the same codes with the axes in
`(examples, steps)` order through `keep_replay`.

On CPU, pass `checkpoint_steps` to keep only a window of rates for the
reverse pass. `block` still sets the number of steps per optimizer
update. Set `block` to the full history when a late observed outcome
should give credit to the beginning of that history.

```python
loss = predictor.train_blocks(
    observations, executed_actions, next_features,
    block=len(observations), checkpoint_steps=128, eta=0.01, start=True,
)
```

EVLE saves the membrane state at the start of each window. During the
reverse pass, it restores that state and replays the window with the
same weights, then carries the adjoints into the preceding window.
The checkpointed path uses the same gradient accumulation order and
restores the original final activity. Missing targets, independent
action heads, composed action descriptors, SGD, and Adam use the same
semantics in both paths.

For a block of `T` steps and checkpoint interval `K`, the activity
workspace scales with `K + ceil(T/K)` instead of `T`. Start near the
square root of the block length. Observations, targets, and optimizer
state still occupy memory, and replay costs additional training time.
Blocks of at most `K` steps use the full-tape path. The option has no
effect on acting or the supervised training interface.

```sh
PYTHONPATH=src python3 -m benchmarks.prediction.checkpointed_reverse \
  --seed 73 --seeds 3 --steps 65536 --checkpoint-steps 256
```

Each arm runs in its own process so peak host RSS can be compared. The
benchmark also reports native workspace size and training time, and
requires the loss and the complete post-training state to match across
the two arms before reporting a result.

## Train a shallow predictor with forward temporal credit

On CPU, a predictor with one hidden layer can use
`temporal_credit="forward"` in `train_blocks`. The ordinary forward
pass still advances the live activities and error potentials. In the
same pass, EVLE tracks how each observation and the bias influence the
hidden membrane. Hidden units with shared timing can reuse this trace.
At each observed successor, EVLE applies the activation slope and
action readout to turn the trace into a parameter gradient. Earlier
inputs can therefore receive credit even when their action was marked
`None`.

For each sample and input coordinate, let `s` be the derivative of the
previous membrane potential with respect to the incoming weight. The
current input is `x`, with `x = 1` for the bias. The activity derivative
before the activation is `s + (tau_r / tau_m) * (x - s)`. Then the
trace advances to `s + (dt / tau_m) * (x - s)`. The trace starts at
zero at the start of each optimizer block, with any incoming membrane
state held fixed, just as in reverse credit. The model updates its
weights once per block.

This path supports independent and composed action readouts, shared
hidden time constants, and an instantaneous linear readout. Its
training workspace is independent of the number of frames. The input
and target buffers still grow with the batch length. Forward and
reverse credit compute the same derivative with different
floating-point accumulation orders. Keep the default reverse path for
deeper or differently timed predictors. Checkpointing is a reverse
path option.

```sh
PYTHONPATH=src python3 -m benchmarks.prediction.checkpointed_reverse \
  --arm all --seed 73 --seeds 5 --steps 65536

PYTHONPATH=src python3 -m benchmarks.prediction.delayed_cue \
  --arm effect_policy_two_horizons --device cpu --seed 21 \
  --evaluation-seed 88019 --replay-passes 12 --temporal-credit forward
```

The first command compares full-tape reverse, checkpointed reverse,
and forward credit. The second uses the same delayed-cue task and
rewarded actor training for either temporal credit method.

For few-shot changes in a learned model's controls or context, see
[online successor adaptation](continual_adaptation.md).

For repeated training on logged histories, see
[GPU-resident predictive replay](device_prediction_replay.md).
