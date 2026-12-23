# Learn actions from delayed rewards

`ActorCritic` adds two linear heads to a `MultilayerGLE` network. The actor
samples a discrete action from a softmax, and the critic estimates the
discounted future reward. Both heads read the final rates of a hidden
layer for each observation. The network's activity evolves as usual, and
by default reward updates change only the heads. You can supply a network
trained with the existing supervised API, use fixed initial weights, or
[let rewards teach the hidden layers](#let-rewards-teach-the-hidden-layers).
To learn from whole episodes of many environments at a time, see
[learning from rollouts](rollouts.md).

## Select an action and report its reward

Use a batch-one network with at least one hidden layer. An observation
is a sequence of one or more input frames, as in `run()` and
`run_blocks()`. Each frame contains the input for one environment.

```python
from elisa_learn import ActorCritic, MultilayerGLE

model = MultilayerGLE.from_widths(1, (2, 8, 1))
agent = ActorCritic(model, 2, dt=0.05, tau_m=0.1, tau_r=0.05,
                    actor_learning_rate=0.1, critic_learning_rate=0.05,
                    gamma=0.99, lambda_actor=0.9, lambda_critic=0.8, seed=0)

decision = agent.select_action([(1.0, 0.0)])  # First observation
# Execute decision.action in the environment, then report its result.
agent.report_reward(0.0, [(0.0, 1.0)])        # Next observation, zero immediate reward
wait = agent.select_action(available_actions=(0,))
# Execute the forced wait. In this episode it ends with a positive reward.
agent.report_reward(1.0, terminated=True)
```

`select_action()` returns the sampled action index and the probabilities
for all actions. Pass `available_actions` to restrict the policy to legal
actions. A single legal action has probability one and contributes a
zero actor gradient, while earlier gradients can still receive credit.
Call `report_reward()` after every decision, including forced actions and
transitions whose immediate reward is zero.

For a continuing transition, pass the next observation to
`report_reward()`. It advances the network once, uses those hidden rates
to estimate the next value, and caches the rates for the next action.
Call `select_action()` without input frames for that action. At a true
terminal transition, set `terminated=True`. The next value is zero and
any supplied next frames are skipped. At a time limit, set
`truncated=True` and supply the final observation from the ending episode
for bootstrapping. If both flags are true, termination takes precedence.
Both endings apply the update before clearing that environment's traces
and resetting its network activity. Supply fresh frames to start the
next episode.

Set `environments` and pass a zero-based `environment` index to both methods
to interleave independent episodes. Environment zero uses the model you
passed. The others start at rest with copies of its parameters. Each
environment keeps its own activity, pending action, and traces. The heads
are shared and receive updates in the order you report rewards.

By default the learner runs the ordinary frozen forward pass. Set
`block` on a GPU model to use the existing block forward pass, and use
`record_layer` to choose which hidden layer supplies the rates. The
default is the last hidden layer. Neither internal steps nor block
boundaries trigger their own eligibility updates.

The Elisa CPU backend computes action probabilities and updates the two
heads. When the learner uses the ordinary CPU forward path,
`report_reward()` advances the next observation and applies the update
in a single native call. GPU models continue to advance observations on
their own backend.

## Let rewards teach the hidden layers

The heads can only use what the hidden layers show them. If those ignore
the one input that matters, no amount of reward will help. Set
`hidden_learning_rate` to let rewards change the hidden layers too:

```python
agent = ActorCritic(model, 2, dt=0.05, tau_m=0.1, tau_r=0.05,
                    actor_learning_rate=0.1, critic_learning_rate=0.05,
                    gamma=0.99, lambda_actor=0.9, lambda_critic=0.8,
                    hidden_learning_rate=0.1, lambda_hidden=0.9)
```

Every hidden weight and bias keeps a trace of its part in recent
choices. The trace is positive if a larger weight would have made the
chosen actions likelier, and negative if it would have made them less
likely. When a result is better than expected, each weight moves along
its trace. When it is worse, each weight moves the other way.
`lambda_hidden` sets how long a choice keeps earning credit, so use a
positive value when rewards arrive some decisions later. Forced actions
add nothing to the traces.

`hidden_learning_rate` is zero by default, which leaves the network as it
is. With a positive rate:

- The weights of the model you passed change in place. Environments share
  them, and each keeps its own traces.
- Every layer up to the one the actor reads learns. They must run on the
  CPU, take their time constants from the call, and not be softmax layers.
- The policy may read a layer of `action_features` too, but not a function.
- A layer's `eta_scale` multiplies the rate, and zero freezes it.
- `hidden_update_limit` caps how far one reward may move all of these
  weights together, so that a single surprise cannot undo much.
- The first reward moves only the heads. They start at zero, so until then
  no hidden weight affects the choice.

Two benchmarks compare it with a hidden layer that stays fixed:

| Task | Fixed layer | Taught by rewards |
| --- | --- | --- |
| A cue the hidden layer starts out blind to, with the reward two decisions later | 0 of 10 runs learn it | 10 of 10 runs, in about 200 decisions |
| The delayed cue, from random weights, after 6,144 episodes | 57% correct | 96% correct |

The second row averages the last eight evaluations over 32 seeds, with
`--actor-rate 0.1`. A decision takes about 22 microseconds instead of 16.

```sh
PYTHONPATH=src python3 -m benchmarks.hidden_reward
PYTHONPATH=src python3 -m benchmarks.prediction.delayed_cue \
  --arm reward_trained --actor-rate 0.1 --episodes 6144
```

## Look ahead by several distances

`gamma` sets how far ahead the critic looks: at 0.9 about ten decisions,
and at 0.99 about a hundred. You can add critics that look ahead by other
distances, or that add up rewards of another kind, such as curiosity.
All of them read the same hidden layer:

```python
from elisa_learn import Critic

agent = ActorCritic(model, 2, dt=0.05, tau_m=0.1, tau_r=0.05,
                    actor_learning_rate=0.1, critic_learning_rate=0.05, gamma=0.9,
                    critics={"patient": Critic(0.99),
                             "curiosity": Critic(0.9, weight=0.5, stream="curiosity")})
agent.select_action([(1.0, 0.0)])
agent.report_reward(0.0, [(0.0, 1.0)], streams={"curiosity": 0.2})
print(agent.critic_errors)                # what each critic had not expected
agent.set_critic_mix({"patient": 1.0})    # let it teach the policy too
```

A critic's `weight` says how much its error counts in what teaches the
policy, and with a weight of zero it only watches. `stream` names the
rewards it adds up. `HorizonChooser`, in
[exploration](exploration.md#choose-among-options), learns which critic
should teach.

Where decisions take different lengths of time, pass `elapsed=` to
`report_reward()`, counted in the steps that `gamma` discounts.

A copied or pickled agent carries on with its network, traces and random
numbers, also between an action and its reward.

`agent.save(path)` writes what the agent has learned, seen and drawn, and
`load(path)` carries on from it in an agent with as many environments, actions
and critics. Save the model by itself, as with `model.state_dict()`, and make the
new agent around it. Save between episodes where there are several environments:
the file has no activity of the networks after the first, which a pickled agent
keeps.

## Step many environments in one call

`ActorCritic` crosses from Python into Elisa for every decision, which
costs more than the decision itself on a small network. `BatchActorCritic`
keeps one row of network activity per environment and steps all of them
in one call: Elisa advances every row over its observation, applies the
TD updates in row order, and draws every row's next action. The work in
Python stays the same however many environments run.

```python
from array import array
from elisa_learn import BatchActorCritic

agent = BatchActorCritic(
    model, 2, 4096, dt=0.125, tau_m=0.125, tau_r=0.125, gamma=1.0,
    actor_learning_rate=0.0001, critic_learning_rate=0.00002,
    lambda_actor=0.9, lambda_critic=0.9,
)
actions = agent.start(first_observations)      # one action per environment
errors = agent.step(rewards, next_observations)
errors = agent.step(rewards, next_observations, terminated=ended)
```

Observations have shape `(steps, environments, width)`. Rewards hold one
value per environment. Where `terminated` is true, the update does not
bootstrap, the row starts again from rest, and its observation is the
first of a new episode. `agent.actions` and `agent.probabilities` are
live views of the pending decisions. The shared heads receive one update
per environment each step, so scale the learning rates down as the
number of environments grows.

`agent.save(path)` writes everything the agent has, pending actions included,
and `load(path)` carries on from it in an agent of the same shape. Copied and
pickled agents carry on too. The agent runs in
[the native library](library.md#policies-from-c), which `make library` builds.

Pass packed buffers to keep Python out of the loop: one FP32 buffer for
the observations, doubles for the rewards and unsigned integers for
`terminated`. Contiguous native buffers of those types can be read directly.
Keep mutable inputs unchanged during the call and separate from live
actor outputs. You can reuse them as soon as the call returns. Strided
observations are packed in logical order. Rewards can teach the hidden layers here too, and `critics`,
`streams` and `elapsed` work as above. The policy acts on the network's
rates directly, over all actions. Use `ActorCritic` for action features,
restricted action menus, time-limit truncation or GPU networks.

The CPU policy uses static handlers for two scoring rules. Separate
weights follow the action ID. With shared weights, the action features
follow the order of the offered menu. Both rules write probabilities in
action-ID order and use the same sampler. The batched actor validates
its full menu once and selects the separate-weight rule for every row.

Where native code or a recording can answer the actions, `practise()` takes
[many turns in one call](environments.md), for one environment or thousands.

## How the heads and the hidden layers update

```text
delta        = reward + gamma * next_value - value
actor_trace  = gamma * lambda_actor  * actor_trace  + grad(log P(chosen_action))
critic_trace = gamma * lambda_critic * critic_trace + grad(value)
hidden_trace = gamma * lambda_hidden * hidden_trace + grad(log P(chosen_action))
```

Both values use the critic's weights before the update. The actor
gradient uses the hidden rates and action probabilities saved when the
action was sampled. Each head adds its own learning rate times
`delta * trace` to its weights, and so does a hidden layer that learns.
The hidden gradient follows each weight's influence on its layer's
activity since the episode began. While the weights change only slowly,
it is exact for the layer the actor reads. For layers beneath that one it
is exact where `tau_r` equals `tau_m`, and roughly right elsewhere. The critic
supplies `delta` but its own error does not train the hidden layer.
Each lambda defaults to zero, which
keeps that head's current gradient and gives earlier decisions no direct
credit from this transition. `report_reward()` returns the TD error.
`actor_weights` and `critic_weights` give read-only snapshots of the
head parameters, with each bias in the final position.

Run the delayed-choice example on the same five seeds for both trace settings.

```sh
PYTHONPATH=src python3 -m examples.delayed_reward
# With a built CUDA block backend
PYTHONPATH=src python3 -m examples.delayed_reward --device cuda
```
