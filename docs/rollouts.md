# Learn from many decisions at once

[`ActorCritic`](delayed_rewards.md) learns after every single decision.
When there is a simulator that can run many episodes side by side, it is
faster to let them all act for a while and then learn from everything that
happened. `PolicyTrainer` does that. When experience is scarce, or comes
from somebody else, `QuantileCritic` can learn from the same experience
again and again.

## Learn a policy from rollouts

A **rollout** is what happened over some steps in all environments.

```python
from array import array
from random import Random
from elisa_learn import MultilayerGLE, PolicyTrainer

ENVIRONMENTS, ACTIONS = 64, 2
network = MultilayerGLE.from_widths(ENVIRONMENTS, (2, 16, ACTIONS + 1), seed=0)
policy = PolicyTrainer(network, dt=0.1, tau_m=0.1, tau_r=0.1, optimizer="adam")
random = Random(0)

def look():
    """Each environment shows a light on the left or on the right."""
    lights = [random.randrange(2) for _ in range(ENVIRONMENTS)]
    return lights, array("f", (float(light == side) for light in lights for side in range(2)))

for _ in range(60):
    lights, seen = look()
    actions = policy.start(seen)
    for _ in range(8):
        rewards = [float(action == light) for action, light in zip(actions, lights)]
        lights, seen = look()
        actions = policy.step(rewards, seen, terminated=[True] * ENVIRONMENTS)
    report = policy.learn(0.02)
print(report.reward)     # how often the action matched the light: close to 1
```

The network's last layer is linear. It has one output for each action and
one more, which guesses the reward still to come. `start()` and `step()`
return the next action of every environment, and `learn()` teaches all
layers from the whole rollout, however long ago the choices were made. Then
start the next rollout. On the CPU `learn()` uses what the network computed
as it acted. If you run the network or change its weights in the middle of
a rollout, `learn()` runs the whole rollout again first, which takes longer.

| Setting | What it does |
| --- | --- |
| `gamma` | How much a reward one step later is worth, against one now |
| `lambda_` | How far an action's credit looks past the network's own guess, from 0 to 1 |
| `entropy` | How much to favour undecided choices, which keeps the policy exploring |
| `clip` | Keeps one `learn()` from changing any choice's probability by more than this share. `learn(eta, passes=4)` may then go over a rollout more than once. |
| `continuing` | Set it where an environment goes on with a new episode after one ends. Otherwise the rest of its row is ignored. |

`learn()` returns the reward per step, how undecided the choices were, how
far off the guesses were, and the share of choices `clip` held back. Pass
`elapsed=` to `step()` where actions take different lengths of time.

Where native code or a recording can answer the actions, `practise()` acts and
learns for [many rollouts in one call](environments.md).

To learn from rollouts without Python, or with a network that lives in the
native library, see [the library](library.md#learning-from-whole-rollouts).

The network may have a memory and run on a GPU, which is worth it for wide
layers and many environments: narrow ones step faster on the CPU. Pass `credit="traces"`,
on the CPU, to learn from fading traces instead of reversing the rollout.

## Know more than the average

Suppose one action always pays one, and another usually pays three but now
and then loses four. Their averages hide the danger. `QuantileCritic`
learns how reward may turn out, worst to best, and you say which of it
counts:

```python
from elisa_learn import QuantileCritic

BATCH = 16
critic = QuantileCritic(MultilayerGLE.from_widths(BATCH, (1, 20), seed=1), actions=2, optimizer="adam",
                        slow_rate=0.1, knee=0.1)
here = array("f", [1.0]) * BATCH
for _ in range(1500):
    taken = [random.randrange(2) for _ in range(BATCH)]
    rewards = [(3.0 if random.random() < 0.8 else -4.0) if action else 1.0 for action in taken]
    critic.learn(0.01, here, taken, rewards, here, ended=[True] * BATCH)

print(list(critic.choose([1.0])))   # [1]: better on average
critic.outcomes = 0.0, 0.1          # what counts is the worst tenth
print(list(critic.choose([1.0])))   # [0]: safe
```

The network reads an observation and has as many outputs for each action
as there should be quantiles, the first action's first. `learn()` takes
transitions: what was seen, the action taken, the reward and what was seen
next. They may be old, and anything may have chosen the actions. Mark with
`ended` the rows after which the episode was over. To learn from several batches
in one native call, pass them one after another with `batches=` and their number.

`values(observations)` says what each action is worth by the outcomes that
count, `quantiles(observations)` gives them all, and
`choose(observations, explore=0.1)` takes a random action one time in ten.
