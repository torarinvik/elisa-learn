# Explore what is worth exploring

A learner that only repeats what worked never finds anything better. One
that looks for surprises may get stuck in front of a screen of static,
which is always surprising and never teaches anything. Everything in
`elisa_learn.exploration` is built to pass that test: noise
that nobody can learn to predict does not stay interesting.

## Follow progress, not errors

`LearningProgress` watches how fast errors fall. A hard problem that is
getting easier scores high. One that is solved scores zero, and so does
noise.

```python
from random import Random
from elisa_learn.exploration import LearningProgress

random, progress = Random(0), LearningProgress()
for step in range(200):
    progress.observe(0.99 ** step + random.gauss(0, 0.02), "puzzle")
    progress.observe(abs(random.gauss(0, 1.0)), "static")
print(progress.progress("puzzle") > 0.0, progress.progress("static") == 0.0)   # True True
```

Give it errors made before learning from the things they were made on.
Otherwise memorising looks like understanding. `verdict(key, low=0.1)`
sums up what the errors call for: `"learn"`, `"preserve"` or `"doubt"`.

If you know better how errors go, override `progress()`, `error()`, `noise()`
or `count()` in a class of your own. The verdict, `IntrinsicReward`,
`PlasticityRegulator` and `LearnedPlasticity` go by what they answer.

## Reward curiosity

`IntrinsicReward` turns progress, novelty and the like into a reward. Keep
it apart from the task's reward, in a stream with a critic of its own, so
that it can be turned down or off:

```python
from elisa_learn import ActorCritic, Critic, MultilayerGLE
from elisa_learn.exploration import IntrinsicReward

curious = IntrinsicReward(learning=1.0, novelty=0.1)
agent = ActorCritic(MultilayerGLE.from_widths(1, (2, 8, 1), seed=0), 2, dt=0.1, tau_m=0.1, tau_r=0.1,
                    actor_learning_rate=0.1, critic_learning_rate=0.1,
                    critics={"curiosity": Critic(0.9, weight=0.5, stream="curiosity")})
agent.select_action([[1.0, 0.0]])
agent.report_reward(0.0, [[0.0, 1.0]], streams={"curiosity": curious.reward("room one", error=0.3)})
```

`curious.latest` shows what each source contributed, and
`curious.weigh(novelty=0.0)` changes how much one counts from then on.
[Several critics](delayed_rewards.md#look-ahead-by-several-distances)
explains the rest.

For repeated observations in the same context, call
`curious.reward_into(output, context, errors=errors, successes=successes,
entropy=(before, after), blind_errors=blind)`. Use one flat double buffer per
stream and a separate writable double buffer for the rewards. Omit streams
that were unobserved throughout the batch. Split the batch when the context
or the set of observations changes. Other contexts' progress stays fixed
during the batch, so transfer is evaluated once. The next call to `reward`
or `reward_into` continues with the same visit counts, progress, control
statistics, latest contributions and totals. Floating-point sums may differ
slightly from single steps.

## Ask the most telling question

`expected_information(belief, chances)` says how much less undecided each
action is expected to leave you, before you take it. `plan_information()`
looks several actions ahead.

```python
from elisa_learn.exploration import expected_information

belief = [0.5, 0.5]                        # behind the door is a cat or a dog
knock = [[0.9, 0.1], [0.2, 0.8]]           # silence or a bark, if it is a cat, and if it is a dog
wait = [[0.5, 0.5], [0.5, 0.5]]            # traffic noise or none, whichever it is
print(expected_information(belief, [knock, wait]))    # knocking tells something, and waiting nothing
```

## Choose among options

A **bandit** picks one of several options again and again and learns which
is best, while still trying the others now and then. Use one to pick
learning rates, optimizers or time constants:

```python
from elisa_learn.exploration import Tuner

tuner = Tuner({"slow": 0.001, "medium": 0.01, "fast": 0.1})
for _ in range(60):
    name, rate = tuner.choose()
    tuner.report(1.0 - 10 * abs(rate - 0.01))      # how well it went
print(tuner.best)                                  # medium
```

For delayed or out-of-order feedback, keep the result of
`decision = tuner.decide(context)`. Use `decision.name` and
`decision.settings`, then call `decision.report(score, cost=cost)` once.
Feedback goes to the policy that made the choice even if the tuner now
uses another one. The simpler `choose()` and `report()` pair keeps only
the latest choice. A shallow copy refers to the same decision.
Only one caller can report it, even if two threads race. Further reports
raise `RuntimeError`, including after a custom policy raises during learning.
Deep-copying or restoring a tuner from a checkpoint gives it an independent
policy and pending choice. Synchronize access to the policy itself
when reporting different decisions concurrently.
`LinearBandit` snapshots the context at decision time. Custom bandits
can override `decision_context` to snapshot their own mutable inputs.

`UCB` and `ThompsonSampling` are the bandits themselves, and
`LinearBandit` chooses by what the situation looks like. All take
`cost_limit=` for options that may cost too much, and `discount=` below
one where options change.

For repeated trials with known outcomes, use `policy.run_into(rewards,
draws, choices, costs=..., available=...)` on UCB, Thompson sampling or a linear bandit.
Pack each step's arms consecutively in a flat double buffer for rewards
and optional costs. An optional byte mask uses the same order, with
nonzero entries for available arms. Each row needs an available arm.
Supply one uniform draw in [0, 1) per step to break ties. Thompson sampling
also takes `samples=`, a flat double buffer of independent standard normal
draws, one per step and arm. Supply finite numbers and a separate writable
`array("I")` with one slot per step for the selected arm indices.

With `LinearBandit`, pass `contexts=` as a flat double buffer with one
feature row per step, shared by every arm at that step. The policy scores
even untried arms using the context and each arm's uncertainty. After a
choice, drift increases the uncertainty of all arms. Only the chosen model
receives the Kalman correction. The policy reuses its correction workspace
and shares the fitted models with interactive calls.

For repeated batches of the same shape, bind the buffers once with
`play = policy.prepare_batch(rewards, draws, choices, ...)`. Fill the
inputs in place, then call `play()` to update the policy and write the
choices. Use contiguous buffers. Keep inputs separate from output.
Release the callable before resizing buffers. Each call validates the
current inputs, including draws and availability.

The policy keeps everything it knows in one native array. Reading
`policy.counts` exposes a live, editable Python list for compatibility.
Every later call synchronizes that list in both directions. For many short
calls, inspect counts at the end to avoid this extra work.

Elisa updates the same policy statistics used by `choose` and `learn`,
using only the chosen arm's outcome. Splitting a run at a row boundary
preserves these statistics. The draws are explicit so batches replay
without advancing the interactive random generator. A live environment
that only reveals the selected reward can still use `choose` and `learn`.

`HorizonChooser` uses a bandit to learn which of a learner's critics
should teach it. It draws from what it knows of each critic, or works on a
copy of a `bandit=` of your own; `best`, `episodes` and `returns` say what it
found. `save(path)` and `HorizonChooser.load(path, learner)` keep it, also within
an episode. `ExplorationRate` says how often to explore at all:
more when unsure and getting somewhere, less when neither.

For a sequence, `rate.update_into(uncertainty, rates, progress=progress, changed=changed)`
writes one rate per step into a writable double buffer. Use double buffers for
uncertainty and progress and one byte per change flag. Omitted progress and
flags default to zero. Each batch continues from the previous rate and patience
budget, including changes made through `update`. A change resets both before
the current step. Native fused arithmetic can differ from individual Python
updates by rounding.

To apply each new rate immediately, use
`rate.mix_into(probabilities, actions, uncertainty, output, progress=progress, changed=changed)`.
Each flat row contains `actions` probabilities. Supply separate input and
output double buffers. The native loop updates the rate before mixing each
row with the uniform distribution, without storing intermediate rates.
