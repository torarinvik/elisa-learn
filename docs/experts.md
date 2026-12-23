# Divide work among experts

One network that has to do everything gets in its own way. Learning one
task undoes another, and every answer costs as much as the hardest one.
`elisa_learn.experts` divides the work: a **router** decides
which **expert** answers, and the others do not run at all.

| You have | Use |
| --- | --- |
| Networks that answer rows of inputs | `ExpertNetwork` |
| The same, and no idea who should do what, or how many are needed | `SpecialisingExperts` |
| Learners that act, one step after another | `ExpertTeam` |

## Experts that answer questions

```python
from array import array
from random import Random
from elisa_learn import MultilayerGLE
from elisa_learn.experts import ExpertNetwork, SpecialisingExperts

def make(*widths, seed):
    return MultilayerGLE.from_widths(32, widths, seed=seed)

experts = ExpertNetwork([make(2, 12, 1, seed=1), make(2, 12, 1, seed=2)], make(2, 8, 2, seed=3),
                        keep=1, optimizer="adam")
answers = experts.rows(array("f", [0.5, -1.0, 1.0, 0.0]))    # two rows of two inputs
print(experts.chosen)                                        # who answered each row
```

The router scores every expert, and for each row the `keep` best answer.
Teach them in either way, or in both at once:

- **By signals** at the answers, as with
  [`RowTrainer`](signals.md#choose-a-trainer): fill in `experts.signals`
  and call `experts.learn(eta)`. They teach the experts that answered.
- **By rewards**, which teach the router whom to choose. Let it try things
  out with `rows(inputs, explore=True)`, and call
  `experts.learn(eta, rewards=...)` with a reward for each row.
  Exploration reuses one float per row and expert for random rankings.
  The original scores remain available for reward learning.

To learn from many examples with an [objective](signals.md), `fit` does both for
every batch in one native call. With `explore=True` minus a row's loss is its reward:

```python
from elisa_learn.objectives import SquaredError

losses = experts.fit(inputs, targets, SquaredError(), eta=0.01, epochs=20, batch=32, explore=True)
```

It takes experts that are networks themselves. Python prepares every call, so give it
many examples or epochs at once.

`price` makes each reward smaller by what the chosen expert costs to run,
so the router learns to send easy questions to a small expert. An expert
may itself be an `ExpertNetwork`, with a router and experts of its own.
Ordinary experts share a native pass for each of forward evaluation, backpropagation
and the optimizer step. For a sparse batch, the Python binding sends only
the selected layers and their configurations. Each expert keeps its original
gradient slots. Elisa checks the offsets and layer sizes before writing to
the buffer. When several batches contribute to a single update, the optimizer
uses a separate schedule with one entry per contributing expert. Elisa
builds this schedule in index order and skips idle experts even if they
answered a later inference request. At 80% coverage or above, the binding
reuses the full layer list to avoid repacking almost every layer.

Nested networks keep their own forward state and run separately. The native router lists active
experts in index order and sizes the shared forward tape for the current
batch. When only nested networks answer, the outer network skips dense
layer packing and both dense passes. The optimizer checks the full update
schedule so dense gradients from earlier batches still apply. Python uses the nested subset to call each selected child and updates
the public `usage` list only for experts that answered.

A selected nested network keeps the state of its latest forward pass. Finish
the parent's `backward` and `reward` calls before running that child independently.
If a selected descendant runs again, even unsuccessfully, run the parent again
before training. Stepping a selected child also invalidates the parent's
forward pass. An idle child can run independently.

To accumulate gradients, call `rows` and `backward` for each batch before a
single `step(eta)`. Pass the total number of rows as `over` to each
`backward` for a mean over the combined batches. Each expert that received
gradients steps once, including nested experts. An intervening inference
pass does not replace the pending updates. Keep the team layout fixed
until the step finishes. Pending updates belong to the child that received
credit. Replacing a list entry cannot transfer its update to another child.
Finish the update before routing new rows to a replacement.

A step that applies gradients consumes the forward
pass. Run `rows` again before the next `backward` or `reward`. Calling
`step` without new gradients leaves optimizer counters and weights unchanged.
Reward-only training steps the routers that received credit, even after a
later inference pass selects different children. Before a new route replaces
the current one, Elisa merges rewarded routers into the same schedule as
pending gradients. A child with both kinds of credit steps once. A dense
expert selected only during reward training keeps its optimizer state.

`sleep(expert)` keeps an expert from being chosen until `wake(expert)`.
`split(expert)` adds a slightly different copy of one, and
`remove(expert)` takes one out. Both operations reject pending gradients
before changing the team. Apply them with `step(eta)` first.

Elisa programs can do all of this without Python, with blocks of their own as
well: see [experts in native code](native_experts.md).

## Let them find their own specialities

`SpecialisingExperts` lets the experts compete for every row. Whoever
misses least learns most from it, and the router learns who that was.
Where the error stops falling and is not `good` yet, it splits the expert
that misses most in two, and takes the copy out again if that did not
help.

Elisa computes the misses, assigns credit and scales each expert's signals
in one call. After a successful update it follows the shares, errors and
progress in one array of doubles, and decides whether to split an expert or
take one out. Python then makes the change to the networks. Reading
`team.shares` or `team.errors` exposes a live list, which then synchronizes
with that array each lesson. A change in team size starts a fresh history.
Programs without Python do the same with
[`elisa_learn_mixture_compete`](library.md#experts-from-c).

```python
random = Random(0)
team = SpecialisingExperts(experts, good=0.002, most=4)

def lesson():
    inputs, targets = array("f"), array("f")
    for _ in range(64):
        side, value = random.choice((-1.0, 1.0)), random.gauss(0, 1)
        inputs.extend((side, value))
        targets.append(side * value)       # one rule or its opposite, and the first input says which
    return inputs, targets

for _ in range(1500):
    error = team.learn(0.01, *lesson())
print(error < 0.01)     # True
```

With all the examples at hand, `team.fit(inputs, targets, eta=0.01, epochs=20)`
goes through them in native calls that end only where the experts change.

## Learners that take turns

Every expert of an `ExpertTeam` is an
[`ActorCritic`](delayed_rewards.md), and so is the router, whose actions
are the experts.

```python
from elisa_learn import ActorCritic
from elisa_learn.experts import ExpertTeam

def learner(actions, seed):
    return ActorCritic(MultilayerGLE.from_widths(1, (2, 8, 1), seed=seed), actions, dt=0.1, tau_m=0.1, tau_r=0.1,
                       actor_learning_rate=0.2, critic_learning_rate=0.2, gamma=0.9, lambda_actor=0.9, seed=seed)

team = ExpertTeam([learner(3, seed=1), learner(3, seed=2)], router=learner(2, seed=3), sleep="reset")
decision = team.select_action([[1.0, 0.0]])
print(team.acting(), decision.action)                   # which expert acts, and what it does
team.report_reward(1.0, [[0.0, 1.0]])
```

Use it as you would one `ActorCritic`. An expert that is not acting
**sleeps**, at almost no cost. A reward that comes while it sleeps still
teaches what it did before. `sleep` says what becomes of its memory
meanwhile:

| `sleep` | When the expert wakes |
| --- | --- |
| `"freeze"` | It goes on as if no time had passed |
| `"reset"` | It starts from rest |
| `"decay"` | It remembers less the longer it slept. Half is left after `half_life` steps. |
| `"slow"` | It has watched all along, at every `slowdown`th step |

`wake={1: alarm}` gives expert 1 a function of what is seen. Where the
function returns `True`, the router has to choose among those that did.


Native callers with flat dense parameters can use
`Routing::train_flat_moment_packed_routes` with a `FlatMomentLayers` record.
Keep one parameter column in layer order, with each layer’s weights followed
by its biases. The first and second moments use the same offsets in separate
columns. Momentum supplies an empty second-moment column. Supply one weight
count, bias count and learning-rate scale per layer. The native entry derives
the layer views, checks the complete layout, and updates the original buffers
in place. The packed route schedule retains its existing interface. The router
keeps its layer records and gives its models as one activation kind per layer,
from which Elisa builds plain models and refuses a column of the wrong length
or an unknown kind.

`Routing::train_flat_routes_with_workspace` accepts the same flat parameters
and schedule, plus a reusable FP32 workspace and separately owned gradients
and optimizer state. Let `batch` be the number of rows in a route, `kept` the choices per row,
and `places = batch * kept`. The workspace needs this many FP32 values.

```text
kept * (input_size + 2 * answer_size + below)
+ places * (1 + widest)
+ batch * (router_neurons + expert_count)
+ (below if kept > 1 else 0)
```

`input_size` and `answer_size` are the FP32 counts in one route, `below`
is `input_size` when any route requests input signals and zero otherwise,
and `widest` is the largest sum of layer output widths among the experts.
The entry checks capacity before training changes parameters or counters.
