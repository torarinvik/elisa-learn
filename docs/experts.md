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
A batch runs only the experts that it was sent to, and a step moves only those
that have learned something since the last one.

A team takes its networks over: the library then owns them, and using one of them
afterwards raises `RuntimeError`. Pass `network.copy()` to keep one as it was.
`experts.network(n)` and `experts.router()` give copies as they are now. To train or
change a network by itself, take it out and put it back:

```python
expert = experts.network(0)
RowTrainer(expert, optimizer="adam").fit(inputs, targets, SquaredError(), eta=0.01)
experts.replace(0, expert)
```

`replace` takes any network or team that reads and answers as the others do, and
`replace_router` a router with the same layers. The expert keeps its number and
what the router thinks of it.

`experts.inner(n)` is an expert that is a team itself. It lives in the outer one,
and answers and learns by itself too. It keeps the state of its latest forward pass:
finish the outer team's `backward` and `reward` calls first. If it answers something
else in between, or takes a step, run the outer team again before training. A team
that was not chosen can run at any time. After `remove` or `replace` has taken it
out, using it raises `RuntimeError`; `experts.inner(n).copy()` is a team of its own.

`experts.learn_by(optimizer="adam")` changes how the team learns from the next step on.
Going over to another kind of descent starts its averages at zero. A team among the
experts keeps its own options: `experts.inner(n).learn_by(...)` changes them.

`experts.save(path)` keeps a team and all that are in it in one file, and
`ExpertNetwork.load(path, optimizer="adam")` goes on from there. The file has the
averages of gradients, but not the options by which they learn. Elisa and C programs
read the same file. A team whose networks are in files of their own, from an earlier
version or a C program, becomes one again with `ExpertNetwork.load(path,
networks=[router, *experts])`, where one file may hold several experts.

To accumulate gradients, call `rows` and `backward` for each batch before a
single `step(eta)`. Pass the total number of rows as `over` to each
`backward` for a mean over the combined batches. Each expert that received
gradients steps once, those in a child included. Answers in between do not
replace what waits for the step. `fit`, `train_routes`, `split` and `remove`
refuse until it is taken.

A step consumes the forward pass. Run `rows` again before the next `backward`
or `reward`. Calling `step` without new gradients leaves optimizer counters and
weights unchanged.

`sleep(expert)` keeps an expert from being chosen until `wake(expert)`.
`split(expert)` adds a slightly different copy of one, and
`remove(expert)` takes one out.

Elisa programs do all of this without Python, with blocks of their own as
well: see [experts in native code](native_experts.md). C programs use
[the library](library.md#experts-from-c).

## Let them find their own specialities

`SpecialisingExperts` lets the experts compete for every row. Whoever
misses least learns most from it, and the router learns who that was.
Where the error stops falling and is not `good` yet, it splits the expert
that misses most in two, and takes the copy out again if that did not
help. Experts that hardly win a row are taken out too, as long as more than
`least` are left, or than answer a row if you leave it out.

Elisa computes the misses, assigns credit, follows the shares, errors and
progress, decides whether to split an expert or take one out, and makes the
change. `team.shares` has the recent share of the rows that each expert won, and
`team.errors` its part of the recent error. A change in team size starts a fresh
history. Programs without Python do the same with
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

`team.save(path)` writes who acts and how long the others have slept.
Save the experts and the router by themselves. `team.restore(path)` goes on from
there with as many experts and environments. If an episode was under way, give
the next `select_action()` what was seen last.

Elisa programs have [the same team](native_experts.md#learners-that-take-turns), and
C programs have it [in the library](library.md#experts-from-c).
