# Learn how a world works

`elisa_learn.models` learns what comes next, what must have
been done, and how to get somewhere. `elisa_learn.hierarchy`
learns what lies behind what is seen. For predictions of fixed features
that share a network with `ActorCritic`, see
[predictive learning](predictive_learning.md).

## Predict what comes next

`WorldModel` watches a world and learns how it goes on. It keeps a state
of its own, so it can follow things it no longer sees, and it says how
sure it is.

```python
from random import Random
from elisa_learn.models import WorldModel

BATCH, STEPS = 16, 8
LEFT, RIGHT = 0, 1
random = Random(0)
model = WorldModel(1, actions=2, state=8, hidden=(32,), batch=BATCH, seed=0)

# A cart on a rail moves a little to the left or to the right. It should be at 1.
for _ in range(600):
    places, seen, actions, rewards = [random.uniform(-1, 1) for _ in range(BATCH)], [], [], []
    for step in range(STEPS):
        seen.append([[place] for place in places])
        for row in range(BATCH):
            action = random.choice((LEFT, RIGHT))
            places[row] += 0.2 if action == RIGHT else -0.2
            actions.append(action)
            rewards.append(-abs(places[row] - 1.0))
    seen.append([[place] for place in places])
    model.learn(seen, actions, rewards=rewards, eta=0.004)

# Watch it once, and then drive it with eyes closed.
model.reset()
model.correct([0.0])
for action in (RIGHT, RIGHT, LEFT, RIGHT):
    model.predict(action)
    model.correct(None)
print(model.belief().mean[0])     # near 0.4
```

`learn()` takes one block of experience: the observations of every step
and one more, the actions between them, and if you like the rewards and
which steps ended an episode. A feature that is `None` or NaN was not
observed. That is kept apart from a feature that was seen to be zero.
While learning, the model withholds some observations from itself, at the
rate `withhold`, so that it learns to go on without them.

As an [estimator](estimation.md), it follows one world with `predict()`,
`correct()` and `belief()`. `follow(observations, actions)` does the same
for a whole recorded stretch in one call, and returns what the model
expected at each step and how likely what came was. `imagine(plans)` says where several plans
would lead, without moving the belief. Pass `futures=3` where the same
step may turn out in different ways, and `timed=True` where steps take
different lengths of time.

`model.save(path)` keeps all of it in one file: the network, the settings, how it learns and
where it stands in the world it follows. `WorldModel.load(path)` brings it back, and programs
in Elisa and C [use the same file](library.md).

Elisa lays out what the network reads, compares what it says with what came,
and decodes the whole batch of forecasts, each in one call. For multiple
futures, each predicted variance includes uncertainty within each outcome
and the spread between their means. Each call returns its own observations,
variances, rewards and termination probabilities, so later plans can be
evaluated without overwriting earlier predictions.

## Plan with what was learned

```python
from elisa_learn.models import BeliefPlanner

planner = BeliefPlanner([model])
plan = planner.plan(3, candidates=16, rounds=2)
print(plan.actions)               # [1, 1, 1]: on to the right
```

`BeliefPlanner` tries many plans in the model and returns the one that
should bring the most reward. `caution=` avoids what the model is unsure
of. Give it several models, trained apart, and `curiosity=` seeks out what
they disagree about, where there is something to learn. The search runs in the
library, and Ctrl-C ends it between two rounds. A model of your own, or a
`score=`, is called by it once in each round. If no model is a `WorldModel`,
one of yours needs an `observation_width` to plan with.

[Programs without Python](library.md#predictions-from-c) can train such a model,
follow a world with it and plan.

Use `planner.scores(plans)` to compare a fixed set of candidates. For
repeated scoring, `planner.scores_into(plans, totals)` fills an
`array("d")` with one score per plan, in the original order. Models must
agree on the number of steps, plans and observation features. Elisa
combines their forecasts using current trust, discounting future rewards
by the probability of reaching each step. A custom `score=` callback
runs once per model and replaces only its reward calculation.

Native Elisa callers can compute a value directly for each forecast and
plan without storing a separate array of values. Install a static handler
for `Planning::Objective` around `Planning::scores_with`. Its
`value(model, discounts, count, plan)` receives the forecast, one discount
per step, the number of plans and the zero-based plan index. Reward and
termination rows use `step * count + plan`. The handler determines the
whole value, including any discounting or termination. The scorer still
applies trust, caution and curiosity. It checks every forecast shape
before calling the handler. See [the native example](../tests/models/planning.elisa).

For the built-in objective, use `Planning::scores` under
`can Planning::Scoring`. It uses each forecast's supplied values when
present and discounted rewards otherwise.

## Learn a code for what is seen

Raw observations are often large and full of detail that does not matter.
`PredictiveEncoder` learns to boil them down to a short **code** that
keeps what helps to tell the next code, or the action that led to it.

```python
from array import array
from elisa_learn import MultilayerGLE
from elisa_learn.models import GoalController, GoalPolicy, PredictiveEncoder
from elisa_learn.objectives import Decorrelation, Objectives, VarianceFloor

CODE, ACTIONS = 2, 2
def make(*widths, seed):
    return MultilayerGLE.from_widths(8, widths, seed=seed)

encoder = PredictiveEncoder(
    make(4, 16, CODE, seed=0), dt=0.1, tau_m=0.1, tau_r=0.1, actions=ACTIONS, optimizer="adam",
    forward=make(CODE + ACTIONS, 16, CODE, seed=1),       # a code and an action give the next code
    inverse=make(2 * CODE, 16, ACTIONS, seed=2),          # two codes give the action between them
    objectives=Objectives(variety=VarianceFloor(1.0), difference=Decorrelation(1.0)))

observations = array("f", (random.gauss(0, 1) for _ in range(3 * 8 * 4)))     # two steps and one more
losses = encoder.learn(observations, [random.randrange(ACTIONS) for _ in range(2 * 8)], eta=0.003)
codes = encoder.encode(observations)      # one code for each step and row
```

The forward model is taught by a slow copy of the encoder, and the
objectives keep all codes from becoming the same. For actions that are
lists of numbers, such as how far to turn a wheel, pass `action_width=`
in place of `actions=`.

## Get to a goal

`GoalController(encoder).route(code, goal, steps=4)` searches: the inverse
model proposes actions, the forward model says where they would lead, and
the most promising are followed further. `GoalPolicy` turns routes that
worked into a habit that needs no search. Every place on a route is a goal
that was reached, so one route teaches many:

```python
route = GoalController(encoder).route([0.0, 0.0], [1.0, 1.0], steps=3)

habit = GoalPolicy(make(2 * CODE, 16, ACTIONS, seed=3), CODE, actions=ACTIONS, optimizer="adam")
habit.practise(codes=[[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]], actions=[0, 1], eta=0.01)
action = habit.choose([0.0, 0.0], [1.0, 1.0])
```

To search with knowledge of your own, override the encoder's `propose()`,
which says what to try from each code, or `predict()`, which says where that
leads. The controller asks each once for every step of the search.

Try a new route out in the world before practising it. The model may be
wrong.

## Explain what is seen

`PredictiveHierarchy` has levels, from what is observed up to what lies
behind it. Each level predicts the one beneath. Seeing means finding the
explanation whose predictions miss least, and learning means making the
misses smaller. Every sensor has its own precision, learned from how well
it is predicted, so a blurred one stops counting for much.

```python
from elisa_learn.hierarchy import PredictiveHierarchy

hierarchy = PredictiveHierarchy({"sensors": 6, "causes": 2}, seed=0)
for _ in range(200):
    rows = []
    for _ in range(32):
        left, right = random.gauss(0, 1), random.gauss(0, 1)
        rows.append([left, left, left, right, right, right])
    hierarchy.see(rows)
    hierarchy.learn(0.1)
print(hierarchy.complete([[1.0, None, 1.0, -1.0, None, None]]).tolist())   # the rest, as it suggests
print(hierarchy.surprise.tolist())      # how unlikely each of the latest rows was, level by level
```

`save(path)` and `PredictiveHierarchy.load(path)` go on where the hierarchy was, also from the
file of a program in Elisa or C.
