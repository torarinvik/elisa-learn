# Plan with learned action effects

`SuccessorPlanner` chains a trained `SuccessorPredictor` to answer questions
such as which command can eventually reach a goal. Train the predictor on
ordinary transitions with [predictive learning](predictive_learning.md).
Planning runs on a batch-one CPU predictor, including a CPU copy made from
a predictor trained on a GPU.

## Run a search

```python
from elisa_learn import SuccessorPlanner

# predictor has been trained. Its predicted features can be fed back as inputs.
planner = SuccessorPlanner(predictor, beam_width=4)
predictor.observe([observation])
plan = planner.plan(
    observation,
    (0, 1, 2),
    score=lambda next_features, path: next_features[0],
    terminal=lambda next_features, path: next_features[0] >= 0.9,
    horizon=6,
    max_evaluations=64,
)
if plan is not None:
    action = plan.actions[0]
```

Advance the live predictor once per real observation with `observe` or
`encode`. An actor on the same network can supply the forward pass too.
The planner uses the action forecasts already in the live output layer.
It copies membrane activity into separate scratch rows for imagined
branches. It batches the next set of branches in one forward call, with
no change to the real network's state, weights, or step counters. Keep the
live predictor outside training while a search reads its parameters.

Supply the legal actions as a collection, or as a function of the observation
and the path so far. `score` rewards higher-valued predictions and can
account for the total path. `terminal` can identify success using the
predicted features. A terminal branch wins over a nonterminal branch.
The result has one forecast in `predictions` for each action in
`actions`. Compare the forecast for the executed action with the next
real observation before reusing the suffix. Replan if that observation
disagrees or the next action becomes unavailable.

Use `to_observation` to turn predicted features into the next EVLE input,
for example by decoding a discrete location or reattaching a
goal-independent context. With a compositional predictor,
`action_descriptors` on the planner supplies a replacement catalog and
the actions index that catalog. This can include descriptions that
were absent during training.

## Pick a search budget

The default beam search keeps at most `beam_width` candidates for
the next depth. It advances only the retained branches and stops at the
first depth with a terminal forecast, a full budget, or an empty frontier.
`max_evaluations` bounds the number of action forecasts examined,
including candidates removed by state matching.

When observations fully identify future dynamics for the task, pass
`state_key` to avoid revisiting equivalent states. This function must
map real observations and predicted features to the same identity
space. Keep it absent when distinct histories with the same visible
observation can lead to different effects. Use `search="graph"` with a
state key to search a shared frontier, prioritizing shorter paths and
higher scores. Graph search retains the shallowest visit to a keyed state;
supply a key that includes any context needed by the goal and legal
actions. Both searches return the best result they find within the
supplied limits.

## Reproduce the detour experiment

```sh
PYTHONPATH=src python3 -m benchmarks.prediction.multistep_planning \
  --seed 31 --seeds 5 --routes 72 --passes 96
```

EVLE sees 136 single-step transitions per layout, without goal or route
labels. The benchmark then gives it start–goal pairs that require moving
away from the goal around a wall. It compares greedy decisions, a
two-step horizon, beam and graph search, verified route reuse, and
recovery with one dropped command per route. It reports success, moves
relative to a shortest-path oracle, forecast evaluations, and latency.
Each layout has its own fitted predictor.

## Plan an inspection under uncertainty

Use `ContingentSuccessorPlanner` when several hidden states can explain
the same observation. Give each hypothesis its own batch-one CPU
`SuccessorPredictor`. They can be copies of the same fitted model.
The application supplies a prior and an outcome decoder. Given a
hypothesis index, action ID, and predicted features, the decoder emits
`ObservationOutcome(observation, probability, reward, terminal)` values
whose probabilities sum to one.

```python
from elisa_learn import ContingentSuccessorPlanner, ObservationOutcome

def outcomes(hypothesis, action, forecast):
    # Inspection predicts a probability. The other actions make a final choice.
    if action == 2:
        positive = min(1.0, max(0.0, forecast[0]))
        return (
            ObservationOutcome((0.0,), 1 - positive, reward=-0.04),
            ObservationOutcome((1.0,), positive, reward=-0.04),
        )
    return (ObservationOutcome((), 1.0, reward=forecast[1], terminal=True),)

planner = ContingentSuccessorPlanner(hypotheses, max_outcomes=2,
                                    to_observation=encode_hypothesis)
for slot, predictor in enumerate(hypotheses):
    predictor.observe([encode_hypothesis(slot, visible)])

plan = planner.plan(visible, prior, (0, 1, 2), outcomes, horizon=4, max_evaluations=192)
if plan is not None:
    # The application executes the action and encodes its real successor.
    next_visible, terminated = execute(plan.decision.action)
    branch = plan.decision.after(next_visible, terminal=terminated)
    if branch is not None:
        prior = branch.posterior
        continuation = branch.decision
```

`encode_hypothesis` maps an observable feature tuple to the EVLE input
for that hypothesis. Omit it when outcomes already match the input
shape. Use canonical, discrete observation tuples and include any
visible evidence, such as a reward signal that distinguishes outcomes.
Outcomes with the same tuple and terminal flag share one Bayesian
posterior and policy continuation. If the application sees an
unmodeled outcome or executes a different action, refresh its belief
before planning again. The application advances each live predictor once
for the next real observation, even when it reuses a continuation.

Search maximizes expected discounted reward up to the completed horizon.
It returns the deepest fully evaluated plan under the hypothesis-action
evaluation budget, or `None` when the budget cannot cover the first
decision or there are no legal actions. A branch can end at a terminal
outcome, at an empty action menu, or at the horizon. The planner
reuses exact forecasts, imagined states, and completed decisions within
a search. Callbacks must be consistent for the same input during that
search, and live weights and states must stay fixed until it returns.
`evaluations` counts charged hypothesis-action candidates,
`distinct_forecasts` counts actual head calls, and `imagined_steps`
counts speculative EVLE rows advanced. The hypothesis set stays fixed
during planning. The caller decides how to construct, calibrate, and
refresh it. The library searches and imagines, and
[programs without Python](library.md#predictions-from-c) can plan with it over
predictors, or over hypotheses of their own.

In Elisa, `OutcomePlans::plan` of
[`contingent_planner.elisa`](../src/prediction/contingent_planner.elisa) plans over
`SuccessorPredictor` values, and over corrected ones. A handler of `OutcomeJudgement` says what
is possible, how an action may turn out and what each network sees then:

```elisa
catalog: mutable darray[f64] = SuccessorPredictors::catalog(&first)
models: SuccessorModel[2] = [OutcomePlans::hypothesis(&first, catalog[:]), OutcomePlans::hypothesis(&second, catalog[:])]
can OutcomeJudgement with Inspecting():
    plan = try OutcomePlans::plan(models[:], rule, visible[:], prior[:])
    if OutcomePlans::after(&plan, plan.end.decision.usize(), seen[:], false) is branch:
        go_on(plan.tree.branches[branch].decision)
```

There every observation has as many numbers as the first, also a terminal one, where Python takes
tuples of any length. [`contingent_planner.elisa`](../tests/prediction/contingent_planner.elisa) is a
complete program.

When the likelihoods should come from logged transitions, train an
[outcome successor](outcome_successors.md) and pass its distribution to
the contingent planner.

### Reproduce the two-sensor benchmark

```sh
PYTHONPATH=src python3 -m benchmarks.prediction.selective_sensing \
  --seed 41 --seeds 5 --passes 140
```

A trial hides one of four configurations. The policy can pay to read
either of two noisy sensors before choosing a configuration. EVLE fits
the next-reading and terminal success features from 9,360 logged
transitions per seed, pooling repeated draws under the same training
condition. Each seed evaluates 96 cases at sensor reliabilities held out
from training. Evaluation integrates the true sensor distribution
exactly and scores success minus the cost of the sensors used.

The fixed-schedule oracle knows the true likelihoods and selects the
best precommitted combination of up to three readings for each case.
The adaptive oracle gets the same likelihoods and may decide what to
read next after seeing a result. A no-sensing baseline and a learned
policy with a one-reading horizon are also included. The benchmark
reports success, net reward, sensing cost in readings, decision
latency, and the number of cases where the first reading changes
whether or how the policy senses again.
