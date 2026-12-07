# Plan with learned action effects

`SuccessorPlanner` chains a trained `SuccessorPredictor` to answer questions
such as which command can eventually reach a goal. Train the predictor on
ordinary transitions with [predictive learning](predictive_learning.md).
Planning runs on a batch-one CPU predictor, including a CPU copy made from
a predictor trained on a GPU.

## Run a search

```python
from elisa_latent_equilibrium import SuccessorPlanner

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
