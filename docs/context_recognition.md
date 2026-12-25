# Recognize a context from its action effects

`SuccessorContextFilter` helps an agent reuse learned controls when the
current observation cannot identify the environment. Supply a batch-one
CPU `SuccessorAdapter` and a mapping from context identifiers to saved
adapter states. The candidate contexts use the same predictor and
adaptation settings. The application can supply a shortlist and a
weighted prior.

At each real decision, capture EVLE once. The filter uses the same
activity for all candidate forecasts. Optional probes distinguish saved
contexts by how differently they predict the result of the same action.
After execution, report the actual action and its successor features
with the preceding snapshot.

```python
from elisa_learn import SuccessorContextFilter, SuccessorPlanner

detector = SuccessorContextFilter(adapter, saved_contexts, switch_probability=0.04)
planner = SuccessorPlanner(adapter.predictor, adapter=adapter)

adapter.predictor.observe([observation])
moment = adapter.capture()
scores = detector.probe_scores(moment, actions=allowed_probes)
probe = allowed_probes[max(range(len(scores)), key=scores.__getitem__)]
outcome = execute_probe(probe)
belief = detector.observe(moment, probe, outcome)

recognized = belief.resolve(minimum_probability=0.95)
if recognized is not None:
    detector.activate(recognized)
    # Consume the next real observation, then plan with the installed correction.
```

Call `probe_scores` only with actions the application is willing to take.
It returns a posterior-weighted measure of predicted outcome separation
in the original action order. Repeated queries leave the posterior and
EVLE activity unchanged. The probe score uses squared Hellinger
distance between Gaussian predictions. When contexts differ only by
action-dependent corrections, their pair distances are invariant to the
shared baseline forecast. A bounded cache reuses those distances across
visits.

`observe` combines the evidence with the previous belief and returns the
new posterior. It processes one real transition per call; `follow` takes
a recorded stretch of them at once and returns the chances after each. Give it
the rates and features as buffers of either precision, such as `array("f")`, and
the actions as 64-bit integers, and it reads them where they are. A positive
`switch_probability` mixes in the prior at each transition, allowing
strong evidence to identify a new regime after a long stay in the old
one. Set it to zero when the context persists throughout an episode.
Use `reset(prior=...)` to start fresh when the application knows an
episode ended.

The filter keeps a separate broad likelihood for an unknown context.
Its center is the shared predictor's forecast. `resolve` returns
`None` when the evidence fails to support a known context at the chosen
threshold. Distinct contexts that predict the same observations for
every available action remain ambiguous. Tune the noise scale and
threshold to the application's measurements. A recognized label can be
installed in the live adapter with `activate`; this copies the stored
correction so subsequent updates to the live adapter cannot alter the
bank.

`save(path)` keeps the belief and its settings in a file, and `restore(path)`
goes on from it in a filter of the same contexts in the same order. Keep the
adapter's states too.

## Reproduce the returning-context comparison

```sh
PYTHONPATH=src python3 -m benchmarks.prediction.context_recall --seed 81 --seeds 5
```

The benchmark starts with 16 saved contexts that share one visible
screen. Different actions reveal different parts of the context. The
saved corrections fit previously logged outcomes. On testing, each
probe reports a noisy response, and the installed correction chooses
the goal command. Compare discriminating probes with random probes and
an oracle-informed fixed order constructed from the true signatures.
All three use the same posterior and confidence threshold. The fixed
and random baselines also run with their full menus to show how many
probes they need when the five-probe limit is lifted.

The benchmark reports goal success, probe counts, and compute time
through the simulated decision. It measures cold-cache recognition
separately. It also tests out-of-bank successor observations and
compares recovery after an unannounced change with and without a
switch probability. The two switch filters receive identical actions
and noisy outcomes.
