# Keep what was learned, and go on learning

A network that learns something new tends to lose what it knew. One that
is held back too hard learns nothing new. The tools in
`elisa_learn.plasticity` set how freely which weights may
change. They work with a [`SignalTrainer` or
`RowTrainer`](signals.md#choose-a-trainer) on the CPU. C programs have
[the same tools](library.md#signals-from-c).

| You want to | Use |
| --- | --- |
| Set how freely a layer, neuron or weight learns | [`set_plasticity()`](#set-it-by-hand) |
| Learn a second task without losing the first | [`Rehearsal`, `Protection` or `ContextAdapters`](#learn-a-second-task) |
| Learn freely only where it helps | [`PlasticityRegulator` and others](#learn-freely-where-it-helps) |
| Let a network grow and shrink | [`AdaptiveCapacity`](#give-a-network-the-size-it-needs) |
| Let another program tune learning safely | [`Controls`](#let-another-program-set-it) |

## Set it by hand

```python
from elisa_learn import MultilayerGLE, RowTrainer

network = MultilayerGLE.from_widths(32, (4, 16, 1), seed=0)
network.set_plasticity(0, 0.1)                       # layer 0 takes a tenth of every step
network.set_plasticity(1, [0.0])                     # the one neuron of layer 1 stays as it is
network.set_plasticity(1, None)                      # and now it learns freely again
```

The share applies to the final step, after momentum, Adam and weight
decay. A weight with a share of zero does not move at all.

## Learn a second task

This benchmark teaches a network a rule and then the opposite rule, and
tests it on both. A score of 1 is perfect, and 0 is no better than always
saying the average.

| What was done | Score on the worse of the two |
| --- | --- |
| Nothing | -2.6 |
| `Protection`: important weights were held in place | 0.34 |
| `ContextAdapters`: each rule got gates of its own | 0.85 |
| `Rehearsal`: some old examples were learned again beside the new ones | 0.96 |

```sh
PYTHONPATH=src python3 -m benchmarks.learning conflict
```

Rehearse if you can keep examples. It costs the least to get right:

```python
from array import array
from elisa_learn.plasticity import Rehearsal

kept = Rehearsal(512, inputs=4, targets=1)
kept.add(inputs=array("f", [0.1, 0.2, 0.3, 0.4]), targets=array("f", [1.0]))
old = kept.sample(32)                                # learn from these beside the new examples
```

If you cannot, hold the weights that matter. `Importance` finds them from
some examples of the old task, and `PathImportance` notes while learning
which weights did the most good, so that it needs no examples afterwards.

```python
from elisa_learn.plasticity import Importance, Protection

trainer = RowTrainer(network, optimizer="adam")
importance, protection = Importance(trainer), Protection(trainer, strength=100.0)
trainer.rows(old["inputs"])
importance.observe()                                 # repeat for more examples
protection.consolidate(importance)

# From now on, after every step:
signals = trainer.rows(old["inputs"])
trainer.learn(0.003, array("f", [0.0]) * 32)
protection.pull(0.003)
```

`protection.shield()` instead makes important weights harder to move by
any step. `Importance`, `Protection` and `PathImportance` have
`save(path)` and `load(path, trainer)`. Save the network beside them.

### Give each situation its own gates

`ContextAdapters` gives every situation a gate on each value that the
network reads. The weights stay shared, so a new situation costs only a
few numbers, and learning it leaves the others alone. `FeatureGates`
learns which inputs are worth reading at all, and shuts out the rest.
Its `save(path)` and `load(path)` let that go on another day.

```python
from elisa_learn.plasticity import ContextAdapters

adapters = ContextAdapters(trainer, contexts=2)
inputs, situations = array("f", [0.1]) * (32 * 4), [0, 1] * 16
answers = trainer.rows(inputs, gates=adapters.packed_gates(situations))
for row in range(32):
    trainer.signals[row] = float(situations[row]) - answers[row]
trainer.backward()
adapters.learn(0.1)                                  # moves the gates of these situations alone
```

Use `packed_gates` for training. It gathers all selected layers in one
native call, fills unselected gates with ones and hands the buffer directly
to the trainer. Use `gates` to inspect or edit a dictionary of individual
layer buffers. Both accept one context index per row.

Call `learn` before requesting gates for another batch. It uses the most
recent context indices and reads the trainer’s packed gate signals without
changing them. Repeated contexts accumulate in input order. `tables` shows
every layer's gates, a row for each context, and may be written into.
`save(path)` and `load(path, trainer)` keep the gates beside the network's
own checkpoint. An Elisa program has all of this in `ContextFitting`, and a
C program in the functions named `elisa_learn_fitting_*`.

### Adapt gates over a stream of rows

With a CPU `RowTrainer` using reverse credit, pass a sequence of complete
batches to `fit`. Each batch uses the gates learned by the previous batch.
Inputs and targets follow the layout of `RowTrainer.fit`. Supply one
context index per input row. The objective must support row fitting.

```python
from elisa_learn.objectives import SquaredError

losses = adapters.fit(inputs, targets, situations, SquaredError(), batch=16, eta=0.1)
```

The call returns a loss per batch. It leaves weights and optimizer moments
unchanged. Every context index and input is checked before any gate moves.
If a later batch fails, the Python API raises `ValueError` with that count and
retains the completed updates. Use the separate forward and backward
calls when new observations depend on the preceding action.

## Learn freely where it helps

`PlasticityRegulator` watches errors and decides how large a share of
each step to take:

| Errors are | It says | Because |
| --- | --- | --- |
| Falling | `"learn"`: take it all | There is something to learn |
| Low, and not falling | `"preserve"`: hardly move | It is known |
| High, and not falling | `"doubt"`: be careful | It may be noise, or more than the network can hold |

```python
from elisa_learn.plasticity import PlasticityRegulator

regulator = PlasticityRegulator(low=0.05)
for step in range(800):
    share = regulator.observe([0.9 ** step], key="task one")
print(regulator.verdict("task one"), share)          # preserve, and 0.05 to multiply the learning rate by
```

Use `observe_into` when each error corresponds to a separate learning
step. It records the share after every step in a caller-owned buffer and
updates the same per-key state as repeated calls to `observe`. In contrast,
`observe(errors)` updates the share once after the entire group. A missing
error (NaN) leaves the progress estimates unchanged. The share still moves
towards the current target.

```python
from array import array

errors = array("f", (0.9 ** step for step in range(800)))
shares = array("d", [0.0]) * len(errors)
regulator.observe_into(errors, shares, key="task two")
```

Use contiguous float32 errors and writable, contiguous float64 shares.

`LearnedPlasticity` learns which share works best from feedback. For an
immediate result, call `choose(key)` and then `report(score)`. For delayed
or out-of-order results, keep `choice = regulator.decide(key)` from a
`LearnedPlasticity` instance. Use `choice.settings` as the share and call
`choice.report(score)` once.

Each of these goes on from a file as if it had never stopped. The errors have a
file of their own, whose keys you keep:

```python
from elisa_learn.exploration import LearningProgress

regulator.save("regulator")
regulator.progress.save("progress")
progress = LearningProgress.load("progress", regulator.progress.keys)
regulator = PlasticityRegulator.load("regulator", progress=progress)
```

`NeuronPlasticity` decides it for each neuron: one whose signals keep
changing their mind is following noise. `TraceTimescales` sets how long
each neuron's traces last, for [learning by
traces](signals.md#learn-without-looking-back). `save(path)` and
`TraceTimescales.load(path, trainer)` keep what it found out, and so do those of
`NeuronPlasticity`, whose shares are kept with the network.

## Give a network the size it needs

`AdaptiveCapacity` adds neurons to a hidden layer where the error has
stopped falling above `good`, and takes out those that do nothing:

```python
from elisa_learn.plasticity import AdaptiveCapacity

small = RowTrainer(MultilayerGLE.from_widths(32, (4, 2, 1), seed=0), optimizer="adam")
capacity = AdaptiveCapacity(small, good=0.01)
small.rows(inputs)
small.learn(0.01, array("f", [0.5]) * 32)
changed = capacity.observe(0.5)                      # the error of the lesson just learned from
print(capacity.width, changed)
```

`resized(network, layer, neurons, added=...)` makes such a change once.
`save(path)` and `load(path, trainer)` keep what is known of the layer, also while
new neurons are on trial.
[Programs without Python](native_networks.md) can do both.

## Let another program set it

`Controls` gives another program, such as an agent, one place to set how
a network learns, with bounds on everything and a record of what was
changed:

```python
from elisa_learn.plasticity import Controls

controls = Controls(trainer, learning_rate=0.01, protection=protection)
for name, control in controls.settings().items():
    print(name, control.value, control.meaning)
controls.set(learning_rate=0.003, update_limit=0.5)

trainer.rows(old["inputs"])
trainer.backward()
controls.step()                                      # in place of trainer.step()
```

To try settings out first, use `trial = controls.trial()`, which learns on
a copy of the network. `controls.adopt(trial)` then takes over what it
learned, if it went well. `controls.changes` has every change in turn, and
`controls.save(path)` and `Controls.load(path, trainer)` keep it with the
settings and the protection.

In Elisa they are `LearningControls` of
[`learning_controls.elisa`](../src/plasticity/learning_controls.elisa), which hold the guard that
takes the steps. `known` lists the controls and `state` has each one's value and bounds:

```elisa
controls: mutable LearningControls = try ControlledLearning::over(move guard, true, 0.01)
wanted: ControlSetting[2] = [ControlSetting{control: LearningControl.LearningRate, value: 0.003}, ControlSetting{control: LearningControl.LayerRate(1), value: 0.5}]
try ControlledLearning::set(&controls, &trainer, network, wanted[:])      # all of them or none
moved = try ControlledLearning::step(&controls, &trainer, network)
try ControlsCheckpoints::save(&controls, "controls")                      # with the record of changes
```

`trial` copies the trainer and its network too, and `step_by` performs the effect `StepTaking` for a
trainer that takes steps of its own. From C, the functions `elisa_learn_controls_*` of
`elisa_learn_credit.h` do the same over a guard and a trainer that the program holds.
[`learning_controls.elisa`](../tests/plasticity/learning_controls.elisa) is a complete program.
