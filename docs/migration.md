# Moving to the library's own networks and objectives

What a Python program may have to change now that the library owns the
algorithms and the memory. Each line says what is different and what to write
instead.

## Networks

The memory of a CPU network belongs to the library, and its layers show it live.
What copies an array still gives a copy: `old = layer.weights[:]`, `copy.copy` and
`deepcopy` keep the values from before a step, and need no change. The same holds for
mixtures and `BatchActorCritic`. A `DenseGLE` that is in no network yet still has
arrays of its own.

Read and write whole buffers, as in `layer.weights[:] = values`: one number after
another in Python is two to three times slower than it was with an array.

| Before | Now |
| --- | --- |
| `layer.weights` and the other buffers of a network's layers were arrays | They are `LiveValues`, which read, write, slice, compare and copy as an array does. Where a program asks for `type(values) is array`, give it `layer.weights[:]`. |
| `memoryview(layer.weights)` had the format `"f"` | It has `"<f"`, which a check for `"f"` and an assignment to its slices refuse. Write `layer.weights.view`, whose slices are live too. |
| `layer.weights = values` kept that very array | It copies the values into the network. To change them later, write to `layer.weights`, not to `values`. |
| `layer.weights = values` of another size or type was refused by the next call | It is refused at once, and nothing changes. Give FP32 values of the same number; make a new `DenseGLE` for another shape. |
| `layer.weights.append(...)`, `.pop()` and `del layer.velocity[:]` | A layer keeps its size. Write `layer.velocity = array("f")` to start a moment again from zero. |
| `other.weights = layer.weights` let two layers share one buffer | It copies. Put the same layers into both networks with `MultilayerGLE(network.layers)`. |
| `MultilayerGLE(network.layers[:1])`, or layers of several networks | Refused while those networks are there. Copy the layers first: `copy.deepcopy(layer)`. |
| `copy.copy` of a network, a population, a layer, a trainer of signals, rows or rollouts, a filter, a `PredictiveHierarchy`, an `ExpertNetwork` or `Controls` gave one that shared its numbers and counted on its own, and could spoil the original | Refused with a `TypeError` that names the way to an independent one, such as `network.copy()` or `copy.deepcopy(estimator)`. Where the same one is meant, use it itself. |
| `run` and `train` took a layer whose own `tau_m` or `tau_r` was not a number, and learned nothing but that | Refused with a `ValueError`, and nothing changes. |
| `MultilayerGLE.load` and `GLEPopulation.load` took `NaN`, `Infinity` and numbers beyond single precision from a file that no `save` writes | They raise a `ValueError`. For `NaN` and `Infinity` it says where the file is no JSON, and for a number too large it names the layer and the part. So it does for a part that is missing, which was a `KeyError`. |
| An array taken from a layer before it joined a network showed what the layer learned | It keeps the first values. Read `layer.weights` again after making the network. |
| A buffer taken before the first step with momentum or Adam showed what was learned after it | It stays readable and keeps the values from before that step. Read `layer.weights` again. |
| `velocity` and `second_moment` were kept for each layer apart | All layers of a network have them once one has. They are zero where nothing was learned. |
| `fit` lent a `train` of your own the very frames that it was given | It lends a copy that can only be read. Copy it to change it: `array("f", frames.cast("B").cast("f"))`. |
| `fit` with a `train` of your own wrote its `checkpoint` after `schedule.observe` | It writes it before, as every other fit does. |
| A class of its own under `PopulationFitting` could replace `_fit_pass` and `_shuffled_training` | The library makes the chunks. Do what those did in `train`. |

Checkpoints and pickles from before can be read, and go on as they would have.

## Estimation

| Before | Now |
| --- | --- |
| `NoiseEstimate.rate` could be set to any number, and the next `observe` refused it | A rate outside 0 to 1 is refused at once. A shallow copy shares the rate as it does the numbers; `copy.deepcopy` makes an estimate apart. |
| `NoiseEstimate.mean`, `.variance`, `.count` and `ChangeDetector.usual` went on changing with later values, and could be written | They are copies, which refuse to be written. Read them again after `observe`. |
| `Calibration.scale`, `.coverage`, `.count` and `.rate` could be assigned | They can only be read. Make a new `Calibration`, or `load` a saved one. |
| A `CategoricalFilter`, `KalmanFilter`, `ExtendedKalmanFilter`, `ParticleFilter` or `ParticleWalk` could be pickled | Refused with a `TypeError`. Write it with `save(path)`, and `restore(path)` in one with the same model. `copy.deepcopy` works as before. |
| After `CategoricalFilter.reset()` what could be seen still followed from the last action | It is what could be seen at first. Call `predict(action, dt=0)` for the table of an action. |
| `CategoricalFilter` said that rows of `chances` differ in length when it smoothed | It says so when it is made. |
| `CategoricalFilter.correct` raised `KeyError` after an action without a table | It raises `IndexError`, as for any observation that cannot be. |
| `CategoricalFilter.correct` called a subclass's own `weigh` | Refused with a `TypeError`. Say in `chances` what each situation makes likely, or override `correct` too. |
| `ParticleFilter` took guesses of different sizes, and `move` could change the size or return other than numbers | Every guess has as many finite numbers. Keep anything else beside the filter. |
| `move` could keep `random` to draw from it later, seed it or take its state | It draws only while `move` runs. Give the filter a `seed`; `save(path)` writes the random numbers too. |
| `ParticleFilter.restore` and `ParticleWalk.restore` kept the filter's own `renew` and random numbers | They go on with those of the file. A file from before has neither, and changes neither. |
| A `ParticleWalk.filter_into` that failed left the steps before applied | It changes nothing. Give it those steps by themselves to have them applied. |
| An estimator took any attribute, such as a `switch` that is none of its own, and passed over it | Refused with an `AttributeError`. Say settings when you make it; a class of your own may have attributes of its own. |
| A `ParticleFilter` with `move` and `likelihood` of your own took about a tenth of a microsecond for each call of them | It takes about six times as long, as the library calls them. For many thousands of guesses handle the effect `GuessModel` in Elisa, or use `ParticleWalk` where it fits. |
| `MixtureEstimator` took a `prior` with weights below zero, or none above | Refused with a `ValueError`. |
| `UncertaintyReport.set` took a variance below zero, and `precision` a `floor` of zero or less | Refused with a `ValueError`. |
| `gaussian_information` passed over what one of its two lists had more than the other, and raised `ZeroDivisionError` without noise | Both raise a `ValueError`, and so does a variance below zero. Give as many of each, with some noise in every number. |

## Experts

| Before | Now |
| --- | --- |
| A router with `credit="traces"` | Refused: a mixture answers each row on its own. Leave out `credit`, or pass `"reverse"`. |
| `backward(signals, over=0)` raised `ZeroDivisionError` | It raises `ValueError`. Leave out `over` for the mean over the rows, or pass the number of rows to divide by. |
| Experts whose layers are a subclass of `DenseGLE` | Refused. Use `DenseGLE` layers, and do what the subclass did before `rows()` or after `step()`. |
| One network in two places of a mixture | Refused. Give each place a network of its own, for example a `deepcopy`. |
| `reward()` without `backward()` before it added up the rows | It takes their mean, as after `backward()`. For steps of the old size, multiply `eta` by the number of rows. |
| `prepare_flat_routes(experts)` | Gone. Delete the call: the networks always lie side by side. |
| `with retain_route_parameters(experts):` | Gone. Delete the line and keep its body: nothing is packed for a call. |
| `split(...)` and `SpecialisingExperts` drew a copy's weights with Python's `random` | They draw with the library's generator, just as wide around the old weights, but a seed gives other numbers. Save a team rather than making it again from its seeds. |
| `ExpertNetwork(experts, router)` trained your own networks in place | It takes them over. Using one afterwards raises `RuntimeError`, which names the mixture. Pass `network.copy()` to keep one as it was. |
| `mixture.experts[n].network` and `mixture.router.network` were the networks that learned | `mixture.network(n)` and `mixture.router()` give copies as they are now, and `len(mixture)` says how many experts there are. Where you wrote to live weights or trained an expert by itself, take it out, change it, and put it back with `mixture.replace(n, network)` or `mixture.replace_router(network)`. |
| `mixture.experts[n]` was an `ExpertNetwork` of its own | `mixture.inner(n)` is that expert, and learns by itself too. It goes with its place: `mixture.inner(n).copy()` is one of its own. |
| `ExpertPlan.Mixture(behind)` in Elisa counted the places to a mixture in a list of the caller's | `ExpertPlan.Mixture(members)` takes the mixture's own list, `ExpertMixtures::whole(&owned)[:]`, and copies all that are in it. |
| A file of an Elisa mixture with mixtures among its experts held only the outer one | Refused when it is read, since the others were in files of their own. Save the outer one again with this version, which keeps them all. |
| `ExpertTeam.usage` was a live list that could be set | It is a new list each time, which refuses to be written. Ask for it again after a step. |
| `mixture.usage[0] = 0`, and the same for `shares` and `errors` of `SpecialisingExperts` | Refused. Assign the whole list: `mixture.usage = [0, 0]`. |
| `SpecialisingExperts`, or an `ExpertNetwork` around another, called `rows()`, `backward()`, `reward()` and `step()` of a class of your own | Refused when it is made: the library does them in one call. `learn()` of such a class still calls them. |
| Several experts that `wake` calls for came to the router in the order of the dict | They come in the order of the experts. |
| What `see`, `activity`, `misses` and `surprise` of a `PredictiveHierarchy` return was its own memory, which you could write to | It is a copy of what the hierarchy has then. Change what was learned with `load_state_dict`. |
| `pickle` took a `PredictiveHierarchy` | Refused with a `TypeError`. Use `save(path)` and `load(path)`. `copy.deepcopy` works as before. |
| `PredictiveHierarchy.load_state_dict` took any numbers | They have to be finite, and variances above zero. Others are refused, and change nothing. |
| `activity`, `misses` and `surprise` before the first `see` raised a `TypeError` | A `RuntimeError` that says so. |
| `misses` and `precision` of the topmost level raised an `IndexError` | A `ValueError`, as nothing predicts that level. |
| A `PredictiveHierarchy` took any `seed` that `random.Random` does | A whole number of at most 64 bits, which draws the same weights as before. |
| An `ExpertTeam` that was pickled before | Not readable. Make it again around its experts and router. |
| An `ExpertTeam` asked each learner from Python | Where the experts and the router are all `ActorCritic`s on the CPU, with networks of their own and the same critics, the library takes the turn in one call: about 85 µs for two small experts. It asks other learners, such as teams within teams, through callbacks into Python, which takes about 115 µs for the same team. Give a team learners of the first kind where the time counts. |
| After `ExpertTeam.select_action()` refused `available_actions` that name an unknown action or one twice, the router waited for a reward | A team that takes its turns in one call refuses them before anyone has chosen: call `select_action()` again with the right ones. |

### Without `MixtureLearner`, `CompetingMixture` and `DenseTeam`

These classes of `elisa_learn.networks` did what `ExpertNetwork` and `SpecialisingExperts`
do, over networks of another class. They are gone. From the same weights and settings, the
others learn the same to the last digit.

| Before | Now |
| --- | --- |
| `MixtureLearner(DenseNetwork(...), DensePopulation(...))`, or a list of `DenseNetwork`s | `ExpertNetwork(experts, router)`. Make each network as a `MultilayerGLE`, for example with `MultilayerGLE.from_widths(1, widths, seed=n)`. Seeds draw other weights there. |
| `optimizer="adam"` of the networks, and `threads` of the mixture | They are options of the `ExpertNetwork`. `keep`, `price`, `costs`, `entropy` and `seed` are the same. |
| `mixture.router`, `mixture.experts` and `experts.part(n, layer, "weights")` | `experts.router()` and `experts.network(n)` give copies, whose layers have `weights` and the other parts. Put a changed one back with `replace_router(router)` or `replace(n, network)`. |
| `mixture.keep` and `len(mixture.experts)` | Remember what you gave as `keep`. `len(experts)` is how many experts there are. |
| `mixture.rows(inputs, explore=...)` of as many rows as the router's batch | The same, of any number of rows. |
| `mixture.learn(eta, signals, rewards=..., weight_decay=..., momentum=..., nesterov=..., second_decay=..., epsilon=...)` | `experts.learn(eta, signals, rewards=...)`. Give the other settings once, as options of the `ExpertNetwork`: `betas=(momentum, second_decay)` for Adam. Change them between lessons with `experts.learn_by(...)`. Momentum is 0 unless you give it, where networks made for momentum had 0.9. |
| `mixture.fit(inputs, targets, objective, eta=...)` | The same, with `batch=` for what was the router's batch. |
| `mixture.usage`, `chosen`, `sleep(n)` and `wake(n)` | The same. |
| `mixture.save(path)`, with the networks saved beside it | `experts.save(path)` keeps all in one file. |
| `mixture.load(path)`, over networks loaded from their own files | `ExpertNetwork.load(path, networks=[router_path, *expert_paths], optimizer=...)` reads the same files and goes on from there. |
| `CompetingMixture(mixture, candidates=..., least=...)` | `SpecialisingExperts(experts, candidates=..., least=...)`, with the same other settings. The `keep` of the experts is how many answer a row when nobody competes, and `least` is no fewer. |
| `growing.learn(eta, inputs, targets, ...)` and `growing.fit(inputs, targets, eta=..., ...)` | The same on `SpecialisingExperts`, with `batch=` for `fit`, and with the settings of the descent as options of the experts. |
| `growing.mixture`, another one after each change of the experts | `growing.experts`, always the `ExpertNetwork` that you gave. |
| `DenseTeam(networks)`, its `networks`, `part(n, layer, name)`, `team[n]` and `len(team)` | `ExpertNetwork` takes experts of any depth and width. `experts.network(n)` and `len(experts)` say what is in it. |

## Plasticity

| Before | Now |
| --- | --- |
| `Protection.importance` was a live array that could be written | It is a new array each time, which refuses to be written. Give `consolidate` the numbers you want. |
| `consolidate` took importance below zero | Refused, as is a negative `keep`. Pass zero for a weight that may move freely. |
| `Controls.trial()` shared the importance of its `Protection` with the original | Each has its own from then on. |
| `copy` and `pickle` took a `Protection`, a `PathImportance`, an `Importance`, `ContextAdapters` or an `AdaptiveCapacity` | Refused. Use `save(path)` and `load(path, trainer)`. |
| `copy` and `pickle` took `FeatureGates` | Refused. Use `save(path)` and `FeatureGates.load(path)`. |
| `ContextAdapters.tables` was a dict of arrays that could be replaced | It is a read-only mapping of live views. Write into one, `tables[0][:] = array("f", ...)`, and copy it with `array("f", tables[0])`. |
| `ContextAdapters.fit` learned from the batches before an input that is no finite number | Refused before anything is learned. |
| `FeatureGates.scores` was an array | It is a live view of the library's numbers. Write into it, `scores[:] = array("f", ...)`, and copy it with `array("f", scores)`. |
| `FeatureGates` took a price or signals that are no finite numbers | Refused. |

## Objectives

| Before | Now |
| --- | --- |
| `Decorrelation(group=...)` and `Consequences` drew with Python's `random` | They draw with the library's generator, so the same seed gives other groups and pairs, just as evenly spread. Compare averages with older runs, not single numbers. |
| One `Decorrelation` under two names in `Objectives` drew twice | Both names get the same groups. Make two objectives with seeds of their own. |
| `Objectives.native_batch` | Gone. Delete the check: every collection is one native call, with your own objectives in it. |
| `objectives.losses["a"] = value` | Refused: `losses` and `sizes` report the latest `add()` in a new dict each time. Write to `dict(objectives.losses)`. |
| `teach()` took a network on a GPU by some methods | It takes CPU networks. On a GPU use `SignalTrainer`. |
| An objective that raised inside `teach()` left the network after the block | The network is as it was before the call. |
| An objective of your own that returns NaN | `add()` raises `ValueError`. Return a finite loss. |
| A block that fits some of the objectives | Refused before any signal is added. Before, those that came first had added theirs. |
| An objective that was pickled before | Not readable. Make it again from its settings. |

## Estimation

| Before | Now |
| --- | --- |
| After `CategoricalFilter.smooth()` was refused, the belief was what it had come to | It is the prior again. Call `reset()` and filter up to the step that you want. |
| An observation after an action without chances of its own raised `KeyError` in `smooth()` | It raises `IndexError`. Give `chances` a table for the action, or one under `None` for all others. |
| After an observation that every estimator held impossible, the trust in a `MixtureEstimator` became minus infinity for each | The trust stays as it was, and `correct()` still returns a number that is none. |
| `BeliefPlanner.gamma`, `.caution` and `.curiosity` took any number | One that is not finite raises `ValueError` at once. |
| `ContingentSuccessorPlanner` named the row and the number of values when an imagined observation had another size than the predictor's inputs | The `ValueError` says that imagined observations must match the predictor's inputs. |
| `ContingentSuccessorPlanner` asked for one forecast where two states gave the same rates of the last layer | It may ask for a few more, as it also compares the hidden rates. `distinct_forecasts` counts them, and the plan is the same. Let the outcomes depend on the forecast and the action alone. |
| `ContingentSuccessorPlanner` refused predictors whose layers had changed their sizes since it was made | It plans with them as they are. |
| Any attribute could be put on a `SuccessorAdapter` | Refused, as it would change nothing. A class of your own may have them. |
| `start()`, `step()` and `learn()` of a `PolicyTrainer` or `RolloutLearner` went ahead when the environment of its own `practise()` called them | A `RuntimeError`. `steps` may still be read. |
| A `PolicyTrainer` raised an `OverflowError` for a seed below 0 or of 2**64 and more | A `ValueError`. |
| `BatchActorCritic.save` and `load` raised a `ValueError` where the file could not be written or read | An `OSError`, as everywhere. A damaged file, or one of an agent of another shape, is still a `ValueError`. |
| `SuccessorAdapter.save` and `load` raised a `ValueError` where the file could not be written or read | An `OSError`, as everywhere. A damaged file, or one of another predictor, is still a `ValueError`. |
| A `SuccessorPlanner` read its adapter's own numbers, which your functions could change during the search | It plans with what the adapter had learned when the search began. |
| `SuccessorPredictor(seed=...)` took negative seeds and seeds of 2**64 and more | A `ValueError`. Seeds from 0 to 2**64 - 1 give the weights that they gave. |
| After a first `train_blocks()` of a `SuccessorPredictor` that was refused, its layers had no `velocity` and `second_moment`, nor did a file saved from it, though it learned with them | The layers and the file have them. Train a predictor again that was loaded from such a file, if its first steps matter. |
| `CategoricalFilter.smooth()` called `predict()` and `correct()` of a class of your own | Refused. Put what they do into the tables, or override `smooth()` too. |

## Methods and settings of your own

The library no longer goes through every method of a Python class. Where it would pass
over one that you have overridden, it says so with a `TypeError`.

| Before | Now |
| --- | --- |
| `PlasticityRegulator`, `LearnedPlasticity` and `IntrinsicReward` asked a `progress` with methods of its own | They still ask `progress()`, `error()`, `noise()` and `count()`, which cannot take in errors meanwhile. A `progress` with an `observe()` or `verdict()` of its own is refused: do your own work before `observe()`. |
| `PlasticityRegulator` went by an overridden `verdict()` of its own | Refused. Override `progress()`, `error()` or `count()` of its record, or work out the share yourself. |
| A bandit overrode `_score()` | Refused when the class is made. Override `choose()`. `best()` refuses an overridden `mean()`: override it too. |
| `HorizonChooser(bandit=...)` asked a bandit with a `choose()` or `learn()` of its own | Refused, as it copies what the bandit knows. Use a `Tuner`, which asks your bandit, and `set_critic_mix()`. |
| `HorizonChooser.tuner` and `LearnedPlasticity.tuner` | Gone, and they cannot be set. Use a `Tuner` for a bandit of your own. |
| `Controls.trial()` copied a `Protection` of a class of your own | It still does, with your attributes, and what the library keeps of it is apart from the original. |
| `Controls.changes` was a list that you could change | It is a tuple of what the library recorded. Copy it into a list of your own to change it. |
| `Controls.adopt` left the learning rates of layers that it took over out of `changes` | They are in it, like every other control that differed. |
| `Controls.set(protection=...)` rounded the strength to FP32 | It is kept as given, so a step may differ in its last digits. Give a strength that FP32 holds exactly, such as 0.5, for the same steps as before. |
| `Controls` took a `learning_rate` below zero, or one too large for FP32 | Refused with a `ValueError`, as `set` does. |
| `Controls` of a network on a GPU could be made, though they could not take a step | Refused with a `ValueError`. Make them for the network on the CPU, or set the learning rate that you give to `learn()` yourself. |
| Any attribute could be put on `Controls` | Only `trainer`, `protection` and `latest_change` can be set. A class of your own may have more. |
| `BeliefPlanner.plan()` went by an overridden `scores()` | Refused. Give the planner a `score(imagined)`. |
| `GoalController` asked `propose()` and `predict()` of the encoder | It asks `propose()` and `predict()` where you override them, or `rows()` of the encoder's models, and else runs their networks itself. It never asked `infer()`: an encoder that overrides only that is refused. |
| `QuantileCritic.learn()` went through methods put on `critic.trainer`, and `ActorCritic.critic_values()` through an overridden `decision_features()` | Refused. |
| `estimate.no_such_name = 1` made an attribute that nothing read | The classes whose state the library keeps refuse an attribute that they do not have. A class of your own under them takes any. |
| `curious.weights["novelty"] = 0.0` | Refused. Write `curious.weigh(novelty=0.0)`. `latest` and `totals` are copies too, which refuse to be written. |
| `OutcomeSuccessor` called an overridden `train_blocks()` or `keep_replay()` of its predictor, and `teach()` an overridden `run()` or `reset_state()` of the network | Refused. Override the `OutcomeSuccessor`'s, or do your own work around `teach()`. |
| A `WorldModel` with a negative `weight_decay` was made, and refused its first lesson | Refused when it is made. |
| `WorldModel.network` and `.timed` could be assigned | They can only be read. Load weights with `model.network.load_state_dict(...)`. `floor` and `withhold` can still be changed, and are checked. |
| Setting `damping`, `decay`, `step_bound`, `damping_floor` or `invert_every` of a network's curvature, or writing its `left` and `right`, changed the steps that followed | Refused: what is shown is a copy. A network keeps what its first `train_blocks()` with a curvature was given; `network.copy()` starts another curvature, with the settings of its own first call. |
| A successor predictor whose optimizer was momentum, in Elisa, in C or from a file, learned on the processor as if by plain descent. So did a network that `elisa_learn_credit_teach` taught by carrying effects forward. | They learn with their momentum. Say `Descent.Plain`, or a momentum of 0, to go on as before. |
| The `accepted` and `rejected` steps of block learning | `judged` has both numbers. |
| `QuantileCritic.choose(explore=...)` took any number, and a `knee` of 0 or less was only refused by the first `learn()` | `explore` must be a probability, and `QuantileCritic(...)` refuses such a `knee` at once. |
| A `QuantileCritic` also learned from what `critic.trainer.backward()` had asked and no `step()` had taken yet | That stays for the trainer's next `step()`. |
| `ActorCritic.practise()` refused a network whose layers were all linear and had no parts of their own | It runs it, as `select_action()` and `report_reward()` always did. |
| `ActorCritic` with a `hidden_learning_rate` and several environments: an `eta_scale` set on one of the network's taught layers after the agent was made counted only for rewards in the first environment, and the others went on at the scale from before | **Results change.** The environments share these layers' weights, so the scale holds for rewards in all of them. Nothing changes with one environment, without a `hidden_learning_rate`, or where the scale was set before the agent was made and stays. |
| `ActorCritic.keep_activity()` and `learn_from()` refused a network with a time constant shorter than `dt` | They run no step, so they take it. Whatever does run one still refuses it. |
| A policy that diverged on a reward left the network's steps uncounted, though it had run | They count. |
| `teach(..., method="dynamics")`, and `elisa_learn_credit_teach` with that way, counted every step of the block twice in the network's number of steps | Each counts once. What the network learns stays the same, unless an Elisa program lets it estimate its feedback with noise, whose draws go by that number. |
| `SignalTrainer.step()` refused a network with a time constant shorter than `dt` | It moves the weights, as it runs no step. `forward()`, `backward()` and `fit()` still refuse it. |
| A `SignalTrainer` with `credit="traces"` said that sizes did not match where a layer had time constants of its own | It says that credit by traces needs layers without them. |
| `RowTrainer.fit()` raised `OverflowError` for a `seed` below 0 or of more than 64 bits | It raises `ValueError`. |
| `elisa_learn_credit_practise_blocks` and `elisa_learn_credit_practise_loop` refused a network whose layers had time constants of their own below 1 | They take any that are at least the block's `dt`. |
| `GLEPopulation.train()` and `fit()` on the CPU took the first network's count of steps for every network, so one that had trained apart got the wrong Adam corrections and lost its own count | Each network goes by its own counts and learns as it would alone, and checkpoints keep them. The results change only where the counts differ. |
| `GLEPopulation` on a GPU did the same, and gave every network that count in its checkpoint | Each network goes by its own counts there as well, in blocks and fits too, and its checkpoint has them. A GPU's library that was built before this says to build it again where the counts differ. |
| `GLEPopulation.fit()` on the CPU took networks that share a layer, and kept only the last one's changes to it | It refuses them, as `train()` does. Give the population copies. |
| `fit(resume=...)` with plain descent refused layers of which only some kept velocities | It takes them, and they come out as from the same fit without `resume`. Afterwards all of them have velocities, at zero where nothing was learned. |
| Plain descent of a network that kept velocities, from momentum before or as one of a population, wrote its latest gradient into them, and momentum after it went on from that | It leaves them as they are, on every device. Momentum goes on from its own last step. The weights after plain steps are the same, but where a GPU has a matrix library their last digit can differ. To start momentum from zero, write `layer.velocity[:] = array("f", bytes(4 * len(layer.velocity)))`. |
| A network that went on by another kind of descent took the averages of the one before for its own. After momentum, Adam divided old velocities by squares that were still zero: the loss of one small linear network went from 0.37 to 27,719 in `train()` and to 10^31 in `fit()` | It starts with empty averages, and Adam with its step count at zero, on the CPU and on GPUs, for `MultilayerGLE`, populations, trainers on signals and rows, predictors and mixtures alike. The results change only where a network switches between momentum and Adam, or goes back to Adam after another descent. A network with Adam steps is taken to have Adam's averages, also from an old file. |
| On CUDA, a chunk or lesson that began right after its frames were put on the GPU could read what lay there before, where they took more than 64 KiB | Keeping frames there, and copying a network there, returns once the numbers have arrived. What such a program learned may come out differently now. |
| An `ExpertNetwork` made of networks that had trained by Adam forgot how many steps the experts had taken, and corrected their averages as if they were new | They go on from their own counts, as the router did already. |
| Two networks on the CPU made of the same layers, as `MultilayerGLE(network.layers)`, shared what the layers hold but each counted its own steps, and Adam's | They are one network with one count. Adam and the noise of Phaseless Alignment Learning go on from it whichever of them trains. For counts of its own, use `network.copy()`. |
| `MultilayerGLE` on the CPU took layers of a subclass of `DenseGLE`, though training in the library ran none of the subclass's methods | It raises `TypeError`. Give a `DenseGLE` its activation, time constants and other parts, or subclass `MultilayerGLE`, whose `run` and `train` you can override. |
| `SpecialisingExperts` drew its first copy of an expert from `seed + 1` and each later one from the next number, so runs with neighbouring seeds drew some copies alike | A copy is drawn from the seed and the number of the lesson, mixed so that small seeds share none, as in Elisa and C. The same seed gives other copies than before, also where a pickle goes on. |
| An expert or router that ran or trained by itself, outside its mixture's calls, went on in the mixture's memory | It goes on in memory of its own, and the mixture takes what it learned in at its next call. The weights of its layers, asked for anew, are always current. A view of them taken before shows the new values only after that call. |
| The environment variable `ELISA_GPU_PROFILE=1` had every `train()` and `run()` on a GPU time its phases, and took fits away from the library | It has no effect. Pass `timed=True` to `run()`, `train()` or `fit()`, which the library then takes as well, and read `device_metrics["phase_seconds"]`. For a fit these are the times of all passes together. The CPU refuses the setting. In Elisa it is `Pace.Timed` for a chunk and `timed` in a `FitPlan`, in C `timed` in an `ElisaLearnDeviceChunk` and `elisa_learn_device_network_fit_timed`. |
| `device_metrics["seconds"]` was that of the last chunk or fit | It is that of the last call that kept the device, blocks and predictions included, and populations have `phase_seconds` too. |
| Plain blocks after loading a checkpoint with a curvature were refused on a GPU | They train, and the curvature goes on with the next step along it. |
| A network on a GPU that first took momentum, or Adam after momentum, began its learning in blocks anew: the boundary's gains, the curvature and its damping | Room for more never forgets what is there. To begin anew, train a copy that is made from the network's `state_dict()`. |
| What `SignalTrainer.forward()` or `RowTrainer.rows()` had returned changed with the next block, of whatever size | It changes with the next block of the same size and gates. A block of another size has memory of its own, and what you hold of an earlier one stays as it was. |
| A `SignalTrainer` with `credit="traces"` ran a network whose layers have time constants of their own, and refused only to learn from it | `forward()` refuses it already. |
| Assigning an attribute that a `SignalTrainer` does not have was ignored | `AttributeError`, unless the class is your own. |
| `RowTrainer.rows_native()` and `fit_native()` handed a native loop the layers' buffers as dictionaries | Removed. Write the loop with `SignalTrainers` in Elisa and give it `*network.memory()`; see [signals](signals.md). A rate that you pass on stays a 64-bit number there. `fit_native()` rounded `eta` to 32 bits first, so what is learned can differ in the last digits. |
| `TwoLayerGLE` had two layers of its own, and passed over an activation or time constants that one was given | Its layers are those of its `network`, and `advance()` refuses such layers. |
| After `PredictiveEncoder.learn()`, `encoder.encoder.rates()` and the models' `signals` showed the lesson | The library teaches all the networks in one call. Call `encode()` for the codes, which are then those after the lesson. |
| `PredictiveEncoder.learn()` and `GoalPolicy.practise()` called `rows()`, `backward()` and `step()` of trainers of your own | Refused. Do your own work before or after the lesson. |
| An objective that raised inside `PredictiveEncoder.learn()` left gradients behind, which the next lesson added to its own | No weight has moved, and nothing is left behind. |
| `GoalPolicy.practise()` took a vector with a missing number for one with a zero there | Such an action teaches nothing, as in a `PredictiveEncoder`. |
| `GLEPopulation(networks)` trained your own networks in place on the CPU, and copies of them on a GPU | It takes them over, on every device. Using one afterwards raises `RuntimeError`, which names the population. `population.network(n)` gives a copy of one as it is now; pass `network.copy()` to keep one as it was. A view that you took of such a network's weights before stays readable and no longer follows. |
| `GLEPopulation` on the CPU took networks whose layers had different activations or parts, such as time constants of their own | It refuses them, and says which layer of which network differs. Train them one by one, or in Elisa with `DenseNetworks::run_together`. Learning-rate scales may still differ there. |
| `GLEPopulation([network, network])` on the CPU could be made, but not trained | It is refused when it is made. |
| In a population on the CPU only the networks that had learned by momentum or Adam had `velocity` and `second_moment`, in `state_dicts()` and in files | All have them once one has, at zero where nothing was learned, as on a GPU. Each learns on as it would alone. |
| `GLEPopulation.predict()` without frames raised a `TypeError` on the CPU | It raises `ValueError`, as on a GPU. |

## Several processes

These changes are in [Elisa Distributed](https://github.com/torarinvik/elisa-distributed).

| Before | Now |
| --- | --- |
| `DistributedPopulation` needed no library but the transport | It needs the one that `make population` builds, and raises an `ImportError` without it. The other processes then get a `GroupError`. |
| `DistributedPopulation.fit()` called a `train`, `evaluate` or other method of your own | It raises a `TypeError` that names the method. Pass `callback` or `score`, or call `train()` in a loop of your own. |
| When one process failed in `train`, `evaluate`, `train_blocks`, `train_sequences` or a `score` of a population, or in `DataParallelNetwork.evaluate()`, the others waited until their timeout | They raise a `GroupError` at once, and the group can go on. |
| `ProcessGroup.from_environment()` took an empty variable for a value, and numbers with signs, spaces or underscores | An empty variable counts as unset, and a number has digits only. The error names the variable but not its value. |
| `MASTER_PORT` outside 1 to 65535 failed while connecting | It is refused at once. |
| `SharedNetworks::on_processor` in Elisa took a `BlockLearner`, whose arrays the program kept | It takes a `HostLearning` and the network. `HostLearnings::fresh` begins one, and `HostLearnings::from` makes one of a `BlockLearner`. A `SharedNetwork` keeps both by itself. |
| On one machine the sockets lay in the folder that Python's `tempfile` chose | Only `TMPDIR` moves them, for every program alike. |
| The launcher said of a killed process that it `exited with status 137` | It says `was ended by signal 9`. The launcher's own status stays 137. |
