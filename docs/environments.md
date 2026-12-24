# Take many turns in one call

Learning to act goes back and forth: an action, what it led to, the next
action. On a small network each step costs more in Python than in the
network. Where the environment can answer without Python, `practise()` takes
thousands of turns in one call, and ends exactly where the same turns do when
you take them one by one.

| Learner | One turn at a time | Many turns |
| --- | --- | --- |
| [`BatchActorCritic`](delayed_rewards.md#step-many-environments-in-one-call) | `start()`, `step()` | `practise(environment, turns)` |
| [`ActorCritic`](delayed_rewards.md) | `select_action()`, `report_reward()` | `practise(environment, turns)` |
| [`PolicyTrainer`](rollouts.md), `RolloutLearner` | `start()`, `step()`, `learn()` | `practise(environment, rollouts, steps=, eta=)` |

The first two return the rewards, a row for each turn and a column for each
environment, and the others each rollout's report. You can go back to single
turns afterwards, or call `practise()` again: a learner carries on from where it
is. Python can act on Ctrl-C about every tenth of a second.

## From a recording

Often you know what every action would have earned: past cases with their right
answers, prices, or a table worked out beforehand.

```python
from array import array
from elisa_learn import BatchActorCritic, MultilayerGLE, RecordedEnvironment

# Two lights take turns, in 16 environments, and pressing the button below the lit one pays 1.
lit = [(turn + place) % 2 for turn in range(4) for place in range(16)]
seen = array("f", (float(light == side) for light in lit for side in range(2)))
payoffs = [float(light == button) for light in lit for button in range(2)]
recording = RecordedEnvironment(seen, payoffs, ended=[True] * len(lit), turns=4, environments=16)

agent = BatchActorCritic(MultilayerGLE.from_widths(1, (2, 8, 1), seed=0), 2, 16, dt=0.1, tau_m=0.1, tau_r=0.1,
                         actor_learning_rate=0.05, critic_learning_rate=0.01)
rewards = agent.practise(recording, 2000)
print(sum(rewards.tolist()[-1]) / 16)     # close to 1
```

`payoffs` has a number for each action, environment and turn. The frames are
shown in order, whatever is done, and begin anew after the last one.

## From a simulator

`NativeEnvironment(answer, context)` takes a function of a library that you have
loaded with `ctypes`, or its address:

```c
#include "elisa_learn_policies.h"

/* Every environment counts up and down, and is paid for staying near zero. */
int32_t answer(void *context, ElisaLearnTurn *turn) {
    int *places = context;
    for (uint64_t each = 0; each < turn->environments; each++) {
        if (turn->number) {                              /* 0 asks what there is to see before any action */
            places[each] += turn->actions[each] ? 1 : -1;
            turn->rewards[each] = -places[each] * places[each];
            turn->ended[each] = places[each] * places[each] > 100;
            if (turn->ended[each]) places[each] = 0;
        }
        turn->observations[each * turn->inputs] = places[each];
    }
    return 0;
}
```

One call answers for all environments. Rewards start at 0, no episode ends
unless you say so, and `elapsed` is 1 where an action does not take longer.
Where an episode ended, show the first observation of the next one. `number` counts
the turns of this call from 1, and is 0 where there are no actions yet. Anything but
0 ends `practise()`, which then returns the turns before. With several
[critics](delayed_rewards.md#look-ahead-by-several-distances) an environment has
a reward for each, side by side.

`PythonEnvironment(answer)` calls a Python function with the same turn. That
helps to try an environment out, but Python then runs in every turn.

## From Elisa

A program answers the turns with a handler of its own. It is given views of the
actions and of the room for what they lead to, keeps what it needs, and the
compiler builds it into the learner's loop:

```elisa
include "src/reward/policy_learner.elisa"

# Every environment counts up and down, and is paid for staying near zero.
handler static Counting(places: mutable view[i64]) for EnvironmentTurns:
    def answered(number: usize, room: Environments::Room) -> bool:
        if number > 0:                                   # 0 asks what there is to see before any action
            for each, action in room.actions.enumerate() |places|:
                places[each] <- places[each] + (1 if action != 0 else -1)
                room.rewards[each] <- 0.0 - (places[each] * places[each]).f64()
                room.ended[each] <- 1 if places[each] * places[each] > 100 else 0
                places[each] <- 0 if room.ended[each] != 0 else places[each]
        room.observations[:] <- [place.f32() for place in places]
        true

can EnvironmentTurns with Counting(places[:]):
    whole = try PolicyLearners::practise_by(policy, threads, chosen[:], gained[:], turns[:])
```

`Actors::practise_by`, `RolloutLearners::practise_by` and, on a GPU,
`DeviceNetworks::practised_rollouts_by` ask the same effect. `FromRecording`
answers from an `EnvironmentRecording`, whose arrays are views, and a position that
you keep, so that the next call goes on where the last one ended. To end a call for another reason than the
environment's, answer `Cancellation`, which is asked before every turn.

The compiler does not yet build a program that includes
`src/reward/rollout_learner.elisa` and answers `EnvironmentTurns` itself, whichever
learner it practises. Until it does, use policies and actors without that file, and
give rollouts an `ElisaLearnEnvironment`, as in C.

## From C

`elisa_learn_policy_practise`, `elisa_learn_actor_practise` and
`elisa_learn_rollout_practise` do the same for the
[library's own learners](library.md#policies-from-c), and
`elisa_learn_rollout_practise_device` runs the network on a GPU. They take an
`ElisaLearnEnvironment`, which holds the function and its context, or which
`elisa_learn_recording_begin` fills in for a recording, and a flag that ends the
call from another thread. `elisa_learn_environment_heard` lets a function of yours
end the call from the same thread: it is asked before every turn, or as seldom as
its `pause` says. Python has that ask every tenth of a second whether Ctrl-C was
pressed. The consumers in [`tests/interface`](../tests/interface) use all of them.
The functions without `_by` in Elisa take an `ElisaLearnEnvironment` too.

## What it saves

Processor time and Python's share of it, on an Apple M5 with one thread and a
recording of 4 inputs and 3 actions:

| Learner | One call for each turn | 100 turns in a call | 10,000 turns |
| --- | --- | --- | --- |
| `BatchActorCritic`, 1 environment, 8 hidden neurons | 5.1 µs | 1.2 µs, 15% | 1.0 µs, 1.2% |
| `BatchActorCritic`, 64 environments, 32 neurons | 46 µs | 42 µs, 2.2% | 40 µs, 0.5% |
| `ActorCritic`, 8 neurons | 9.9 µs | 1.1 µs, 14% | 0.8 µs, 1.2% |
| `ActorCritic`, 256 neurons | 18 µs | 9.3 µs, 5.2% | 8.7 µs, 0.2% |

A `PolicyTrainer` with 8 environments, 16 neurons and rollouts of 16 steps takes
8.3 µs a step by hand. In a call of its own a rollout takes 2.7 µs a step, 23% of
it in Python, and 50 rollouts in one call take 2.0 µs, 6%. With 64 environments
and 64 neurons Python's share of those is 4% and 0.5%.
