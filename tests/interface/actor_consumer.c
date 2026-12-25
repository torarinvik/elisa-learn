/* Learns to act in one environment at a time, stops between an action and its reward and carries on, through the headers alone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_mixtures.h"
#include "elisa_learn_networks.h"
#include "elisa_learn_policies.h"

enum { ROOMS = 3, INPUTS = 3, HIDDEN = 8, ACTIONS = 3, CRITICS = 2, LAYERS = 2, WAIT = 3, EPISODES = 900, TURNS = 600 };
enum { SHAPE = 1, NONFINITE = 2, CANCELLED = 5, STORAGE = 6, FORMAT = 7, SETTING = 11, UNSTARTED = 30, EARLY = 33, RUNNING = 56 };
enum { ON = 0, ENDED = 1, BROKEN_OFF = 2 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

typedef struct {
    uint64_t *network, *counts;
    float *weights, *cells;
    double *values;
    size_t network_length, size, length, cell_count, value_count;
} Agent;

/* What the library's functions take for the networks and for the actor. */
#define NETWORKS(agent) (agent).network, (agent).network_length, (agent).weights, (agent).size
#define ACTOR(agent) (agent).counts, (agent).length, (agent).cells, (agent).cell_count, (agent).values, (agent).value_count

static const ElisaLearnPolicyRule rule = {.dt = 0.125, .tau_m = 0.125, .tau_r = 0.125, .actor_rate = 0.1, .actor_decay = 0.9,
                                          .hidden_rate = 0.02, .hidden_decay = 0.9, .hidden_limit = 0.5};
static const double critics[4 * CRITICS] = {0.95, 0.9, 0.05, 1.0, 0.5, 0.0, 0.05, 0.0};
static const uint32_t menu[ACTIONS] = {0, 1, 2};

static void *zeros(size_t count, size_t size) {
    void *room = calloc(count ? count : 1, size);
    REQUIRE(room != NULL);
    return room;
}

/* Three environments, each with a network of its own, which share the hidden layer that rewards teach. */
static Agent begun(void) {
    const uint64_t widths[LAYERS + 1] = {INPUTS, HIDDEN, 1}, activations[LAYERS] = {1, 0}, extras[LAYERS] = {0, 0};
    ElisaLearnActorPlan plan = {.environments = ROOMS, .actions = ACTIONS, .critics = CRITICS, .layer = 1, .taught = 1};
    uint64_t cells, values;
    Agent agent = {0};
    agent.network_length = (size_t)elisa_learn_network_counts(LAYERS);
    agent.network = zeros(agent.network_length, sizeof *agent.network);
    REQUIRE(elisa_learn_network_describe(agent.network, agent.network_length, 1, widths, LAYERS + 1, activations, LAYERS, extras,
                                         LAYERS, 0) == 0);
    agent.size = ROOMS * (size_t)elisa_learn_network_cells(agent.network, agent.network_length);
    agent.weights = zeros(agent.size, sizeof *agent.weights);
    REQUIRE(elisa_learn_network_begin(NETWORKS(agent), 7) == 0);

    agent.length = (size_t)elisa_learn_actor_counts(ROOMS);
    agent.counts = zeros(agent.length, sizeof *agent.counts);
    /* The last layer cannot be the one the critics read. */
    REQUIRE(elisa_learn_actor_describe(agent.counts, agent.length, agent.network, agent.network_length, &plan) == SETTING);
    plan.layer = 0;
    REQUIRE(elisa_learn_actor_describe(agent.counts, agent.length, agent.network, agent.network_length, &plan) == 0);
    REQUIRE(elisa_learn_actor_sizes(agent.counts, agent.length, &cells, 1, &values, 1) == 0);
    agent.cell_count = (size_t)cells;
    agent.value_count = (size_t)values;
    agent.cells = zeros(agent.cell_count, sizeof *agent.cells);
    agent.values = zeros(agent.value_count, sizeof *agent.values);
    ElisaLearnPolicyRule wrong = rule;
    wrong.actor_decay = 1.5;
    REQUIRE(elisa_learn_actor_begin(NETWORKS(agent), ACTOR(agent), &wrong, critics, 4 * CRITICS, 1) == SETTING);
    REQUIRE(elisa_learn_actor_begin(NETWORKS(agent), ACTOR(agent), (ElisaLearnPolicyRule *)&rule, critics, 4 * CRITICS, 1) == 0);
    /* Every environment starts with the first one's network. */
    REQUIRE(memcmp(agent.weights, agent.weights + agent.size / ROOMS, INPUTS * HIDDEN * sizeof(float)) == 0);
    return agent;
}

static void released(Agent *agent) {
    free(agent->network);
    free(agent->weights);
    free(agent->counts);
    free(agent->cells);
    free(agent->values);
}

static int choose(Agent *agent, uint64_t room, const float *seen, const uint32_t *offered, size_t count, uint32_t *action) {
    return elisa_learn_actor_choose(NETWORKS(*agent), ACTOR(*agent), room, seen, seen ? INPUTS : 0, offered, count, NULL, 0, 0,
                                    action, 1);
}

static int paid(Agent *agent, uint64_t room, double reward, uint32_t ending, const float *seen) {
    const double rewards[CRITICS] = {reward, reward};
    double delta;
    return elisa_learn_actor_reward(NETWORKS(*agent), ACTOR(*agent), room, rewards, CRITICS, 1.0, ending, seen, seen ? INPUTS : 0,
                                    0, &delta, 1);
}

/* A light says which action pays, some steps after it was chosen. Answers whether that action was taken. */
static int episode(Agent *agent, uint64_t room, uint32_t light) {
    const float dark[INPUTS] = {0};
    float seen[INPUTS] = {0};
    uint32_t action, waits;
    seen[light] = 1;
    REQUIRE(choose(agent, room, seen, menu, ACTIONS, &action) == 0 && action < ACTIONS);
    for (int step = 0; step < WAIT; step++) {
        REQUIRE(paid(agent, room, 0, ON, dark) == 0);
        /* While it waits there is but one thing to do. */
        REQUIRE(choose(agent, room, NULL, menu, 1, &waits) == 0 && waits == 0);
    }
    REQUIRE(paid(agent, room, action == light ? 1 : -1, ENDED, NULL) == 0);
    return action == light;
}

static uint32_t light_of(int turn) { return (uint32_t)(turn * 7 + turn / 5) % ACTIONS; }

static Agent resumed(const Agent *agent, const char *path) {
    uint64_t lengths[3];
    Agent again = *agent;
    REQUIRE(elisa_learn_actor_saved(path, lengths, 3) == 0);
    REQUIRE(lengths[0] == agent->length && lengths[1] == agent->cell_count && lengths[2] == agent->value_count);
    again.network = zeros(agent->network_length, sizeof *again.network);
    again.weights = zeros(agent->size, sizeof *again.weights);
    memcpy(again.network, agent->network, agent->network_length * sizeof *again.network);
    memcpy(again.weights, agent->weights, agent->size * sizeof *again.weights);
    again.counts = zeros(agent->length, sizeof *again.counts);
    again.cells = zeros(agent->cell_count, sizeof *again.cells);
    again.values = zeros(agent->value_count, sizeof *again.values);
    REQUIRE(elisa_learn_actor_load(ACTOR(again), path) == 0);
    return again;
}

static int same(const Agent *first, const Agent *second) {
    return memcmp(first->weights, second->weights, first->size * sizeof *first->weights) == 0 &&
           memcmp(first->counts, second->counts, first->length * sizeof *first->counts) == 0 &&
           memcmp(first->cells, second->cells, first->cell_count * sizeof *first->cells) == 0 &&
           memcmp(first->values, second->values, first->value_count * sizeof *first->values) == 0;
}

/* An actor that the library owns, in the place of these arrays. */
static uint64_t handed_over(Agent *agent, uint64_t owned) {
    uint64_t places[6];
    if (owned == 0) REQUIRE(elisa_learn_agent_open(ACTOR(*agent), &owned, 1) == 0 && owned != 0);
    REQUIRE(elisa_learn_agent_lend(owned, places, 5) == SHAPE);
    REQUIRE(elisa_learn_agent_lend(owned, places, 6) == 0);
    REQUIRE(places[1] == agent->length && places[3] == agent->cell_count && places[5] == agent->value_count);
    agent->counts = (uint64_t *)(uintptr_t)places[0];
    agent->cells = (float *)(uintptr_t)places[2];
    agent->values = (double *)(uintptr_t)places[4];
    return owned;
}

/* An actor that the library makes has what one has that begins in the program's own arrays. */
static void made(void) {
    Agent agent = begun(), other = agent;
    ElisaLearnActorPlan plan = {.environments = ROOMS, .actions = ACTIONS, .critics = CRITICS, .layer = 0, .taught = 1};
    ElisaLearnPolicyRule wrong = rule;
    uint64_t number = 0;
#define BEGIN(rule) elisa_learn_agent_begin(agent.network, agent.network_length, &plan, rule, critics, 4 * CRITICS, 1, &number, 1)
    wrong.actor_decay = 1.5;
    REQUIRE(BEGIN(&wrong) == SETTING);
    plan.layer = 1;
    REQUIRE(BEGIN((ElisaLearnPolicyRule *)&rule) == SETTING && number == 0);
    plan.layer = 0;
    REQUIRE(BEGIN((ElisaLearnPolicyRule *)&rule) == 0);
#undef BEGIN
    handed_over(&other, number);
    REQUIRE(same(&agent, &other) && agent.values != other.values);
    REQUIRE(elisa_learn_agent_close(number) == 0);
    released(&agent);
}

/* One that the library owns, and one that it loads, go on as the caller's own does. */
static void owned(const Agent *agent, const char *path) {
    Agent first = resumed(agent, path), kept = resumed(agent, path), loaded = resumed(agent, path);
    Agent spare_kept = kept, spare_loaded = loaded;
    uint64_t numbers[2] = {0};
    numbers[0] = handed_over(&kept, 0);
    REQUIRE(same(&first, &kept) && kept.values != spare_kept.values);
    for (int turn = 0; turn < 20; turn++) REQUIRE(episode(&first, 1, light_of(turn)) == episode(&kept, 1, light_of(turn)));
    REQUIRE(same(&first, &kept) && !same(&kept, &loaded));
    /* The slowest traces are the policy's and the first critic's. */
    REQUIRE(elisa_learn_agent_fading(numbers[0]) == 0.95 * 0.9 && elisa_learn_agent_fading(0) < 0);

    REQUIRE(elisa_learn_agent_save(numbers[0], path) == 0 && elisa_learn_agent_load(path, &numbers[1], 1) == 0);
    handed_over(&loaded, numbers[1]);
    memcpy(loaded.network, kept.network, kept.network_length * sizeof *kept.network);
    memcpy(loaded.weights, kept.weights, kept.size * sizeof *kept.weights);
    for (int turn = 0; turn < 20; turn++) REQUIRE(episode(&loaded, 0, light_of(turn)) == episode(&kept, 0, light_of(turn)));
    REQUIRE(same(&loaded, &kept));

    /* No actor has a decay over 1, and a file that is cut short is none. */
    const double decay = first.values[4];
    uint64_t none = 0;
    first.values[4] = 1.5;
    REQUIRE(elisa_learn_agent_open(ACTOR(first), &none, 1) == SETTING && none == 0);
    first.values[4] = decay;
    first.value_count -= 1;
    REQUIRE(elisa_learn_agent_open(ACTOR(first), &none, 1) == SHAPE && none == 0);
    first.value_count += 1;
    REQUIRE(elisa_learn_agent_load("build/no_such_actor", &none, 1) == STORAGE && none == 0);
    REQUIRE(elisa_learn_agent_save(0, path) == SHAPE && elisa_learn_agent_lend(0, numbers, 2) == SHAPE);
    REQUIRE(elisa_learn_agent_close(numbers[0]) == 0 && elisa_learn_agent_close(numbers[1]) == 0 && elisa_learn_agent_close(0) == 0);
    released(&first);
    released(&spare_kept);
    released(&spare_loaded);
}

/* A caller that runs its network itself, with two features for each of two actions that it works out too. */
static void shown(void) {
    const uint64_t widths[LAYERS + 1] = {1, 2, 1}, kinds[LAYERS] = {0, 0};
    const ElisaLearnActorPlan plan = {.environments = 1, .actions = 2, .critics = 1, .layer = 0, .features = 2};
    const double rates[2] = {0.5, -0.5}, features[4] = {1, 0, 0, 1}, critic[4] = {0.9, 0, 0.1, 1}, reward = 1;
    uint64_t network[5 + 3 * LAYERS + 1], counts[12], cells, sizes, place[2];
    uint32_t action = 9;
    double delta = 0, chances[2];
    REQUIRE(elisa_learn_network_describe(network, 12, 1, widths, LAYERS + 1, kinds, LAYERS, kinds, LAYERS, 0) == 0);
    REQUIRE(elisa_learn_actor_counts(1) == 12);
    REQUIRE(elisa_learn_actor_describe(counts, 12, network, 12, (ElisaLearnActorPlan *)&plan) == 0);
    REQUIRE(elisa_learn_actor_sizes(counts, 12, &cells, 1, &sizes, 1) == 0 && cells == 0);
    double *values = zeros((size_t)sizes, sizeof *values);
    float *weights = zeros((size_t)elisa_learn_network_cells(network, 12), sizeof *weights);
    REQUIRE(elisa_learn_actor_begin(network, 12, weights, (size_t)elisa_learn_network_cells(network, 12), counts, 12, NULL, 0, values,
                                    (size_t)sizes, &(ElisaLearnPolicyRule){.dt = 1, .tau_m = 1, .tau_r = 1, .actor_rate = 1}, critic,
                                    4, 0) == 0);
#define OWN counts, 12, NULL, 0, values, (size_t)sizes
    for (int turn = 0; turn < 30; turn++) {
        REQUIRE(elisa_learn_actor_show(OWN, 0, rates, 2, NULL, 0) == 0);
        REQUIRE(elisa_learn_actor_choose(NULL, 0, NULL, 0, OWN, 0, NULL, 0, menu, 2, features, 4, 0, &action, 1) == 0);
        const double gained = action == 1 ? reward : -reward;
        REQUIRE(elisa_learn_actor_reward_shown(OWN, 0, &gained, 1, 1, ENDED, NULL, 0, NULL, 0, &delta, 1) == 0);
    }
    REQUIRE(elisa_learn_actor_weigh(OWN, rates, 2, menu, 2, features, 4, chances, 2) == 0);
    REQUIRE(chances[1] > 0.9 && fabs(chances[0] + chances[1] - 1) < 1e-12);
    REQUIRE(elisa_learn_actor_place(counts, 12, 7, place, 2) == 0 && place[1] == 2 && values[place[0] + 1] > values[place[0]]);
    REQUIRE(elisa_learn_actor_place(counts, 12, 17, place, 2) == SHAPE);
#undef OWN
    free(values);
    free(weights);
}

/* A light in every environment that pays the action it names, in episodes of two turns, of which only the first shows it. */
static int32_t lit(void *context, ElisaLearnTurn *turn) {
    int *taken = context;
    for (uint64_t room = 0; room < ROOMS; room++) {
        if (turn->number) {
            const int right = turn->actions[room] == light_of(*taken / 2 + (int)room);
            for (int critic = 0; critic < CRITICS; critic++)
                turn->rewards[room * CRITICS + critic] = *taken % 2 ? 0 : right ? 1 : -1;
            turn->ended[room] = *taken % 2;
        }
        memset(turn->observations + room * INPUTS, 0, INPUTS * sizeof *turn->observations);
        const int next = *taken + (turn->number != 0);
        if (next % 2 == 0) turn->observations[room * INPUTS + light_of(next / 2 + (int)room)] = 1;
    }
    *taken += turn->number != 0;
    return 0;
}

/* Many turns in one call end where the same turns do that are taken one by one. */
static void practised(void) {
    static double gained[TURNS * ROOMS];
    Agent agent = begun(), other = begun();
    int taken = 0, by_hand = 0;
    ElisaLearnEnvironment environment = {.context = &taken, .answer = lit};
    uint32_t cancelled = 1, actions[ROOMS], ended[ROOMS];
    uint64_t turns = 9;
    float seen[ROOMS * INPUTS];
    double rewards[ROOMS * CRITICS], elapsed[ROOMS], paid_last = 0;
#define PRACTISE(count, flag) \
    elisa_learn_actor_practise(NETWORKS(agent), ACTOR(agent), &environment, 0, gained, (count) * ROOMS, &turns, 1, flag)
    REQUIRE(PRACTISE(TURNS, &cancelled) == CANCELLED && turns == 0);
    REQUIRE(PRACTISE(101, NULL) == 0 && turns == 101 && taken == 101);
    REQUIRE(PRACTISE(TURNS - 101, NULL) == 0 && turns == TURNS - 101);
    for (int place = 0; place < 40 * ROOMS; place++) paid_last += gained[(TURNS - 101 - 40) * ROOMS + place];
    REQUIRE(paid_last > 17 * ROOMS);

    ElisaLearnTurn turn = {.environments = ROOMS, .inputs = INPUTS, .critics = CRITICS, .actions = actions, .rewards = rewards,
                           .elapsed = elapsed, .ended = ended, .observations = seen};
    REQUIRE(lit(&by_hand, &turn) == 0);
    for (int room = 0; room < ROOMS; room++) ended[room] = 1;
    for (turn.number = 1; turn.number <= TURNS; turn.number++) {
        for (int room = 0; room < ROOMS; room++)
            REQUIRE(choose(&other, (uint64_t)room, ended[room] ? seen + room * INPUTS : NULL, menu, ACTIONS, actions + room) == 0);
        REQUIRE(lit(&by_hand, &turn) == 0);
        for (int room = 0; room < ROOMS; room++)
            REQUIRE(paid(&other, (uint64_t)room, rewards[room * CRITICS], ended[room], ended[room] ? NULL : seen + room * INPUTS) == 0);
    }
    REQUIRE(same(&agent, &other) && memcmp(agent.network, other.network, agent.network_length * sizeof *agent.network) == 0);
    REQUIRE(elisa_learn_actor_practise(NETWORKS(agent), ACTOR(agent), &environment, 0, gained, ROOMS + 1, &turns, 1, NULL) == SHAPE);
#undef PRACTISE
    released(&agent);
    released(&other);
}

/* An actor and its networks by their numbers do what the same ones do where they lie in the caller's arrays. */
static void numbered(void) {
    static double gained[2][50 * ROOMS];
    Agent other = begun();
    const size_t size = other.size / ROOMS;
    const double errors[CRITICS] = {0.5, -0.5};
    uint64_t agent = 0, networks[ROOMS] = {0}, found[6], turns[2], steps = 0;
    int taken[2] = {0};
    REQUIRE(elisa_learn_agent_open(ACTOR(other), &agent, 1) == 0);
    for (size_t room = 0; room < ROOMS; room++)
        REQUIRE(elisa_learn_network_own(other.network, other.network_length, other.weights + room * size, size, networks + room, 1) == 0);
#define HERE(room) agent, networks[0], networks[room], (uint64_t)(room)
    REQUIRE(elisa_learn_agent_fits(agent, networks[0]) == 0 && elisa_learn_agent_fits(agent, 0) == SHAPE);
    for (int turn = 0; turn < 60; turn++) {
        const int room = turn % ROOMS;
        float seen[INPUTS] = {0};
        uint32_t action[2];
        double delta[2];
        seen[light_of(turn)] = 1;
        REQUIRE(elisa_learn_agent_reward(HERE(room), 0, errors, CRITICS, 1, ENDED, NULL, 0, delta, 1) == UNSTARTED);
        /* An observation can come before the choice, or with it. */
        if (turn % 2) REQUIRE(elisa_learn_agent_observe(HERE(room), 0, seen, INPUTS) == 0);
        REQUIRE(elisa_learn_agent_choose(HERE(room), 0, seen, turn % 2 ? 0 : INPUTS, menu, ACTIONS, NULL, 0, action, 1) == 0);
        REQUIRE(choose(&other, (uint64_t)room, seen, menu, ACTIONS, action + 1) == 0 && action[0] == action[1]);
        const double rewards[CRITICS] = {action[0] == light_of(turn), 0.25};
        REQUIRE(elisa_learn_agent_reward(HERE(room), 0, rewards, CRITICS, 2, ENDED, NULL, 0, delta, 1) == 0);
        REQUIRE(elisa_learn_actor_reward(NETWORKS(other), ACTOR(other), (uint64_t)room, rewards, CRITICS, 2, ENDED, NULL, 0, 0, delta + 1, 1) == 0);
        REQUIRE(delta[0] == delta[1]);
    }
    REQUIRE(elisa_learn_agent_teach(HERE(1), errors, CRITICS, 1, 0) == 0);
    REQUIRE(elisa_learn_actor_teach(NETWORKS(other), ACTOR(other), 1, errors, CRITICS, 1, 0) == 0);
    REQUIRE(elisa_learn_agent_fade(HERE(2), 0.5) == 0 && elisa_learn_agent_fade(HERE(2), 2) == SETTING);
    REQUIRE(elisa_learn_actor_fade(NETWORKS(other), ACTOR(other), 2, 0.5) == 0);
    /* Rewards teach a layer here, which takes a network. */
    REQUIRE(elisa_learn_agent_teach(agent, 0, 0, 1, errors, CRITICS, 1, 0) == SHAPE);

    ElisaLearnEnvironment environments[2] = {{.context = taken, .answer = lit}, {.context = taken + 1, .answer = lit}};
    REQUIRE(elisa_learn_agent_practise(agent, networks, ROOMS - 1, 0, environments, gained[0], 50 * ROOMS, turns, 1, NULL) == SHAPE);
    REQUIRE(elisa_learn_agent_practise(agent, networks, ROOMS, 0, environments, gained[0], 50 * ROOMS, turns, 1, NULL) == 0);
    REQUIRE(elisa_learn_actor_practise(NETWORKS(other), ACTOR(other), environments + 1, 0, gained[1], 50 * ROOMS, turns + 1, 1, NULL) == 0);
    REQUIRE(turns[0] == 50 && turns[1] == 50 && memcmp(gained[0], gained[1], sizeof gained[0]) == 0);
#undef HERE
    REQUIRE(elisa_learn_agent_lend(agent, found, 6) == 0);
    REQUIRE(memcmp((void *)(uintptr_t)found[0], other.counts, other.length * sizeof *other.counts) == 0);
    REQUIRE(memcmp((void *)(uintptr_t)found[2], other.cells, other.cell_count * sizeof *other.cells) == 0);
    REQUIRE(memcmp((void *)(uintptr_t)found[4], other.values, other.value_count * sizeof *other.values) == 0);
    for (size_t room = 0; room < ROOMS; room++) {
        REQUIRE(elisa_learn_network_lend(networks[room], found, 4) == 0);
        REQUIRE(memcmp((void *)(uintptr_t)found[2], other.weights + room * size, size * sizeof *other.weights) == 0);
        steps += ((uint64_t *)(uintptr_t)found[0])[2];
        REQUIRE(elisa_learn_network_disown(networks[room]) == 0);
    }
    REQUIRE(steps == other.network[2] && elisa_learn_agent_close(agent) == 0);
    released(&other);
}

typedef struct {
    int taken, asked;
    uint64_t agent, networks[ROOMS];
    size_t network_length, size;
} Meddler;

/* The same light, whose answers first ask for all that the call around them has to refuse, and for what it allows. */
static int32_t meddling(void *context, ElisaLearnTurn *turn) {
    Meddler *meddler = context;
    const uint64_t agent = meddler->agent, first = meddler->networks[0], own = meddler->networks[1], *networks = meddler->networks;
    const double errors[CRITICS] = {0.5, -0.5};
    const float seen[INPUTS] = {1};
    ElisaLearnNetworkRule plain = {.dt = 0.125, .tau_m = 0.125, .tau_r = 0.125};
    ElisaLearnNetworkChunk chunk = {0};
    ElisaLearnEnvironment again = {.context = context, .answer = lit};
    uint64_t found[6], turns, other = 0;
    double delta, gained[ROOMS];
    uint32_t action;
    float signal = 0;
#define HERE agent, first, own, 1
    REQUIRE(strcmp(elisa_learn_running_call(agent), "elisa_learn_agent_practise") == 0);
    REQUIRE(strcmp(elisa_learn_running_call(own), "elisa_learn_agent_practise") == 0);
    REQUIRE(elisa_learn_agent_observe(HERE, 0, seen, INPUTS) == RUNNING);
    REQUIRE(elisa_learn_agent_choose(HERE, 0, seen, INPUTS, menu, ACTIONS, NULL, 0, &action, 1) == RUNNING);
    REQUIRE(elisa_learn_agent_reward(HERE, 0, errors, CRITICS, 1, ENDED, NULL, 0, &delta, 1) == RUNNING);
    REQUIRE(elisa_learn_agent_teach(HERE, errors, CRITICS, 1, 0) == RUNNING);
    REQUIRE(elisa_learn_agent_teach(agent, 0, 0, 1, errors, CRITICS, 1, 0) == RUNNING);
    REQUIRE(elisa_learn_agent_fade(HERE, 0.5) == RUNNING);
    REQUIRE(elisa_learn_agent_practise(agent, networks, ROOMS, 0, &again, gained, ROOMS, &turns, 1, NULL) == RUNNING);
    REQUIRE(elisa_learn_agent_close(agent) == RUNNING);
#undef HERE
    REQUIRE(elisa_learn_networks_run(&own, 1, &plain, &chunk, seen, INPUTS, &signal, 1, NULL, 0, NULL, 0) == RUNNING);
    REQUIRE(elisa_learn_network_remember(first, 2, &other, 1) == RUNNING && other == 0);
    REQUIRE(elisa_learn_network_disown(own) == RUNNING);

    REQUIRE(elisa_learn_agent_lend(agent, found, 6) == 0 && elisa_learn_network_lend(own, found, 4) == 0);
    /* What the network has can go to another one, but no other's to it. */
    uint64_t counts[16];
    float *cells = zeros(meddler->size, sizeof *cells);
    memcpy(counts, (void *)(uintptr_t)found[0], meddler->network_length * sizeof *counts);
    REQUIRE(elisa_learn_networks_gather(&own, 1, counts, meddler->network_length, cells, meddler->size) == 0);
    REQUIRE(elisa_learn_networks_scatter(counts, meddler->network_length, cells, meddler->size, &own, 1) == RUNNING);
    free(cells);
    meddler->asked++;
    return lit(&meddler->taken, turn);
}

/* What an environment asks for does not disturb the practice that asks it, and is there to be had afterwards. */
static void undisturbed(void) {
    static double gained[2][20 * ROOMS];
    Agent start = begun();
    Meddler meddlers[2] = {{.taken = 0}, {.taken = 0}};
    for (int which = 0; which < 2; which++) {
        Meddler *meddler = meddlers + which;
        uint64_t turns = 0;
        meddler->network_length = start.network_length;
        meddler->size = start.size / ROOMS;
        REQUIRE(elisa_learn_agent_open(ACTOR(start), &meddler->agent, 1) == 0);
        for (size_t room = 0; room < ROOMS; room++)
            REQUIRE(elisa_learn_network_own(start.network, start.network_length, start.weights + room * meddler->size, meddler->size,
                                            meddler->networks + room, 1) == 0);
        ElisaLearnEnvironment environment = {.context = meddler, .answer = which ? lit : meddling};
        REQUIRE(elisa_learn_agent_practise(meddler->agent, meddler->networks, ROOMS, 0, &environment, gained[which], 20 * ROOMS,
                                           &turns, 1, NULL) == 0 && turns == 20);
    }
    REQUIRE(meddlers[0].asked == 21 && memcmp(gained[0], gained[1], sizeof gained[0]) == 0);
    uint64_t found[2][6], former = 0;
    REQUIRE(elisa_learn_agent_lend(meddlers[0].agent, found[0], 6) == 0 && elisa_learn_agent_lend(meddlers[1].agent, found[1], 6) == 0);
    REQUIRE(memcmp((void *)(uintptr_t)found[0][4], (void *)(uintptr_t)found[1][4], start.value_count * sizeof(double)) == 0);
    for (int room = 0; room < ROOMS; room++) {
        for (int which = 0; which < 2; which++) REQUIRE(elisa_learn_network_lend(meddlers[which].networks[room], found[which], 4) == 0);
        REQUIRE(memcmp((void *)(uintptr_t)found[0][2], (void *)(uintptr_t)found[1][2], start.size / ROOMS * sizeof(float)) == 0);
    }
    REQUIRE(strcmp(elisa_learn_running_call(meddlers[0].agent), "") == 0);
    REQUIRE(elisa_learn_network_remember(meddlers[0].networks[0], 2, &former, 1) == 0 && former != 0);
    REQUIRE(elisa_learn_network_disown(former) == 0);
    for (int which = 0; which < 2; which++) {
        for (int room = 0; room < ROOMS; room++) REQUIRE(elisa_learn_network_disown(meddlers[which].networks[room]) == 0);
        REQUIRE(elisa_learn_agent_close(meddlers[which].agent) == 0);
    }
    released(&start);
}

/* Three experts and a router that the library owns take turns in the second room. A light says which action pays. */
static void team(void) {
    enum { EXPERTS = 3, MEMBERS = EXPERTS + 1, STEPS = 1500 };
    const uint32_t ways[EXPERTS] = {0, 1, 2};
    const double prices[EXPERTS] = {0, 0, 0};
    const size_t length = (size_t)elisa_learn_teams_cells(EXPERTS, ROOMS);
    double *cells = zeros(length, sizeof *cells), error, rewards[CRITICS] = {0};
    uint64_t numbers[3 * MEMBERS] = {0}, found[4];
    uint32_t chosen[2];
    const uint32_t both = 1; /* The second critic adds up the task's rewards too. */
    int right = 0;
    REQUIRE(elisa_learn_teams_begin(cells, length, ways, EXPERTS, prices, EXPERTS, ROOMS, 4, 4) == 0);
    for (size_t member = 0; member < MEMBERS; member++) {
        Agent agent = begun();
        const size_t size = agent.size / ROOMS;
        REQUIRE(elisa_learn_agent_open(ACTOR(agent), &numbers[3 * member], 1) == 0);
        for (size_t room = 0; room < 2; room++)
            REQUIRE(elisa_learn_network_own(agent.network, agent.network_length, agent.weights + room * size, size, &numbers[3 * member + 1 + room], 1) == 0);
        released(&agent);
    }
    REQUIRE(elisa_learn_actor_teams_reward(cells, length, 1, numbers, 3 * MEMBERS, 0, NULL, 0, rewards, CRITICS, &both, 1, 1, ENDED, &error, 1) == UNSTARTED);
    for (int turn = 0; turn < STEPS; turn++) {
        float seen[INPUTS] = {0};
        seen[light_of(turn)] = 1;
        REQUIRE(elisa_learn_actor_teams_choose(cells, length, 1, numbers, 3 * MEMBERS, 0, seen, INPUTS, NULL, 0, menu, ACTIONS, chosen, 2) == 0);
        REQUIRE(chosen[0] < EXPERTS && chosen[1] < ACTIONS && elisa_learn_teams_acting(cells, length, 1) == chosen[0]);
        right += turn >= STEPS - 200 && chosen[1] == light_of(turn);
        rewards[0] = rewards[1] = chosen[1] == light_of(turn) ? 1 : -1;
        REQUIRE(elisa_learn_actor_teams_reward(cells, length, 1, numbers, 3 * MEMBERS, 0, NULL, 0, rewards, CRITICS, &both, 1, 1, ENDED, &error, 1) == 0);
        REQUIRE(isfinite(error));
    }
    REQUIRE(right > 140);
    /* The router has seen every turn in this room and none in the first. */
    REQUIRE(elisa_learn_network_lend(numbers[3 * EXPERTS + 2], found, 4) == 0 && ((uint64_t *)(uintptr_t)found[0])[2] == STEPS);
    REQUIRE(elisa_learn_network_lend(numbers[3 * EXPERTS + 1], found, 4) == 0 && ((uint64_t *)(uintptr_t)found[0])[2] == 0);

    /* A call out of turn is refused in the words of actors, and one with a number missing at once. */
    const float light[INPUTS] = {1, 0, 0};
    const uint32_t called = 1;
    REQUIRE(elisa_learn_actor_teams_choose(cells, length, 1, numbers, 3 * MEMBERS, 0, light, INPUTS, &called, 1, NULL, 0, chosen, 2) == 0 && chosen[0] == called);
    REQUIRE(elisa_learn_actor_teams_choose(cells, length, 1, numbers, 3 * MEMBERS, 0, light, INPUTS, NULL, 0, NULL, 0, chosen, 2) == EARLY);
    REQUIRE(elisa_learn_actor_teams_choose(cells, length, 1, numbers, 3 * MEMBERS - 1, 0, light, INPUTS, NULL, 0, NULL, 0, chosen, 2) == SHAPE);
    REQUIRE(elisa_learn_actor_teams_reward(cells, length, 1, numbers, 3 * MEMBERS, 0, light, INPUTS, rewards, CRITICS, &both, 1, 1, 3, &error, 1) == SETTING);
    for (size_t member = 0; member < MEMBERS; member++)
        REQUIRE(elisa_learn_agent_close(numbers[3 * member]) == 0 && elisa_learn_network_disown(numbers[3 * member + 1]) == 0 &&
                elisa_learn_network_disown(numbers[3 * member + 2]) == 0);
    free(cells);
}

/* What a critic's error counts for the policy can change between an action and its reward. */
static void reweighed(void) {
    enum { SHARES = 4 };
    Agent agent = begun();
    const float seen[INPUTS] = {1, 0, 0};
    const double none[CRITICS] = {0}, second[CRITICS] = {0, 2}, missing[CRITICS] = {1, NAN}, rewards[CRITICS] = {0, 1};
    double learned[2];
    uint64_t place[2];
    uint32_t action;
    REQUIRE(elisa_learn_actor_place(agent.counts, agent.length, SHARES, place, 2) == 0 && place[1] == CRITICS);
    REQUIRE(elisa_learn_actor_reweigh(ACTOR(agent), second, CRITICS) == 0);
    REQUIRE(elisa_learn_actor_reweigh(ACTOR(agent), none, CRITICS - 1) == SHAPE);
    REQUIRE(elisa_learn_actor_reweigh(ACTOR(agent), missing, CRITICS) == SETTING);
    REQUIRE(memcmp(agent.values + place[0], second, sizeof second) == 0);
    for (int turn = 0; turn < 2; turn++) {
        REQUIRE(choose(&agent, 0, seen, menu, ACTIONS, &action) == 0);
        REQUIRE(elisa_learn_actor_reweigh(ACTOR(agent), turn ? second : none, CRITICS) == 0);
        REQUIRE(elisa_learn_actor_reward(NETWORKS(agent), ACTOR(agent), 0, rewards, CRITICS, 1, ENDED, NULL, 0, 0, learned + turn, 1) == 0);
    }
    REQUIRE(learned[0] == 0 && learned[1] > 0);
    released(&agent);
}

int main(int count, char **arguments) {
    team();
    REQUIRE(count == 2 && elisa_learn_abi_version() == 1);
    made();
    Agent agent = begun();
    const float seen[INPUTS] = {1, 0, 0};
    uint32_t action;
    int first = 0, last = 0;
    REQUIRE(choose(&agent, 0, NULL, menu, ACTIONS, &action) == UNSTARTED);
    REQUIRE(paid(&agent, 0, 1, ENDED, NULL) == UNSTARTED);
    for (int turn = 0; turn < EPISODES; turn++) {
        int right = episode(&agent, (uint64_t)turn % ROOMS, light_of(turn));
        first += turn < 60 ? right : 0;
        last += turn >= EPISODES - 60 ? right : 0;
    }
    REQUIRE(first < 45 && last > 54);

    /* An actor resumed between an action and its reward learns the same as one that never stopped. */
    REQUIRE(choose(&agent, 1, seen, menu, ACTIONS, &action) == 0);
    REQUIRE(elisa_learn_actor_save(ACTOR(agent), arguments[1]) == 0);
    Agent again = resumed(&agent, arguments[1]);
    REQUIRE(paid(&agent, 1, 1, BROKEN_OFF, seen) == 0 && paid(&again, 1, 1, BROKEN_OFF, seen) == 0);
    for (int turn = 0; turn < 30; turn++) REQUIRE(episode(&agent, 1, light_of(turn)) == episode(&again, 1, light_of(turn)));
    REQUIRE(same(&agent, &again));
    REQUIRE(elisa_learn_actor_save(ACTOR(agent), arguments[1]) == 0);
    owned(&agent, arguments[1]);

    /* Watching, resting, fading, and errors that another learner found. */
    const double errors[CRITICS] = {0.5, -0.5};
    double expected[CRITICS];
    REQUIRE(elisa_learn_actor_watch(NETWORKS(agent), ACTOR(agent), 2, seen, INPUTS, 0) == 0);
    REQUIRE(elisa_learn_actor_fade(NETWORKS(agent), ACTOR(agent), 2, 0.5) == 0);
    REQUIRE(elisa_learn_actor_fade(NETWORKS(agent), ACTOR(agent), 2, 1.5) == SETTING);
    REQUIRE(elisa_learn_actor_predict(ACTOR(agent), 2, expected, CRITICS) == UNSTARTED);
    REQUIRE(choose(&agent, 2, seen, menu, ACTIONS, &action) == 0);
    REQUIRE(elisa_learn_actor_predict(ACTOR(agent), 2, expected, CRITICS) == 0 && expected[0] > 0);
    REQUIRE(elisa_learn_actor_teach(NETWORKS(agent), ACTOR(agent), 2, errors, CRITICS, 1, 0) == 0);
    REQUIRE(!same(&agent, &again));

    /* What is refused changes nothing. */
    released(&again);
    REQUIRE(elisa_learn_actor_save(ACTOR(agent), arguments[1]) == 0);
    again = resumed(&agent, arguments[1]);
    REQUIRE(elisa_learn_actor_rest(ACTOR(agent), 2) == EARLY);
    REQUIRE(choose(&agent, 2, seen, menu, ACTIONS, &action) == EARLY);
    REQUIRE(choose(&agent, 0, seen, (const uint32_t[]){0, 0}, 2, &action) == SHAPE);
    REQUIRE(choose(&agent, ROOMS, seen, menu, ACTIONS, &action) == SHAPE);
    REQUIRE(paid(&agent, 2, INFINITY, ON, seen) == NONFINITE);
    REQUIRE(paid(&agent, 2, 1, 3, seen) == SETTING);
    again.cell_count -= 1;
    REQUIRE(elisa_learn_actor_load(ACTOR(again), arguments[1]) == FORMAT);
    again.cell_count += 1;
    REQUIRE(same(&agent, &again));
    released(&agent);
    released(&again);
    shown();
    reweighed();
    practised();
    undisturbed();
    numbered();
    return 0;
}
