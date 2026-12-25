/* Teaches a policy from rewards that come late, saves it and resumes it, through the generated headers alone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_networks.h"
#include "elisa_learn_policies.h"

enum { ROWS = 16, INPUTS = 2, HIDDEN = 8, LAYERS = 2, ACTIONS = 2, CRITICS = 2, WAIT = 2, EPISODES = 600, TURNS = 400 };
enum { NETWORK = 7, SHAPE = 1, NONFINITE = 2, CANCELLED = 5, FORMAT = 7, SETTING = 11, UNSTARTED = 30 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

typedef struct {
    uint64_t *counts;
    float *cells;
    double *values;
    size_t length, cell_count, value_count;
} Policy;

/* The three arrays of a policy, as the library's functions take them. */
#define WHOLE(policy) \
    (policy).counts, (policy).length, (policy).cells, (policy).cell_count, (policy).values, (policy).value_count

typedef struct {
    uint32_t sides[ROWS], actions[ROWS];
    double rewards[ROWS * CRITICS];
    uint32_t ended[ROWS];
    float seen[ROWS * INPUTS];
    uint32_t draw;
    /* How many turns there are before the world ends a call, or 0 for any number. */
    uint32_t turns;
} World;

static Policy lent(size_t length) {
    Policy policy = {calloc(length, sizeof(uint64_t)), NULL, NULL, length, 0, 0};
    REQUIRE(length > 0 && policy.counts != NULL);
    return policy;
}

static void sized(Policy *policy, size_t cells, size_t values) {
    policy->cell_count = cells;
    policy->value_count = values;
    policy->cells = calloc(cells, sizeof *policy->cells);
    policy->values = calloc(values, sizeof *policy->values);
    REQUIRE(policy->cells != NULL && policy->values != NULL);
}

static void released(Policy *policy) {
    free(policy->counts);
    free(policy->cells);
    free(policy->values);
}

static int same(const Policy *first, const Policy *second) {
    return first->length == second->length && first->cell_count == second->cell_count && first->value_count == second->value_count &&
           memcmp(first->counts, second->counts, first->length * sizeof *first->counts) == 0 &&
           memcmp(first->cells, second->cells, first->cell_count * sizeof *first->cells) == 0 &&
           memcmp(first->values, second->values, first->value_count * sizeof *first->values) == 0;
}

static void alike(Policy left, Policy right) { REQUIRE(same(&left, &right)); }

/* The arrays of a policy that the library owns. */
static Policy lent_by(uint64_t number) {
    uint64_t found[6];
    REQUIRE(elisa_learn_owned_policy_lend(number, found, 6) == 0);
    return (Policy){(uint64_t *)(uintptr_t)found[0], (float *)(uintptr_t)found[2], (double *)(uintptr_t)found[4],
                    (size_t)found[1], (size_t)found[3], (size_t)found[5]};
}

/* A policy that the library makes, copies and keeps is the one that a program begins in arrays of its own. */
static void owned(Policy apart, uint64_t *network, size_t length, float *cells, size_t size, const ElisaLearnPolicyRule *rule,
                  const double *critics) {
    static const char path[] = "build/library_test/owned_policy";
    ElisaLearnPolicyDesign design = {.environments = ROWS, .actions = ACTIONS, .layer = 0, .seed = 11};
    uint64_t number = 0, over = 0, copy = 0, loaded = 0, refused = 0;
    uint32_t actions[ROWS];
    float seen[ROWS * INPUTS] = {1.0f};
    REQUIRE(elisa_learn_owned_policy_open(network, length, cells, size, &design, rule, critics, 4 * CRITICS, &number, 1) == 0);
    alike(lent_by(number), apart);
    REQUIRE(elisa_learn_owned_policy_over(WHOLE(apart), &over, 1) == 0);
    REQUIRE(elisa_learn_policy_act(WHOLE(lent_by(number)), seen, ROWS * INPUTS, 1, actions, ROWS) == 0);
    REQUIRE(elisa_learn_owned_policy_copy(number, &copy, 1) == 0);
    REQUIRE(elisa_learn_owned_policy_save(number, path) == 0 && elisa_learn_owned_policy_load(path, &loaded, 1) == 0);
    alike(lent_by(copy), lent_by(number));
    alike(lent_by(loaded), lent_by(number));
    alike(lent_by(over), apart);
    REQUIRE(elisa_learn_owned_policy_take_over(over, loaded) == 0);
    alike(lent_by(over), lent_by(number));

    REQUIRE(elisa_learn_owned_policy_open(network, length, cells, size, &design, rule, critics, 4 * CRITICS - 1, &refused, 1) == SHAPE);
    design.layer = 1;
    REQUIRE(elisa_learn_owned_policy_open(network, length, cells, size, &design, rule, critics, 4 * CRITICS, &refused, 1) == SETTING);
    design.layer = 0, design.actions = ACTIONS + 1;
    REQUIRE(elisa_learn_owned_policy_open(network, length, cells, size, &design, rule, critics, 4 * CRITICS, &refused, 1) == 0);
    REQUIRE(elisa_learn_owned_policy_take_over(over, refused) == SHAPE && elisa_learn_owned_policy_take_over(over, 0) == SHAPE);
    alike(lent_by(over), lent_by(number));
    const uint64_t all[] = {number, over, copy, loaded, refused, 0};
    for (size_t place = 0; place < sizeof all / sizeof *all; place++) REQUIRE(elisa_learn_owned_policy_close(all[place]) == 0);
}

/* A policy whose hidden layer learns too, over a network of one row that the library copies for every environment. */
static Policy begun(void) {
    const uint64_t widths[LAYERS + 1] = {INPUTS, HIDDEN, 1}, activations[LAYERS] = {1, 0}, extras[LAYERS] = {0, 0};
    const double critics[4 * CRITICS] = {0.9, 0.9, 0.01, 1.0, 0.5, 0.0, 0.01, 0.0};
    ElisaLearnPolicyRule rule = {.dt = 0.125, .tau_m = 0.125, .tau_r = 0.125, .actor_rate = 0.05, .actor_decay = 0.9,
                                 .hidden_rate = 0.01, .hidden_decay = 0.9, .hidden_limit = 0.5};
    uint64_t network[NETWORK + 5 + 3 * LAYERS + 1], cells, values;
    size_t length = (size_t)elisa_learn_network_counts(LAYERS);
    REQUIRE(length <= sizeof network / sizeof *network);
    REQUIRE(elisa_learn_network_describe(network, length, 1, widths, LAYERS + 1, activations, LAYERS, extras, LAYERS, 0) == 0);
    size_t size = (size_t)elisa_learn_network_cells(network, length);
    float *weights = calloc(size, sizeof *weights);
    REQUIRE(weights != NULL && elisa_learn_network_begin(network, length, weights, size, 3) == 0);

    Policy policy = lent((size_t)elisa_learn_policy_counts(LAYERS, ROWS));
    /* The last layer cannot be the one a policy reads. */
    REQUIRE(elisa_learn_policy_describe(policy.counts, policy.length, network, length, ROWS, ACTIONS, CRITICS, 1, 1) == SETTING);
    REQUIRE(elisa_learn_policy_describe(policy.counts, policy.length, network, length, ROWS, ACTIONS, CRITICS, 0, 1) == 0);
    REQUIRE(elisa_learn_policy_sizes(policy.counts, policy.length, &cells, 1, &values, 1) == 0);
    sized(&policy, (size_t)cells, (size_t)values);
    rule.actor_decay = 1.5;
    REQUIRE(elisa_learn_policy_begin(WHOLE(policy), network, length, weights, size, &rule, critics, 4 * CRITICS, 11) == SETTING);
    rule.actor_decay = 0.9;
    REQUIRE(elisa_learn_policy_begin(WHOLE(policy), network, length, weights, size, &rule, critics, 4 * CRITICS, 11) == 0);
    REQUIRE(memcmp(policy.cells, weights, INPUTS * HIDDEN * sizeof *weights) == 0);
    owned(policy, network, length, weights, size, &rule, critics);
    free(weights);
    return policy;
}

/* A light on one side of every environment, which goes out after a step. */
static void show(World *world, int lit) {
    memset(world->seen, 0, sizeof world->seen);
    for (int row = 0; row < ROWS && lit; row++) {
        world->draw = world->draw * 1664525u + 1013904223u;
        world->sides[row] = world->draw >> 31;
        world->seen[row * INPUTS + world->sides[row]] = 1.0f;
    }
}

static int learned(Policy *policy, World *world) {
    return elisa_learn_policy_learn(WHOLE(*policy), world->rewards, ROWS * CRITICS, NULL, 0, world->ended, ROWS, world->seen,
                                    ROWS * INPUTS, 0, world->actions, ROWS);
}

/* One episode in every environment: the first action counts, and pays WAIT steps later. Answers how many chose the light's side. */
static int episode(Policy *policy, World *world) {
    int right = 0;
    double pays[ROWS];
    for (int row = 0; row < ROWS; row++) {
        pays[row] = world->actions[row] == world->sides[row];
        right += world->actions[row] == world->sides[row];
    }
    memset(world->rewards, 0, sizeof world->rewards);
    memset(world->ended, 0, sizeof world->ended);
    for (int step = 0; step < WAIT; step++) {
        show(world, 0);
        REQUIRE(learned(policy, world) == 0);
    }
    for (int row = 0; row < ROWS; row++) {
        world->ended[row] = 1;
        for (int critic = 0; critic < CRITICS; critic++) world->rewards[row * CRITICS + critic] = pays[row];
    }
    show(world, 1);
    REQUIRE(learned(policy, world) == 0);
    return right;
}

/* A light that pays whoever chose its side, and then moves. It answers for all environments. */
static int32_t lit(void *context, ElisaLearnTurn *turn) {
    World *world = context;
    REQUIRE(turn->environments == ROWS && turn->inputs == INPUTS && turn->critics == CRITICS);
    if (turn->number && world->turns && --world->turns == 0) return 1;
    for (int row = 0; row < ROWS && turn->number; row++) {
        REQUIRE(turn->rewards[row * CRITICS] == 0 && turn->elapsed[row] == 1 && turn->ended[row] == 0);
        for (int critic = 0; critic < CRITICS; critic++)
            turn->rewards[row * CRITICS + critic] = turn->actions[row] == world->sides[row];
        turn->ended[row] = 1;
    }
    show(world, 1);
    memcpy(turn->observations, world->seen, sizeof world->seen);
    return 0;
}

/* Many turns in one call end where the same turns do that are taken one by one, also when the world interrupts them. */
static void practised(void) {
    static double gained[TURNS * ROWS];
    Policy policy = begun(), other = begun();
    World world = {.draw = 5, .turns = 151}, by_hand = {.draw = 5};
    ElisaLearnEnvironment environment = {.context = &world, .answer = lit};
    double elapsed[ROWS], paid = 0;
    uint32_t actions[ROWS], cancelled = 1;
    uint64_t turns = 9;
#define PRACTISE(count, flag)                                                                                              \
    elisa_learn_policy_practise(WHOLE(policy), &environment, 0, actions, ROWS, gained, (count) * ROWS, &turns, 1, flag)
    REQUIRE(PRACTISE(TURNS, &cancelled) == CANCELLED && turns == 0 && policy.counts[6] == 0);
    REQUIRE(PRACTISE(TURNS, NULL) == CANCELLED && turns == 150);
    REQUIRE(PRACTISE(TURNS - 150, NULL) == 0 && turns == TURNS - 150);

    ElisaLearnTurn turn = {.environments = ROWS, .inputs = INPUTS, .critics = CRITICS, .actions = by_hand.actions,
                           .rewards = by_hand.rewards, .elapsed = elapsed, .ended = by_hand.ended, .observations = by_hand.seen};
    REQUIRE(lit(&by_hand, &turn) == 0);
    REQUIRE(elisa_learn_policy_act(WHOLE(other), by_hand.seen, ROWS * INPUTS, 0, by_hand.actions, ROWS) == 0);
    for (turn.number = 1; turn.number <= TURNS; turn.number++) {
        memset(by_hand.rewards, 0, sizeof by_hand.rewards);
        memset(by_hand.ended, 0, sizeof by_hand.ended);
        for (int row = 0; row < ROWS; row++) elapsed[row] = 1;
        REQUIRE(lit(&by_hand, &turn) == 0 && learned(&other, &by_hand) == 0);
    }
    REQUIRE(same(&policy, &other) && memcmp(actions, by_hand.actions, sizeof actions) == 0);
    for (int place = 0; place < 20 * ROWS; place++) paid += gained[(TURNS - 150 - 20) * ROWS + place];
    REQUIRE(paid > 18 * ROWS);
    REQUIRE(elisa_learn_policy_practise(WHOLE(policy), &environment, 0, actions, ROWS, gained, ROWS + 1, &turns, 1, NULL) == SHAPE);
#undef PRACTISE
    released(&policy);
    released(&other);
}

/* Gives a call up when it has been asked as often as CONTEXT says. */
static int32_t impatient(void *context) {
    return --*(int *)context == 0;
}

/* Two frames that take turns, and what each action would have earned at them. */
static void recorded(void) {
    enum { FRAMES = 2 };
    static float seen[FRAMES * ROWS * INPUTS];
    static double payoffs[FRAMES * ROWS * CRITICS * ACTIONS], gained[TURNS * ROWS];
    static uint32_t ended[FRAMES * ROWS];
    for (int place = 0; place < FRAMES * ROWS; place++) {
        int side = (place / ROWS + place % ROWS) % 2;
        seen[place * INPUTS + side] = 1;
        ended[place] = 1;
        for (int critic = 0; critic < CRITICS; critic++) payoffs[(place * CRITICS + critic) * ACTIONS + side] = 1;
    }
    ElisaLearnRecording recording = {.observations = seen, .payoffs = payoffs, .ended = ended, .turns = FRAMES,
                                     .environments = ROWS, .inputs = INPUTS, .actions = ACTIONS, .critics = CRITICS};
    ElisaLearnEnvironment environment;
    Policy policy = begun();
    uint32_t actions[ROWS];
    uint64_t turns;
    double paid = 0;
    REQUIRE(elisa_learn_recording_begin(&recording, &environment) == 0);
    REQUIRE(elisa_learn_policy_practise(WHOLE(policy), &environment, 0, actions, ROWS, gained, TURNS * ROWS, &turns, 1, NULL) == 0);
    REQUIRE(turns == TURNS && recording.position == TURNS % FRAMES);
    for (int place = 0; place < 20 * ROWS; place++) paid += gained[(TURNS - 20) * ROWS + place];
    REQUIRE(paid > 18 * ROWS);
    /* A listener is asked before each turn, and the turn that it ends does not count. */
    int asks = 4;
    ElisaLearnHeardEnvironment heard = {.environment = environment, .context = &asks, .cancelled = impatient};
    ElisaLearnEnvironment listening;
    recording.position = 0;
    REQUIRE(elisa_learn_environment_heard(&heard, &listening) == 0);
    REQUIRE(elisa_learn_policy_practise(WHOLE(policy), &listening, 0, actions, ROWS, gained, TURNS * ROWS, &turns, 1, NULL) == CANCELLED);
    REQUIRE(asks == 0 && turns == 3 && recording.position == 3 % FRAMES);
    asks = 1000000;
    REQUIRE(elisa_learn_policy_practise(WHOLE(policy), &listening, 0, actions, ROWS, gained, 5 * ROWS, &turns, 1, NULL) == 0);
    REQUIRE(turns == 5 && recording.position == (3 + 5) % FRAMES);
    /* With an hour between the questions it is asked once. */
    heard.pause = 3600000000, heard.asked = 0, asks = 2;
    REQUIRE(elisa_learn_policy_practise(WHOLE(policy), &listening, 0, actions, ROWS, gained, 5 * ROWS, &turns, 1, NULL) == 0);
    REQUIRE(turns == 5 && asks == 1 && heard.asked != 0);
    /* A recording of other environments answers nothing. */
    recording.environments = ROWS + 1;
    REQUIRE(elisa_learn_policy_practise(WHOLE(policy), &environment, 0, actions, ROWS, gained, ROWS, &turns, 1, NULL) == CANCELLED);
    REQUIRE(turns == 0);
    recording.position = FRAMES;
    REQUIRE(elisa_learn_recording_begin(&recording, &environment) == SHAPE);
    released(&policy);
}

int main(int count, char **values) {
    REQUIRE(count == 2 && elisa_learn_abi_version() == 1);
    Policy policy = begun();
    World world = {.draw = 5};
    show(&world, 1);
    REQUIRE(learned(&policy, &world) == UNSTARTED);
    REQUIRE(elisa_learn_policy_act(WHOLE(policy), world.seen, ROWS * INPUTS, 0, world.actions, ROWS) == 0);
    int first = 0, last = 0;
    for (int turn = 0; turn < EPISODES; turn++) {
        int right = episode(&policy, &world);
        first += turn < 2 ? right : 0;
        last += turn >= EPISODES - 20 ? right : 0;
    }
    REQUIRE(first < 24 && last > 19 * ROWS);

    /* The probabilities of every environment's actions add up to one. */
    uint64_t place[2];
    REQUIRE(elisa_learn_policy_place(policy.counts, policy.length, 11, place, 2) == 0 && place[1] == ROWS * ACTIONS);
    for (int row = 0; row < ROWS; row++)
        REQUIRE(fabs(policy.values[place[0] + row * ACTIONS] + policy.values[place[0] + row * ACTIONS + 1] - 1) < 1e-12);
    REQUIRE(elisa_learn_policy_place(policy.counts, policy.length, 14, place, 2) == SHAPE);

    /* A policy resumed between an action and its reward learns the same as one that never stopped. */
    uint64_t lengths[3];
    World again = world;
    REQUIRE(elisa_learn_policy_save(WHOLE(policy), values[1]) == 0);
    REQUIRE(elisa_learn_policy_saved(values[1], lengths, 3) == 0);
    REQUIRE(lengths[0] == policy.length && lengths[1] == policy.cell_count && lengths[2] == policy.value_count);
    Policy resumed = lent((size_t)lengths[0]);
    sized(&resumed, (size_t)lengths[1], (size_t)lengths[2]);
    REQUIRE(elisa_learn_policy_load(WHOLE(resumed), values[1]) == 0);
    for (int turn = 0; turn < 10; turn++) REQUIRE(episode(&policy, &world) == episode(&resumed, &again));
    REQUIRE(memcmp(policy.counts, resumed.counts, policy.length * sizeof *policy.counts) == 0);
    REQUIRE(memcmp(policy.cells, resumed.cells, policy.cell_count * sizeof *policy.cells) == 0);
    REQUIRE(memcmp(policy.values, resumed.values, policy.value_count * sizeof *policy.values) == 0);

    /* What each critic's error counts for the policy can change. */
    const double shares[CRITICS + 1] = {0.25};
    REQUIRE(elisa_learn_policy_place(policy.counts, policy.length, 4, place, 2) == 0 && place[1] == CRITICS);
    const double before = policy.values[place[0]];
    REQUIRE(before != 0.25 && elisa_learn_policy_reweigh(WHOLE(policy), shares, CRITICS + 1) != 0 && policy.values[place[0]] == before);
    REQUIRE(elisa_learn_policy_reweigh(WHOLE(policy), shares, CRITICS) == 0 && policy.values[place[0]] == 0.25);
    REQUIRE(elisa_learn_policy_save(WHOLE(policy), values[1]) == 0 && elisa_learn_policy_load(WHOLE(resumed), values[1]) == 0);

    /* What is refused changes nothing. */
    world.rewards[0] = INFINITY;
    REQUIRE(learned(&policy, &world) == NONFINITE);
    world.rewards[0] = 0;
    REQUIRE(elisa_learn_policy_learn(WHOLE(policy), world.rewards, ROWS, NULL, 0, NULL, 0, world.seen, ROWS * INPUTS, 0,
                                     world.actions, ROWS) == SHAPE);
    resumed.cell_count -= 1;
    REQUIRE(elisa_learn_policy_load(WHOLE(resumed), values[1]) == FORMAT);
    resumed.cell_count += 1;
    REQUIRE(memcmp(policy.cells, resumed.cells, policy.cell_count * sizeof *policy.cells) == 0);
    REQUIRE(memcmp(policy.values, resumed.values, policy.value_count * sizeof *policy.values) == 0);
    released(&policy);
    released(&resumed);
    practised();
    recorded();
    return 0;
}
