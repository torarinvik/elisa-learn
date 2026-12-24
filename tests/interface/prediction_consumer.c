/* Teaches a network what actions lead to, from features and from events, through the headers alone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_networks.h"
#include "elisa_learn_predictions.h"

enum { BATCH = 4, STEPS = 8, ROWS = BATCH * STEPS, INPUTS = 2, HIDDEN = 12, LAYERS = 2, ACTIONS = 3, FEATURES = 2, SEEN = 2 };
enum { SHAPE = 1, NONFINITE = 2, CANCELLED = 5, SETTING = 11, NO_ACTION = 24, EMPTY = 25 };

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
    size_t length, size;
} Network;

#define NET(network) (network).counts, (network).length, (network).cells, (network).size

static ElisaLearnSuccessorRule rule = {.dt = 0.1, .tau_m = 0.1, .tau_r = 0.1, .eta = 0.02, .momentum = 0.9,
                                       .second_decay = 0.999, .epsilon = 1e-8, .adam = 1};
static const uint64_t every_action[ACTIONS] = {0, 1, 2};

static Network begun(uint64_t batch, uint64_t outputs) {
    const uint64_t widths[LAYERS] = {INPUTS, HIDDEN};
    Network network = {NULL, NULL, (size_t)elisa_learn_network_counts(LAYERS), 0};
    network.counts = calloc(network.length, sizeof *network.counts);
    REQUIRE(network.counts != NULL);
    REQUIRE(elisa_learn_successor_describe(network.counts, network.length, batch, widths, LAYERS, outputs, 2) == 0);
    network.size = (size_t)elisa_learn_network_cells(network.counts, network.length);
    network.cells = calloc(network.size, sizeof *network.cells);
    REQUIRE(network.cells != NULL && elisa_learn_successor_begin(NET(network), 0.1, 5) == 0);
    return network;
}

static void ended(Network network) {
    free(network.counts);
    free(network.cells);
}

static const float *part(Network network, uint64_t layer, uint64_t number, uint64_t *count) {
    uint64_t place[2];
    REQUIRE(elisa_learn_network_place(network.counts, network.length, layer, number, place, 2) == 0);
    *count = place[1];
    return network.cells + place[0];
}

/* What came of an action: the state moves by its slope. */
static float moved(const float *state, size_t action, size_t feature) {
    return 0.5f * state[feature] + 0.4f * ((float)action - 1.0f) * (feature ? 1.0f : -1.0f);
}

static void observed(int round, float *observations, uint32_t *actions) {
    for (int row = 0; row < ROWS; ++row) {
        for (int input = 0; input < INPUTS; ++input)
            observations[row * INPUTS + input] = (float)sin(0.9 * (round * ROWS + row) + 1.3 * input);
        actions[row] = row % 5 == 4 ? 0 : (uint32_t)((round + row) % ACTIONS) + 1;
    }
}

static double learned_features(Network network, const float *catalog, size_t coefficients) {
    float observations[ROWS * INPUTS], features[ROWS * FEATURES] = {0};
    uint32_t actions[ROWS];
    double loss = 0;
    ElisaLearnSuccessorPlan plan = {.features = FEATURES, .actions = ACTIONS, .block = 1, .passes = 1, .reset = 1};
    for (int round = 0; round < 60; ++round) {
        observed(round, observations, actions);
        for (int row = 0; row < ROWS; ++row)
            for (size_t feature = 0; actions[row] && feature < FEATURES; ++feature)
                features[row * FEATURES + feature] = moved(observations + row * INPUTS, actions[row] - 1, feature);
        REQUIRE(elisa_learn_successor_learn(NET(network), &rule, &plan, observations, ROWS * INPUTS, actions, ROWS, features,
                                            ROWS * FEATURES, NULL, 0, NULL, 0, NULL, 0, catalog, coefficients * ACTIONS, NULL, 0,
                                            &loss, 1) == 0);
    }
    REQUIRE(network.counts[2] == 60 * STEPS && network.counts[3] == 60 * STEPS);
    return loss;
}

/* Imagined steps leave the network as it is, and get to where real ones do. */
static void imagined(Network network, const float *state, size_t outputs) {
    enum { BRANCHES = 3, MOST = HIDDEN + FEATURES * ACTIONS };
    const size_t neurons = HIDDEN + outputs;
    float states[BRANCHES * MOST], next[BRANCHES * MOST], hidden[BRANCHES * HIDDEN], rates[BRANCHES * MOST];
    float observations[BRANCHES * INPUTS], reached[MOST];
    uint64_t count;
    float *before = malloc(network.size * sizeof *before);
    REQUIRE(before != NULL);
    memcpy(before, network.cells, network.size * sizeof *before);
    for (size_t branch = 0; branch < BRANCHES; ++branch) {
        REQUIRE(elisa_learn_successor_state(NET(network), states + branch * neurons, neurons) == 0);
        for (size_t input = 0; input < INPUTS; ++input)
            observations[branch * INPUTS + input] = branch == 1 ? state[input] : (float)branch;
    }
#define IMAGINE(rows) elisa_learn_successor_imagine(NET(network), &rule, states, (rows) * neurons, observations, BRANCHES * INPUTS, \
                                                    next, BRANCHES * neurons, hidden, BRANCHES * HIDDEN, rates, BRANCHES * outputs)
    REQUIRE(IMAGINE(BRANCHES) == 0 && IMAGINE(BRANCHES - 1) == SHAPE);
    REQUIRE(memcmp(before, network.cells, network.size * sizeof *before) == 0);
    REQUIRE(elisa_learn_successor_observe(NET(network), &rule, state, INPUTS) == 0 && network.counts[2] == 1);
    REQUIRE(elisa_learn_successor_state(NET(network), reached, neurons) == 0);
    REQUIRE(memcmp(reached, next + neurons, neurons * sizeof *next) == 0);
    REQUIRE(memcmp(part(network, LAYERS - 2, 4, &count), hidden + HIDDEN, HIDDEN * sizeof *hidden) == 0);
    REQUIRE(memcmp(part(network, LAYERS - 1, 4, &count), rates + outputs, outputs * sizeof *rates) == 0);
    free(before);
}

/* What a plan is asked: get far along the first feature, by two actions at a time, and what was found. */
typedef struct {
    uint64_t actions[4], count, evaluations;
    double predictions[4 * FEATURES], score;
    int judged, asked;
} Wish;

static int64_t menu(void *context, const double *observation, const uint64_t *path, uint64_t count, uint64_t *actions) {
    Wish *wish = context;
    REQUIRE(observation != NULL && (count == 0 || path[count - 1] < ACTIONS));
    actions[0] = 0, actions[1] = 2;
    return ++wish->asked < 1000 ? 2 : -1;
}

static int64_t judge(void *context, const double *features, const uint64_t *path, uint64_t count, double *worth) {
    Wish *wish = context;
    REQUIRE(path != NULL && count > 0);
    worth[0] = features[0], worth[1] = 0;
    return ++wish->judged > 100 ? -1 : 0;
}

static int64_t state(void *context, const double *features) {
    (void)context, (void)features;
    return -1;
}

static int64_t look(void *context, const double *features, double *observation) {
    (void)context;
    memcpy(observation, features, INPUTS * sizeof *observation);
    return 0;
}

static void planned(void *context, const ElisaLearnSuccessorPath *path) {
    Wish *wish = context;
    REQUIRE(path->count <= 4 && path->terminal == 0);
    memcpy(wish->actions, path->actions, path->count * sizeof *path->actions);
    memcpy(wish->predictions, path->predictions, path->count * FEATURES * sizeof *path->predictions);
    wish->count = path->count, wish->evaluations = path->evaluations, wish->score = path->score;
}

/* Gives a call up when it has been asked as often as CONTEXT says. */
static int32_t impatient(void *context) {
    return --*(int *)context == 0;
}

/* The first feature grows by the first action, so the best path takes it every time. */
static void looks_ahead(Network network, const double *catalog, size_t coefficients) {
    const double seen[INPUTS] = {0.3, -0.6};
    Wish wish = {{0}, 0, 0, {0}, 0, 0, 0};
    ElisaLearnSuccessorJudge calls = {&wish, menu, judge, state, look, planned};
    ElisaLearnSuccessorAim aim = {.features = FEATURES, .actions = ACTIONS, .width = 2, .horizon = 3, .budget = 50};
    float *before = malloc(network.size * sizeof *before);
    REQUIRE(before != NULL);
    memcpy(before, network.cells, network.size * sizeof *before);
#define PLAN() elisa_learn_successor_plan(NET(network), &rule, &aim, catalog, coefficients * ACTIONS, NULL, 0, NULL, 0, seen, INPUTS, &calls)
    REQUIRE(PLAN() == 0 && wish.count == 3 && wish.evaluations == 10 && wish.judged == 10 && wish.asked == 5);
    REQUIRE(wish.actions[0] == 0 && wish.actions[1] == 0 && wish.actions[2] == 0);
    REQUIRE(wish.score == wish.predictions[2 * FEATURES] && wish.score > wish.predictions[0]);
    REQUIRE(memcmp(before, network.cells, network.size * sizeof *before) == 0);
    /* A listener is asked before each callback, and once more before the path is handed over. */
    int asks = 1000;
    const ElisaLearnListener listener = {.context = &asks, .cancelled = impatient};
#define HEARD() elisa_learn_successor_plan_heard(NET(network), &rule, &aim, catalog, coefficients * ACTIONS, NULL, 0, NULL, 0, seen, \
                                                 INPUTS, &calls, &listener)
    REQUIRE(HEARD() == 0 && wish.count == 3 && wish.judged == 20 && wish.asked == 10);
    const int asked = 1000 - asks;
    REQUIRE(asked > 10 + 5);
    wish.count = 0, asks = asked;
    REQUIRE(HEARD() == CANCELLED && wish.count == 0 && wish.judged == 30);
    asks = 1;
    REQUIRE(HEARD() == CANCELLED && wish.asked == 15);
    wish.judged = 0, wish.asked = 1000;
    REQUIRE(PLAN() == CANCELLED);
    aim.meeting = 1, wish.asked = 0;
    REQUIRE(PLAN() == CANCELLED);
    aim.width = 0;
    REQUIRE(PLAN() == SETTING);
    aim.width = 2, aim.features = FEATURES + 1;
    REQUIRE(PLAN() == SHAPE);
    free(before);
}

/* A single row forecasts with weights copied from the network that learned. */
static void forecasts(Network teacher, const double *catalog, size_t coefficients) {
    Network single = begun(1, FEATURES * (coefficients ? coefficients : ACTIONS));
    const float state[INPUTS] = {0.3f, -0.6f};
    const float *hidden, *rates, *weights, *bias;
    uint64_t hidden_count, rate_count, weight_count, bias_count;
    double wide[ACTIONS * FEATURES], effects[ACTIONS * FEATURES], again[ACTIONS * FEATURES];
    for (uint64_t layer = 0; layer < LAYERS; ++layer)
        for (uint64_t number = 0; number < 2; ++number) {
            const float *source = part(teacher, layer, number, &weight_count);
            memcpy((float *)part(single, layer, number, &bias_count), source, weight_count * sizeof *source);
            REQUIRE(weight_count == bias_count);
        }
    imagined(single, state, FEATURES * (coefficients ? coefficients : ACTIONS));
    hidden = part(single, LAYERS - 2, 4, &hidden_count);
    rates = part(single, LAYERS - 1, 4, &rate_count);
    weights = part(single, LAYERS - 1, 0, &weight_count);
    bias = part(single, LAYERS - 1, 1, &bias_count);
    for (uint64_t index = 0; index < rate_count; ++index)
        wide[index] = rates[index];
    if (coefficients)
        REQUIRE(elisa_learn_successor_effects(wide, rate_count, catalog, coefficients * ACTIONS, FEATURES, every_action, ACTIONS,
                                              effects, ACTIONS * FEATURES) == 0);
    else
        memcpy(effects, wide, sizeof effects);
    REQUIRE(elisa_learn_successor_read(weights, weight_count, bias, bias_count, hidden, hidden_count, catalog,
                                       coefficients * ACTIONS, FEATURES, every_action, ACTIONS, again, ACTIONS * FEATURES) == 0);
    for (size_t index = 0; index < ACTIONS * FEATURES; ++index) {
        REQUIRE(fabs(effects[index] - moved(state, index / FEATURES, index % FEATURES)) < 0.1);
        REQUIRE(fabs(effects[index] - again[index]) < 1e-6);
    }
    const uint64_t none = ACTIONS;
    REQUIRE(elisa_learn_successor_read(weights, weight_count, bias, bias_count, hidden, hidden_count, catalog,
                                       coefficients * ACTIONS, FEATURES, &none, 1, again, FEATURES) == NO_ACTION);
    looks_ahead(single, catalog, coefficients);
    ended(single);
}

/* Every action leads to one of two events, in its own proportion. */
static void learned_events(const char *path) {
    enum { EVENTS = 3 };
    const uint64_t offsets[ACTIONS + 1] = {0, 2, 4, 6};
    const uint32_t allowed[2 * ACTIONS] = {1, 2, 2, 3, 1, 3}, columns[SEEN] = {0, 1};
    ElisaLearnSuccessorPlan plan = {.features = EVENTS, .actions = ACTIONS, .block = 1, .passes = 40, .reset = 1};
    ElisaLearnSuccessorRule gentle = rule;
    Network network = begun(BATCH, EVENTS * ACTIONS);
    float observations[ROWS * INPUTS] = {0};
    uint32_t actions[ROWS], events[ROWS];
    double loss, forecast[EVENTS], chances[SEEN];
    uint64_t count;
    gentle.eta = 0.004;
    for (int row = 0; row < ROWS; ++row) {
        actions[row] = (uint32_t)(row / BATCH % ACTIONS) + 1;
        /* One row in four sees the second event. */
        events[row] = allowed[offsets[actions[row] - 1] + (row % BATCH == 0)];
    }
    REQUIRE(elisa_learn_successor_learn(NET(network), &gentle, &plan, observations, ROWS * INPUTS, actions, ROWS, NULL, 0, events,
                                        ROWS, offsets, ACTIONS + 1, allowed, 2 * ACTIONS, NULL, 0, NULL, 0, &loss, 1) == 0);
    REQUIRE(elisa_learn_network_save(NET(network), path) == 0);
    /* The first row's rates forecast the first action's events. */
    const float *rates = part(network, LAYERS - 1, 4, &count);
    for (size_t event = 0; event < EVENTS; ++event)
        forecast[event] = rates[event];
    REQUIRE(elisa_learn_successor_chances(forecast, EVENTS, columns, SEEN, chances, SEEN) == 0);
    REQUIRE(fabs(chances[0] - 0.75) < 0.05 && fabs(chances[0] + chances[1] - 1.0) < 1e-12);

    float *before = malloc(network.size * sizeof *before);
    REQUIRE(before != NULL);
    memcpy(before, network.cells, network.size * sizeof *before);
#define GIVEN &gentle, &plan, observations, ROWS * INPUTS, actions, ROWS, NULL, 0, events, ROWS, offsets, ACTIONS + 1, allowed, \
              2 * ACTIONS, NULL, 0, NULL, 0
    /* A check answers what learning would, also for a network without moments, and learns nothing. */
    Network bare = network;
    bare.counts = malloc(network.length * sizeof *bare.counts);
    REQUIRE(bare.counts != NULL);
    memcpy(bare.counts, network.counts, network.length * sizeof *bare.counts);
    bare.counts[4] = 0;
    bare.size = (size_t)elisa_learn_network_cells(bare.counts, bare.length);
    bare.cells = calloc(bare.size, sizeof *bare.cells);
    REQUIRE(bare.cells != NULL && elisa_learn_successor_begin(NET(bare), gentle.dt, 5) == 0);
#define CHECKED(network) elisa_learn_successor_check(NET(network), GIVEN)
    REQUIRE(CHECKED(network) == 0 && CHECKED(bare) == 0 && elisa_learn_successor_learn(NET(bare), GIVEN, &loss, 1) != 0);
    REQUIRE(memcmp(before, network.cells, network.size * sizeof *before) == 0);
#define REFUSED() (CHECKED(network) == CHECKED(bare) && CHECKED(bare) == elisa_learn_successor_learn(NET(network), GIVEN, &loss, 1) \
                       ? CHECKED(network) : -1)
    events[ROWS - 1] = 6 - allowed[offsets[actions[ROWS - 1] - 1]] - allowed[offsets[actions[ROWS - 1] - 1] + 1];
    REQUIRE(REFUSED() == NO_ACTION);
    gentle.dt = 0;
    REQUIRE(REFUSED() == SETTING);
    gentle.dt = 0.1;
    memset(actions, 0, sizeof actions);
    memset(events, 0, sizeof events);
    REQUIRE(REFUSED() == EMPTY);
    REQUIRE(memcmp(before, network.cells, network.size * sizeof *before) == 0);
    forecast[2] = NAN;
    REQUIRE(elisa_learn_successor_chances(forecast, EVENTS, columns, SEEN, chances, SEEN) == NONFINITE);
    REQUIRE(elisa_learn_successor_chances(forecast, EVENTS, columns, 0, chances, 0) == SHAPE);
    free(before);
    ended(bare);
    ended(network);
}

int main(int count, char **arguments) {
    const float slopes[2 * ACTIONS] = {1, -1, 1, 0, 1, 1};
    const double wide[2 * ACTIONS] = {1, -1, 1, 0, 1, 1};
    REQUIRE(count == 2 && elisa_learn_abi_version() == 1);
    Network apart = begun(BATCH, FEATURES * ACTIONS), composed = begun(BATCH, FEATURES * 2);
    REQUIRE(learned_features(apart, NULL, 0) < 1e-3 && learned_features(composed, slopes, 2) < 1e-3);
    forecasts(apart, NULL, 0);
    forecasts(composed, wide, 2);
    learned_events(arguments[1]);
    ended(apart);
    ended(composed);
    puts("predictions: success");
    return 0;
}
