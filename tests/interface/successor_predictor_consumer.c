/* Teaches a model that the library owns what actions lead to, beside the same model in arrays of its own, and gets it back from a file. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn_networks.h"
#include "elisa_learn_predictions.h"

enum { BATCH = 4, STEPS = 6, ROWS = BATCH * STEPS, ACTIONS = 3, HIDDEN = 8, TURNS = 1500 };
enum { SHAPE = 1, STORAGE = 6, SETTING = 11, NO_ACTION = 24 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

static const float slopes[ACTIONS] = {-0.5f, 0.0f, 0.5f};
static float seen[ROWS], after[ROWS];
static uint32_t actions[ROWS];

static double taught(uint64_t model, int turns) {
    ElisaLearnSuccessorPlan plan = {.block = STEPS, .passes = 1, .start = 1, .reset = 1};
    double loss = 0;
    for (int turn = 0; turn < turns; turn++)
        REQUIRE(elisa_learn_successor_predictor_learn(model, 0.01, &plan, seen, ROWS, actions, ROWS, after, ROWS, NULL, 0, NULL, 0,
                                                  NULL, 0, NULL, 0, &loss, 1) == 0);
    return loss;
}

/* The same lessons for a network in the caller's own arrays end in the same weights. */
static void beside(uint64_t model, const ElisaLearnSuccessorRule *rule) {
    static const uint64_t widths[2] = {1, HIDDEN};
    static const float catalog[2 * ACTIONS] = {1, -0.5f, 1, 0, 1, 0.5f};
    ElisaLearnSuccessorRule own = *rule;
    ElisaLearnSuccessorPlan plan = {.features = 1, .actions = ACTIONS, .block = STEPS, .passes = 1, .start = 1, .reset = 1};
    uint64_t length = elisa_learn_network_counts(2), *counts = calloc(length, sizeof *counts), place[4];
    REQUIRE(counts != NULL && elisa_learn_successor_describe(counts, length, BATCH, widths, 2, 2, 2) == 0);
    uint64_t size = elisa_learn_network_cells(counts, length);
    float *cells = calloc(size, sizeof *cells);
    double loss;
    own.eta = 0.01;
    REQUIRE(cells != NULL && elisa_learn_successor_begin(counts, length, cells, size, rule->dt, 3) == 0);
    for (int turn = 0; turn < 20; turn++)
        REQUIRE(elisa_learn_successor_learn(counts, length, cells, size, &own, &plan, seen, ROWS, actions, ROWS, after, ROWS, NULL, 0,
                                            NULL, 0, NULL, 0, catalog, 2 * ACTIONS, NULL, 0, &loss, 1) == 0);
    REQUIRE(taught(model, 20) == loss && elisa_learn_successor_predictor_lend(model, place, 4) == 0);
    REQUIRE(place[1] == length && place[3] == size);
    REQUIRE(memcmp((void *)(uintptr_t)place[0], counts, length * sizeof *counts) == 0);
    REQUIRE(memcmp((void *)(uintptr_t)place[2], cells, size * sizeof *cells) == 0);
    free(counts);
    free(cells);
}

int main(int count, char **values) {
    static const uint64_t hidden[1] = {HIDDEN}, every[ACTIONS] = {0, 1, 2}, unknown[1] = {ACTIONS};
    static const float between[1] = {0.25f};
    ElisaLearnSuccessorDesign design = {.batch = BATCH, .inputs = 1, .actions = ACTIONS, .features = 1, .seed = 3};
    ElisaLearnSuccessorRule rule = {.dt = 0.1, .tau_m = 0.1, .tau_r = 0.1, .momentum = 0.9, .second_decay = 0.999, .epsilon = 1e-8,
                                    .adam = 1};
    uint64_t model = 0, loaded = 0;
    double features[ACTIONS], again[ACTIONS];
    REQUIRE(count == 2);
    for (int row = 0; row < ROWS; row++) {
        seen[row] = (float)(row % BATCH) / 2 - 0.75f;
        actions[row] = (uint32_t)((row / BATCH + row) % ACTIONS + 1);
        after[row] = seen[row] + slopes[actions[row] - 1];
    }
    rule.dt = 0;
    REQUIRE(elisa_learn_successor_predictor_open(&design, &rule, hidden, 1, slopes, ACTIONS, &model, 1) == SETTING && model == 0);
    rule.dt = 0.1;
    REQUIRE(elisa_learn_successor_predictor_open(&design, &rule, hidden, 1, slopes, ACTIONS, &model, 1) == 0);
    beside(model, &rule);

    REQUIRE(taught(model, TURNS) < 1e-3);
    REQUIRE(elisa_learn_successor_predictor_rest(model) == 0 && elisa_learn_successor_predictor_observe(model, seen, ROWS) == 0);
    REQUIRE(elisa_learn_successor_predictor_expected(model, 0, every, ACTIONS, features, ACTIONS) == 0);
    for (int action = 0; action < ACTIONS; action++) REQUIRE(fabs(features[action] - seen[0] - slopes[action]) < 0.1);
    REQUIRE(elisa_learn_successor_predictor_expected_of(model, 0, between, 1, features, 1) == 0 && fabs(features[0] - seen[0] - 0.25) < 0.1);

    /* It comes back in the middle of its histories. */
    REQUIRE(elisa_learn_successor_predictor_save(model, values[1]) == 0 && elisa_learn_successor_predictor_load(values[1], &loaded, 1) == 0);
    REQUIRE(elisa_learn_successor_predictor_observe(model, seen, BATCH) == 0 && elisa_learn_successor_predictor_observe(loaded, seen, BATCH) == 0);
    REQUIRE(elisa_learn_successor_predictor_expected(model, 3, every, ACTIONS, features, ACTIONS) == 0);
    REQUIRE(elisa_learn_successor_predictor_expected(loaded, 3, every, ACTIONS, again, ACTIONS) == 0);
    REQUIRE(memcmp(features, again, sizeof features) == 0);

    /* It says what it was made with, and a model over its network goes on like it. */
    ElisaLearnSuccessorDesign made = {0};
    ElisaLearnSuccessorRule kept = {0};
    float described[ACTIONS];
    uint64_t place[4], copy = 0;
    REQUIRE(elisa_learn_successor_predictor_described(model) == ACTIONS && elisa_learn_successor_predictor_described(0) == 0);
    REQUIRE(elisa_learn_successor_predictor_describe(model, &made, &kept, described, ACTIONS - 1) == SHAPE);
    REQUIRE(elisa_learn_successor_predictor_describe(model, &made, &kept, described, ACTIONS) == 0);
    REQUIRE(memcmp(described, slopes, sizeof slopes) == 0 && made.batch == BATCH && made.inputs == 1 && made.actions == ACTIONS);
    REQUIRE(made.features == 1 && kept.dt == rule.dt && kept.adam == 1 && kept.epsilon == rule.epsilon && kept.eta == 0);
    REQUIRE(elisa_learn_successor_predictor_lend(model, place, 4) == 0);
    uint64_t *counts = (uint64_t *)(uintptr_t)place[0];
    float *cells = (float *)(uintptr_t)place[2];
    REQUIRE(elisa_learn_successor_predictor_over(&made, &kept, described, ACTIONS, counts, place[1], cells, place[3] - 1, &copy, 1) == SHAPE);
    REQUIRE(elisa_learn_successor_predictor_over(&made, &kept, described, 0, counts, place[1], cells, place[3], &copy, 1) == SHAPE);
    REQUIRE(elisa_learn_successor_predictor_over(&made, &kept, described, ACTIONS, counts, place[1], cells, place[3], &copy, 1) == 0);
    REQUIRE(taught(model, 3) == taught(copy, 3) && elisa_learn_successor_predictor_close(copy) == 0);

    REQUIRE(elisa_learn_successor_predictor_expected(model, 0, unknown, 1, features, 1) == NO_ACTION);
    REQUIRE(elisa_learn_successor_predictor_expected(model, BATCH, every, ACTIONS, features, ACTIONS) == SHAPE);
    REQUIRE(elisa_learn_successor_predictor_expected(model, 0, every, ACTIONS, features, 1) == SHAPE);
    REQUIRE(elisa_learn_successor_predictor_load("build/library_test/no_model", &loaded, 1) == STORAGE);
    REQUIRE(elisa_learn_successor_predictor_close(model) == 0 && elisa_learn_successor_predictor_close(loaded) == 0);
    puts("successor predictors: ok");
    return 0;
}
