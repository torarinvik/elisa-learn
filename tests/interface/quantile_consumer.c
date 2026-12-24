/* Learns how reward may turn out for two actions, one safe and one risky, and chooses by all outcomes or by the worst. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_networks.h"
#include "elisa_learn_policies.h"

enum { INPUTS = 1, HIDDEN = 16, ACTIONS = 2, QUANTILES = 10, LAYERS = 2, ROWS = 32, STEPS = 1500, DRAWS = 627 };
enum { SHAPE = 1, NONFINITE = 2, SETTING = 11, LENGTH = 5 + 3 * LAYERS + 1 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

typedef struct {
    uint64_t counts[LENGTH], slow_counts[LENGTH];
    float *cells, *slow_cells;
    size_t size, slow_size;
    double draws[DRAWS];
} Critic;

#define NETWORK(critic) (critic).counts, LENGTH, (critic).cells, (critic).size
#define SLOW(critic) (critic).slow_counts, LENGTH, (critic).slow_cells, (critic).slow_size

static uint32_t state = 7;

static float drawn(void) {
    state = state * 1664525u + 1013904223u;
    return (float)(state >> 8) / 16777216.0f;
}

static Critic begun(void) {
    const uint64_t widths[LAYERS + 1] = {INPUTS, HIDDEN, ACTIONS * QUANTILES}, activations[LAYERS] = {1, 0}, extras[LAYERS] = {0, 0};
    Critic critic;
    REQUIRE(elisa_learn_network_counts(LAYERS) == LENGTH);
    /* Adam keeps two moments of every gradient. */
    REQUIRE(elisa_learn_network_describe(critic.counts, LENGTH, 1, widths, LAYERS + 1, activations, LAYERS, extras, LAYERS, 2) == 0);
    /* The network that follows learns nothing, and keeps none. */
    REQUIRE(elisa_learn_network_describe(critic.slow_counts, LENGTH, 1, widths, LAYERS + 1, activations, LAYERS, extras, LAYERS, 0) == 0);
    critic.size = (size_t)elisa_learn_network_cells(critic.counts, LENGTH);
    critic.slow_size = (size_t)elisa_learn_network_cells(critic.slow_counts, LENGTH);
    REQUIRE(critic.slow_size < critic.size);
    critic.cells = calloc(critic.size, sizeof *critic.cells);
    critic.slow_cells = calloc(critic.slow_size, sizeof *critic.slow_cells);
    REQUIRE(critic.cells != NULL && critic.slow_cells != NULL);
    REQUIRE(elisa_learn_network_begin(critic.counts, LENGTH, critic.cells, critic.size, 5) == 0);
    REQUIRE(elisa_learn_quantile_begin(NETWORK(critic), SLOW(critic), critic.draws, DRAWS - 1, 1) == SHAPE);
    REQUIRE(elisa_learn_quantile_begin(NETWORK(critic), SLOW(critic), critic.draws, DRAWS, 1) == 0);
    REQUIRE(memcmp(critic.cells, critic.slow_cells, INPUTS * HIDDEN * sizeof *critic.cells) == 0);
    return critic;
}

int main(void) {
    REQUIRE(elisa_learn_abi_version() == 1);
    ElisaLearnQuantileAims aims = {.discount = 0.5, .low = 0, .high = 1, .knee = 0.1, .pace = 0.05, .actions = ACTIONS};
    const ElisaLearnRolloutRule rule = {.dt = 1, .tau_m = 1, .tau_r = 1, .eta = 0.005, .momentum = 0.9, .second_decay = 0.999,
                                        .epsilon = 1e-8, .adam = 1};
    Critic critic = begun();
    float seen[ROWS], rewards[ROWS], values[ROWS * ACTIONS];
    uint32_t taken[ROWS], ended[ROWS];
    double loss;
#define LEARN(rewarded, next, count)                                                                                              \
    elisa_learn_quantile_learn(NETWORK(critic), SLOW(critic), &aims, (ElisaLearnRolloutRule *)&rule, seen, ROWS, taken, ROWS, rewarded, \
                               ROWS, seen, ROWS, ended, ROWS, NULL, 0, next, count, &loss, 1)
    for (int step = 0; step < STEPS; step++) {
        for (int row = 0; row < ROWS; row++) {
            seen[row] = 1;
            taken[row] = drawn() < 0.5f;
            /* The safe action pays 0.4, and the risky one mostly 1 but now and then -2. */
            rewards[row] = taken[row] == 0 ? 0.4f : drawn() < 0.85f ? 1.0f : -2.0f;
            ended[row] = 1;
        }
        REQUIRE(LEARN(rewards, NULL, 0) == 0 && loss >= 0);
    }

    /* On average the risky action is better, and in the worst tenth of the outcomes it is far worse. */
    uint32_t chosen[ROWS];
    REQUIRE(elisa_learn_quantile_values(NETWORK(critic), &aims, seen, ROWS, values, ROWS * ACTIONS) == 0);
    REQUIRE(fabsf(values[0] - 0.4f) < 0.1f && fabsf(values[1] - 0.55f) < 0.2f);
    REQUIRE(elisa_learn_quantile_choose(NETWORK(critic), critic.draws, DRAWS, &aims, 0, seen, ROWS, chosen, ROWS) == 0);
    REQUIRE(chosen[0] == 1 && chosen[ROWS - 1] == 1);
    aims.high = 0.1;
    REQUIRE(elisa_learn_quantile_values(NETWORK(critic), &aims, seen, ROWS, values, ROWS * ACTIONS) == 0 && values[1] < -1);
    REQUIRE(elisa_learn_quantile_choose(NETWORK(critic), critic.draws, DRAWS, &aims, 0, seen, ROWS, chosen, ROWS) == 0 && chosen[0] == 0);
    /* Exploring tries both. */
    int risky = 0;
    REQUIRE(elisa_learn_quantile_choose(NETWORK(critic), critic.draws, DRAWS, &aims, 1, seen, ROWS, chosen, ROWS) == 0);
    for (int row = 0; row < ROWS; row++) risky += chosen[row] == 1;
    REQUIRE(risky > 4 && risky < ROWS - 4);

    /* Two batches in one call teach what they do in two. */
    Critic other = critic;
    double both[2], each;
    other.cells = malloc(critic.size * sizeof *other.cells);
    other.slow_cells = malloc(critic.slow_size * sizeof *other.slow_cells);
    REQUIRE(other.cells != NULL && other.slow_cells != NULL);
    memcpy(other.cells, critic.cells, critic.size * sizeof *other.cells);
    memcpy(other.slow_cells, critic.slow_cells, critic.slow_size * sizeof *other.slow_cells);
#define LEARN_FROM(critic, first, rows, losses, batches)                                                                          \
    elisa_learn_quantile_learn(NETWORK(critic), SLOW(critic), &aims, (ElisaLearnRolloutRule *)&rule, seen + (first), rows,         \
                               taken + (first), rows, rewards + (first), rows, seen + (first), rows, ended + (first), rows, NULL, 0, \
                               NULL, 0, losses, batches)
    REQUIRE(LEARN_FROM(critic, 0, ROWS, both, 2) == 0);
    REQUIRE(LEARN_FROM(other, 0, ROWS / 2, &each, 1) == 0 && each == both[0]);
    REQUIRE(LEARN_FROM(other, ROWS / 2, ROWS / 2, &each, 1) == 0 && each == both[1]);
    REQUIRE(memcmp(critic.cells, other.cells, critic.size * sizeof *other.cells) == 0);
    REQUIRE(memcmp(critic.slow_cells, other.slow_cells, critic.slow_size * sizeof *other.slow_cells) == 0);
    REQUIRE(LEARN_FROM(critic, 0, ROWS - 1, both, 2) == SHAPE);
    free(other.cells);
    free(other.slow_cells);

    /* What is refused leaves the weights as they were. */
    float *before = malloc(critic.size * sizeof *before);
    REQUIRE(before != NULL);
    memcpy(before, critic.cells, critic.size * sizeof *before);
    aims.actions = 3;
    REQUIRE(LEARN(rewards, NULL, 0) == SHAPE);
    aims.actions = ACTIONS;
    REQUIRE(LEARN(rewards, taken, ROWS - 1) == SHAPE);
    taken[3] = ACTIONS;
    REQUIRE(LEARN(rewards, NULL, 0) == SHAPE);
    aims.knee = 0;
    REQUIRE(LEARN(rewards, NULL, 0) == SETTING);
    REQUIRE(memcmp(before, critic.cells, INPUTS * HIDDEN * sizeof *before) == 0);
    aims.knee = 0.1;
    taken[3] = 0;
    /* A network that has diverged has no quantiles to learn from. Its last layer's weights are part 0 of layer 1. */
    uint64_t place[2];
    REQUIRE(elisa_learn_network_place(critic.counts, LENGTH, 1, 0, place, 2) == 0);
    critic.cells[place[0]] = NAN;
    REQUIRE(LEARN(rewards, NULL, 0) == NONFINITE);
    free(before);
    free(critic.cells);
    free(critic.slow_cells);
    return 0;
}
