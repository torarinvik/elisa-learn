/* Teaches one network to add in one context and to subtract in another without moving a weight, through the headers. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn_networks.h"
#include "elisa_learn_predictions.h"

enum { INPUTS = 2, HIDDEN = 32, LAYERS = 2, CONTEXTS = 3, READ = INPUTS + HIDDEN, ROWS = 32, BATCHES = 50, ALL = ROWS * BATCHES };
enum { SHAPE = 1, NONFINITE = 2, SETTING = 11, SQUARED = 0 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

static float drawn(uint32_t *state) {
    *state = *state * 1664525u + 1013904223u;
    return (float)(*state >> 16) / 32768.0f - 1.0f;
}

int main(void) {
    const uint64_t widths[LAYERS + 1] = {INPUTS, HIDDEN, 1}, activations[LAYERS] = {1, 0}, extras[LAYERS] = {0, 0};
    const uint64_t gated[LAYERS] = {0, 1}, backward[LAYERS] = {1, 0};
    const ElisaLearnGoal goal = {.aim = SQUARED, .weight = 1};
    ElisaLearnGoal wrong = goal;
    uint64_t counts[3 * LAYERS + 6];
    const size_t length = (size_t)elisa_learn_network_counts(LAYERS);
    static float inputs[ALL * INPUTS], targets[ALL], answers[ALL], gates[CONTEXTS * READ], untouched[CONTEXTS * READ];
    static uint32_t contexts[ALL];
    double losses[BATCHES], first = 0, last = 0;
    uint64_t place[2];
    uint32_t state = 9;
    size_t size;
    float *cells, *weights;
    REQUIRE(length == sizeof counts / sizeof *counts);
    REQUIRE(elisa_learn_network_describe(counts, length, ROWS, widths, LAYERS + 1, activations, LAYERS, extras, LAYERS, 0) == 0);
    size = (size_t)elisa_learn_network_cells(counts, length);
    cells = calloc(size, sizeof *cells);
    REQUIRE(cells != NULL && elisa_learn_network_begin(counts, length, cells, size, 4) == 0);
    REQUIRE(elisa_learn_network_place(counts, length, 0, 0, place, 2) == 0 && place[1] == INPUTS * HIDDEN);
    weights = malloc(place[1] * sizeof *weights);
    REQUIRE(weights != NULL);
    memcpy(weights, cells + place[0], place[1] * sizeof *weights);

    REQUIRE(elisa_learn_adapter_cells(counts, length, CONTEXTS) == CONTEXTS * READ);
    for (int gate = 0; gate < CONTEXTS * READ; ++gate) gates[gate] = untouched[gate] = 1;
    for (int lesson = 0; lesson < 60; ++lesson) {
        for (int row = 0; row < ALL; ++row) {
            const float x = drawn(&state), y = drawn(&state);
            contexts[row] = row % 2 == 0 ? 0 : 2;
            inputs[row * INPUTS] = x;
            inputs[row * INPUTS + 1] = y;
            targets[row] = 0.5f * (contexts[row] == 0 ? x + y : x - y);
        }
        REQUIRE(elisa_learn_adapter_fit(counts, length, cells, size, gates, CONTEXTS * READ, gated, LAYERS, contexts, ALL, (ElisaLearnGoal *)&goal,
                                        NULL, 0, inputs, ALL * INPUTS, targets, ALL, ROWS, 0.1, 1, losses, BATCHES) == 0);
        if (lesson == 0) first = losses[0];
        last = losses[BATCHES - 1];
    }
    REQUIRE(isfinite(first) && last < 0.05 * first);
    REQUIRE(memcmp(weights, cells + place[0], place[1] * sizeof *weights) == 0);
    /* The second context was never at hand: its rows of either layer's gates are as they were. */
    REQUIRE(memcmp(gates + INPUTS, untouched, INPUTS * sizeof *gates) == 0);
    REQUIRE(memcmp(gates + CONTEXTS * INPUTS + HIDDEN, untouched, HIDDEN * sizeof *gates) == 0);

    REQUIRE(elisa_learn_adapter_predict(counts, length, cells, size, gates, CONTEXTS * READ, gated, LAYERS, contexts, ALL, inputs,
                                        ALL * INPUTS, 1, answers, ALL) == 0);
    for (int row = 0; row < ALL; ++row) REQUIRE(fabsf(answers[row] - targets[row]) < 0.5f);
    contexts[0] = CONTEXTS;
    REQUIRE(elisa_learn_adapter_predict(counts, length, cells, size, gates, CONTEXTS * READ, gated, LAYERS, contexts, ALL, inputs,
                                        ALL * INPUTS, 1, answers, ALL) == SHAPE);
    contexts[0] = 0;
    REQUIRE(elisa_learn_adapter_predict(counts, length, cells, size, gates, CONTEXTS * READ, backward, LAYERS, contexts, ALL, inputs,
                                        ALL * INPUTS, 1, answers, ALL) == SETTING);
    wrong.aim = 9;
    REQUIRE(elisa_learn_adapter_fit(counts, length, cells, size, gates, CONTEXTS * READ, gated, LAYERS, contexts, ALL, &wrong, NULL, 0,
                                    inputs, ALL * INPUTS, targets, ALL, ROWS, 0.1, 1, losses, BATCHES) == SETTING);
    inputs[0] = NAN;
    REQUIRE(elisa_learn_adapter_fit(counts, length, cells, size, gates, CONTEXTS * READ, gated, LAYERS, contexts, ALL, (ElisaLearnGoal *)&goal, NULL, 0,
                                    inputs, ALL * INPUTS, targets, ALL, ROWS, 0.1, 1, losses, BATCHES) == NONFINITE);
    free(cells);
    free(weights);
    puts("adapters: ok");
    return 0;
}
