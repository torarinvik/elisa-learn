/* Teaches one network to add in one context and to subtract in another without moving a weight, through the headers. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn_credit.h"
#include "elisa_learn_networks.h"
#include "elisa_learn_predictions.h"

enum { INPUTS = 2, HIDDEN = 32, LAYERS = 2, CONTEXTS = 3, READ = INPUTS + HIDDEN, ROWS = 32, BATCHES = 50, ALL = ROWS * BATCHES };
enum { SHAPE = 1, NONFINITE = 2, STORAGE = 6, SETTING = 11, SQUARED = 0 };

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

static float inputs[ALL * INPUTS], targets[ALL], answers[ALL];
static uint32_t contexts[ALL];

/* Gates of the library's on the second layer learn as those of the caller's do, in one call and in steps, and go on from a file. */
static void gates_owned(uint64_t *counts, size_t length, float *cells, size_t size) {
    const char *file = "build/library_test/fitting";
    const uint64_t second = 1, beyond = LAYERS;
    const ElisaLearnGoal goal = {.aim = SQUARED, .weight = 1};
    const ElisaLearnCreditBlock block = {.dt = 1, .tau_m = 1, .tau_r = 1, .steps = 1, .rows = ROWS, .fresh = 1};
    static float gates[CONTEXTS * READ], expected[ALL], drawn_gates[ROWS * READ], asked[ROWS * READ], rates[ROWS * (HIDDEN + 1)];
    float gradients[(INPUTS + 1) * HIDDEN + HIDDEN + 1] = {0}, signals[ROWS];
    const size_t weights = sizeof gradients / sizeof *gradients;
    uint64_t fitting = 0, loaded = 0, place[6], finished = 9;
    double losses[BATCHES], other[BATCHES];
    float *own;
    REQUIRE(elisa_learn_fitting_open(counts, length, 0, &second, 1, &fitting, 1) == SETTING && fitting == 0);
    REQUIRE(elisa_learn_fitting_open(counts, length, CONTEXTS, &beyond, 1, &fitting, 1) == SETTING && fitting == 0);
    REQUIRE(elisa_learn_fitting_open(counts, length, CONTEXTS, &second, 1, &fitting, 1) == 0);
    REQUIRE(elisa_learn_fitting_lend(fitting, place, 6) == 0 && place[1] == CONTEXTS * HIDDEN && place[3] == 1 && place[5] == LAYERS);
    own = (float *)(uintptr_t)place[0];
    REQUIRE(own[0] == 1 && *(uint64_t *)(uintptr_t)place[2] == 1 && ((uint64_t *)(uintptr_t)place[4])[1] == HIDDEN);
    for (int gate = 0; gate < CONTEXTS * READ; ++gate) gates[gate] = 1;
    REQUIRE(elisa_learn_fitting_fit(fitting, counts, length, cells, size, contexts, ALL, (ElisaLearnGoal *)&goal, NULL, 0, inputs, ALL * INPUTS,
                                    targets, ALL, ROWS, 0.1, 1, losses, BATCHES, &finished, 1) == 0 && finished == BATCHES);
    REQUIRE(elisa_learn_adapter_fit(counts, length, cells, size, gates, CONTEXTS * READ, &second, 1, contexts, ALL, (ElisaLearnGoal *)&goal,
                                    NULL, 0, inputs, ALL * INPUTS, targets, ALL, ROWS, 0.1, 1, other, BATCHES) == 0);
    REQUIRE(memcmp(losses, other, sizeof losses) == 0 && memcmp(own, gates + CONTEXTS * INPUTS, CONTEXTS * HIDDEN * sizeof *own) == 0);
    REQUIRE(elisa_learn_fitting_predict(fitting, counts, length, cells, size, contexts, ALL, inputs, ALL * INPUTS, 1, answers, ALL) == 0);
    REQUIRE(elisa_learn_adapter_predict(counts, length, cells, size, gates, CONTEXTS * READ, &second, 1, contexts, ALL, inputs,
                                        ALL * INPUTS, 1, expected, ALL) == 0 && memcmp(answers, expected, sizeof answers) == 0);

    /* The gates of the first layer are open, and those gathered are the context's. */
    REQUIRE(elisa_learn_fitting_adapt(fitting, asked, ROWS * READ, 1, 0.1) == SHAPE);
    REQUIRE(elisa_learn_fitting_save(fitting, file) == 0 && elisa_learn_fitting_load(file, &loaded, 1) == 0);
    REQUIRE(elisa_learn_fitting_gather(loaded, contexts, ROWS, drawn_gates, ROWS * READ) == 0 && drawn_gates[0] == 1);
    REQUIRE(memcmp(drawn_gates + ROWS * INPUTS + HIDDEN, own + contexts[1] * HIDDEN, HIDDEN * sizeof *own) == 0);
    REQUIRE(elisa_learn_credit_run(counts, length, cells, size, (ElisaLearnCreditBlock *)&block, inputs, ROWS * INPUTS, NULL, 0,
                                   drawn_gates, ROWS * READ, rates, ROWS * (HIDDEN + 1)) == 0);
    for (int row = 0; row < ROWS; ++row) signals[row] = targets[row] - rates[ROWS * HIDDEN + row];
    REQUIRE(elisa_learn_credit_reverse(counts, length, cells, size, (ElisaLearnCreditBlock *)&block, inputs, ROWS * INPUTS, NULL, 0,
                                       drawn_gates, ROWS * READ, rates, ROWS * (HIDDEN + 1), signals, ROWS, gradients, weights, NULL, 0,
                                       asked, ROWS * READ) == 0);
    REQUIRE(elisa_learn_fitting_adapt(loaded, asked, ROWS * READ, 1, 0.1) == 0);
    REQUIRE(elisa_learn_fitting_fit(fitting, counts, length, cells, size, contexts, ROWS, (ElisaLearnGoal *)&goal, NULL, 0, inputs, ROWS * INPUTS,
                                    targets, ROWS, ROWS, 0.1, 1, losses, 1, &finished, 1) == 0 && finished == 1);
    REQUIRE(elisa_learn_fitting_lend(loaded, place, 6) == 0);
    for (int gate = 0; gate < CONTEXTS * HIDDEN; ++gate) REQUIRE(fabsf(((float *)(uintptr_t)place[0])[gate] - own[gate]) < 1e-5f);

    /* The unseen context starts from another, and what does not fit moves nothing. */
    REQUIRE(own[HIDDEN] == 1 && elisa_learn_fitting_start(fitting, 2, 1) == 0 && memcmp(own + HIDDEN, own + 2 * HIDDEN, HIDDEN * sizeof *own) == 0);
    REQUIRE(elisa_learn_fitting_start(fitting, CONTEXTS, 1) == SHAPE && elisa_learn_fitting_gather(fitting, contexts, ROWS, drawn_gates, 3) == SHAPE);
    REQUIRE(elisa_learn_fitting_load("build/library_test/no_fitting", &loaded, 1) == STORAGE && elisa_learn_fitting_lend(0, place, 6) == SHAPE);
    REQUIRE(elisa_learn_fitting_close(fitting) == 0 && elisa_learn_fitting_close(loaded) == 0 && elisa_learn_fitting_close(0) == 0);
}

int main(void) {
    const uint64_t widths[LAYERS + 1] = {INPUTS, HIDDEN, 1}, activations[LAYERS] = {1, 0}, extras[LAYERS] = {0, 0};
    const uint64_t gated[LAYERS] = {0, 1}, backward[LAYERS] = {1, 0};
    const ElisaLearnGoal goal = {.aim = SQUARED, .weight = 1};
    ElisaLearnGoal wrong = goal;
    uint64_t counts[3 * LAYERS + 6];
    const size_t length = (size_t)elisa_learn_network_counts(LAYERS);
    static float gates[CONTEXTS * READ], untouched[CONTEXTS * READ];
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
    gates_owned(counts, length, cells, size);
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
