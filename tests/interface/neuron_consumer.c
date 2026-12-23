/* Lets neurons learn as freely as their gradients agree, and finds how far back they matter, through the headers. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn_credit.h"
#include "elisa_learn_networks.h"

enum { INPUTS = 3, NEURONS = 2, BATCH = 4, PARAMETERS = (INPUTS + 1) * NEURONS, COUNTS = 9 };
enum { STEPS = 20, ROWS = STEPS * BATCH, CANDIDATES = 4, PLASTIC = 8 };
enum { SHAPE = 1, FORMAT = 7, SETTING = 11, OWN_SETTING = 40 };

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

/* The gradients of the first neuron always point the same way, and those of the second anywhere. */
static void weighed(const uint64_t *counts, float *cells, size_t size) {
    ElisaLearnNeuronRule rule = {.rate = 0.1, .least = 0.1, .full = 0.3};
    float averages[PARAMETERS + NEURONS] = {0}, gradients[PARAMETERS];
    double track[2] = {0};
    uint64_t place[2];
    uint32_t state = 3;
    REQUIRE(elisa_learn_neurons_cells(counts, COUNTS) == PARAMETERS + NEURONS);
    REQUIRE(elisa_learn_network_place(counts, COUNTS, 0, 14, place, 2) == 0 && place[1] == PARAMETERS);
    for (int lesson = 0; lesson < 200; ++lesson) {
        for (int index = 0; index < PARAMETERS; ++index) {
            const int neuron = index < INPUTS * NEURONS ? index / INPUTS : index - INPUTS * NEURONS;
            gradients[index] = neuron == 0 ? 0.5f : drawn(&state);
        }
        REQUIRE(elisa_learn_neurons_weigh((uint64_t *)counts, COUNTS, cells, size, averages, PARAMETERS + NEURONS, track, 2,
                                          &rule, gradients, PARAMETERS) == 0);
        if (lesson < 4) REQUIRE(cells[place[0] + INPUTS] == 1.0f);
    }
    REQUIRE(track[0] == 200);
    for (int weight = 0; weight < INPUTS; ++weight) {
        REQUIRE(cells[place[0] + weight] > 0.99f);
        REQUIRE(cells[place[0] + INPUTS + weight] < 0.3f && cells[place[0] + INPUTS + weight] >= 0.1f);
    }
    REQUIRE(elisa_learn_neurons_weigh((uint64_t *)counts, COUNTS, cells, size, averages, PARAMETERS + NEURONS, track, 2,
                                      &rule, gradients, PARAMETERS - 1) == SHAPE);
    rule.rate = 1;
    REQUIRE(elisa_learn_neurons_weigh((uint64_t *)counts, COUNTS, cells, size, averages, PARAMETERS + NEURONS, track, 2,
                                      &rule, gradients, PARAMETERS) == SETTING);
}

/* What is asked of the first neuron goes by what it does now, and of the second by what it did before as well. */
static void timed(const uint64_t *counts) {
    const float candidates[CANDIDATES] = {0.0f, 0.5f, 0.8f, 0.95f}, impossible[CANDIDATES] = {2.0f};
    float rates[ROWS * NEURONS], signals[ROWS * NEURONS], decays[NEURONS];
    double explained[2 * NEURONS * CANDIDATES] = {0};
    uint32_t state = 5;
    for (int block = 0; block < 20; ++block) {
        for (int row = 0; row < ROWS; ++row) {
            rates[row * NEURONS] = drawn(&state);
            rates[row * NEURONS + 1] = drawn(&state);
            signals[row * NEURONS] = rates[row * NEURONS];
            signals[row * NEURONS + 1] = rates[row * NEURONS + 1] + (row < BATCH ? 0 : 0.8f * signals[(row - BATCH) * NEURONS + 1]);
        }
        REQUIRE(elisa_learn_neurons_decays(counts, COUNTS, candidates, CANDIDATES, explained, 2 * NEURONS * CANDIDATES,
                                           0.95, rates, ROWS * NEURONS, signals, ROWS * NEURONS, decays, NEURONS) == 0);
    }
    REQUIRE(decays[0] == 0.0f && decays[1] == 0.8f);
    REQUIRE(elisa_learn_neurons_decays(counts, COUNTS, candidates, CANDIDATES, explained, 2 * NEURONS * CANDIDATES, 1.0,
                                       rates, ROWS * NEURONS, signals, ROWS * NEURONS, decays, NEURONS) == SETTING);
    REQUIRE(elisa_learn_neurons_decays(counts, COUNTS, impossible, CANDIDATES, explained, 2 * NEURONS * CANDIDATES, 0.95,
                                       rates, ROWS * NEURONS, signals, ROWS * NEURONS, decays, NEURONS) == SETTING);
    REQUIRE(elisa_learn_neurons_decays(counts, COUNTS, candidates, CANDIDATES, explained, 2 * NEURONS * CANDIDATES, 0.95,
                                       rates, ROWS * NEURONS, signals, ROWS, decays, NEURONS) == SHAPE);
}

/* The library remembers the same itself, and goes on from a file as if it had never stopped. */
static void remembered(const uint64_t *counts, const char *path) {
    const float candidates[CANDIDATES] = {0.0f, 0.5f, 0.8f, 0.95f}, impossible[CANDIDATES] = {2.0f};
    const uint64_t widths[1] = {NEURONS};
    float rates[ROWS * NEURONS], signals[ROWS * NEURONS], decays[NEURONS], own[NEURONS];
    double explained[2 * NEURONS * CANDIDATES] = {0};
    uint64_t reach = 0;
    uint32_t state = 9;
    REQUIRE(elisa_learn_reach_open(NEURONS, impossible, CANDIDATES, 0.9, &reach, 1) == OWN_SETTING);
    REQUIRE(elisa_learn_reach_open(NEURONS, candidates, CANDIDATES, 1.0, &reach, 1) == OWN_SETTING);
    REQUIRE(elisa_learn_reach_open(0, candidates, CANDIDATES, 0.9, &reach, 1) == SHAPE && reach == 0);
    REQUIRE(elisa_learn_reach_open(NEURONS, candidates, CANDIDATES, 0.9, &reach, 1) == 0 && elisa_learn_reach_neurons(reach) == NEURONS);
    for (int block = 0; block < 12; ++block) {
        for (int place = 0; place < ROWS * NEURONS; ++place) {
            rates[place] = drawn(&state);
            signals[place] = drawn(&state);
        }
        REQUIRE(elisa_learn_neurons_decays(counts, COUNTS, candidates, CANDIDATES, explained, 2 * NEURONS * CANDIDATES,
                                           0.9, rates, ROWS * NEURONS, signals, ROWS * NEURONS, decays, NEURONS) == 0);
        REQUIRE(elisa_learn_reach_choose(reach, widths, 1, BATCH, rates, ROWS * NEURONS, signals, ROWS * NEURONS, own, NEURONS) == 0);
        for (int neuron = 0; neuron < NEURONS; ++neuron) REQUIRE(own[neuron] == decays[neuron]);
        if (block == 5) {
            uint64_t kept = 0;
            REQUIRE(elisa_learn_reach_save(reach, path) == 0 && elisa_learn_reach_load(path, &kept, 1) == 0);
            REQUIRE(elisa_learn_reach_close(reach) == 0);
            reach = kept;
        }
    }
    REQUIRE(elisa_learn_reach_choose(reach, widths, 1, BATCH, rates, ROWS, signals, ROWS * NEURONS, own, NEURONS) == SHAPE);
    REQUIRE(elisa_learn_reach_choose(reach, widths, 1, BATCH, rates, ROWS * NEURONS, signals, ROWS * NEURONS, own, 1) == SHAPE);
    FILE *file = fopen(path, "r+b");
    REQUIRE(file != NULL && fputc('X', file) == 'X' && fclose(file) == 0);
    REQUIRE(elisa_learn_reach_load(path, &reach, 1) == FORMAT);
    REQUIRE(elisa_learn_reach_close(reach) == 0 && elisa_learn_reach_close(0) == 0);
}

/* The library's own pace sets the same shares as arrays of this program, also after it went through a file. */
static void paced(const uint64_t *counts, float *cells, size_t size, const char *path) {
    const ElisaLearnNeuronRule rule = {.rate = 0.1, .least = 0.1, .full = 0.3};
    float averages[PARAMETERS + NEURONS] = {0}, gradients[PARAMETERS], shares[PARAMETERS];
    double track[2] = {0};
    uint64_t place[2], pace = 0;
    uint32_t state = 21;
    REQUIRE(elisa_learn_network_place(counts, COUNTS, 0, 14, place, 2) == 0);
    REQUIRE(elisa_learn_pace_open(NEURONS, PARAMETERS, 1.0, 0.1, 0.3, &pace, 1) == OWN_SETTING);
    REQUIRE(elisa_learn_pace_open(0, PARAMETERS, 0.1, 0.1, 0.3, &pace, 1) == SHAPE && pace == 0);
    REQUIRE(elisa_learn_pace_open(NEURONS, PARAMETERS, 0.1, 0.1, 0.3, &pace, 1) == 0);
    REQUIRE(elisa_learn_pace_neurons(pace) == NEURONS && elisa_learn_pace_parameters(pace) == PARAMETERS);
    for (int lesson = 0; lesson < 60; ++lesson) {
        for (int index = 0; index < PARAMETERS; ++index) gradients[index] = 0.3f + drawn(&state);
        REQUIRE(elisa_learn_neurons_weigh((uint64_t *)counts, COUNTS, cells, size, averages, PARAMETERS + NEURONS, track, 2,
                                          &rule, gradients, PARAMETERS) == 0);
        memcpy(shares, cells + place[0], sizeof shares);
        REQUIRE(elisa_learn_pace_weigh(pace, (uint64_t *)counts, COUNTS, cells, size, gradients, PARAMETERS) == 0);
        REQUIRE(memcmp(shares, cells + place[0], sizeof shares) == 0);
        if (lesson == 30) {
            uint64_t kept = 0;
            REQUIRE(elisa_learn_pace_save(pace, path) == 0 && elisa_learn_pace_load(path, &kept, 1) == 0);
            REQUIRE(elisa_learn_pace_close(pace) == 0);
            pace = kept;
        }
    }
    REQUIRE(elisa_learn_pace_weigh(pace, (uint64_t *)counts, COUNTS, cells, size, gradients, PARAMETERS - 1) == SHAPE);
    REQUIRE(elisa_learn_reach_load(path, &pace, 1) == FORMAT);
    REQUIRE(elisa_learn_pace_close(pace) == 0 && elisa_learn_pace_close(0) == 0 && elisa_learn_pace_neurons(0) == 0);
}

int main(int count, char **arguments) {
    const uint64_t widths[2] = {INPUTS, NEURONS}, activations[1] = {0}, extras[1] = {PLASTIC};
    uint64_t counts[COUNTS];
    size_t size;
    float *cells;
    REQUIRE(elisa_learn_network_counts(1) == COUNTS);
    REQUIRE(elisa_learn_network_describe(counts, COUNTS, BATCH, widths, 2, activations, 1, extras, 1, 0) == 0);
    size = (size_t)elisa_learn_network_cells(counts, COUNTS);
    cells = calloc(size, sizeof *cells);
    REQUIRE(cells != NULL && elisa_learn_network_begin(counts, COUNTS, cells, size, 1) == 0);
    weighed(counts, cells, size);
    timed(counts);
    REQUIRE(count == 2);
    remembered(counts, arguments[1]);
    paced(counts, cells, size, arguments[1]);
    free(cells);
    puts("neurons: ok");
    return 0;
}
