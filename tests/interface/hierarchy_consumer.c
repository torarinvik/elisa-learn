/* Explains what it sees, and lets a layer grow and shrink, through the headers alone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_networks.h"
#include "elisa_learn_predictions.h"

enum { SENSORS = 6, CAUSES = 2, ROWS = 32, LEVELS = 2, COUNTS = LEVELS + 2 };
enum { INPUTS = 2, FEW = 2, MOST = 12, BATCH = 16, STEPS = 4, FRAMES = STEPS * BATCH, LAYERS = 2 };
enum { SHAPE = 1, STORAGE = 6, FORMAT = 7, SETTING = 11, UNSEEN = 30 };
enum { STAY, KEEP, GROW };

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

static const float *part(const uint64_t *counts, const float *cells, uint64_t level, uint64_t number, uint64_t expected) {
    uint64_t place[2];
    REQUIRE(elisa_learn_hierarchy_place(counts, COUNTS, level, number, place, 2) == 0 && place[1] == expected);
    return cells + place[0];
}

/* Two causes, each behind three sensors, of which one sees little but noise. */
static void explained(const char *path) {
    const uint64_t widths[LEVELS] = {SENSORS, CAUSES};
    ElisaLearnHierarchyRule rule = {.prior = 1, .eta = 0.1, .spread_rate = 0.05, .floor = 1e-3};
    uint64_t counts[COUNTS], copied_counts[COUNTS], lengths[2];
    uint32_t state = 5;
    float rows[ROWS * SENSORS], completed[ROWS * SENSORS], causes[CAUSES] = {1, -1}, guess[SENSORS], *cells, *copy;
    double misses = 0;
    size_t size;
    REQUIRE(elisa_learn_hierarchy_describe(counts, COUNTS, ROWS, widths, LEVELS) == 0);
    size = (size_t)elisa_learn_hierarchy_cells(counts, COUNTS);
    cells = calloc(size, sizeof *cells);
    copy = calloc(size, sizeof *copy);
    REQUIRE(size != 0 && cells != NULL && copy != NULL);
    REQUIRE(elisa_learn_hierarchy_begin(counts, COUNTS, cells, size, 1.0, 0) == 0);
    for (int lesson = 0; lesson < 300; ++lesson) {
        for (int row = 0; row < ROWS; ++row) {
            const float left = drawn(&state), right = drawn(&state);
            for (int sensor = 0; sensor < SENSORS; ++sensor) rows[row * SENSORS + sensor] = sensor < 3 ? left : right;
            rows[row * SENSORS + 5] = 2 * drawn(&state);
        }
        REQUIRE(elisa_learn_hierarchy_see(counts, COUNTS, cells, size, &rule, rows, ROWS * SENSORS, 50, 1) == 0);
        REQUIRE(elisa_learn_hierarchy_learn(counts, COUNTS, cells, size, &rule) == 0);
    }
    {
        const float *variance = part(counts, cells, 0, 2, SENSORS);
        for (int sensor = 0; sensor < 5; ++sensor) REQUIRE(variance[sensor] < 0.2f * variance[5]);
    }
    /* One sensor of each cause is enough to tell what the others would have seen. */
    for (int row = 0; row < ROWS; ++row)
        for (int sensor = 0; sensor < SENSORS; ++sensor)
            if (sensor % 3 != 0) rows[row * SENSORS + sensor] = NAN;
    REQUIRE(elisa_learn_hierarchy_see(counts, COUNTS, cells, size, &rule, rows, ROWS * SENSORS, 50, 1) == 0);
    REQUIRE(elisa_learn_hierarchy_complete(counts, COUNTS, cells, size, completed, ROWS * SENSORS) == 0);
    for (int row = 0; row < ROWS; ++row) {
        REQUIRE(completed[row * SENSORS] == rows[row * SENSORS]);
        misses += fabs(completed[row * SENSORS + 1] - completed[row * SENSORS]) / ROWS;
    }
    REQUIRE(misses < 0.25);
    REQUIRE(isfinite(part(counts, cells, 1, 5, ROWS * LEVELS)[0]) && part(counts, cells, 1, 0, 0) != NULL);

    REQUIRE(elisa_learn_hierarchy_save(counts, COUNTS, cells, size, path) == 0);
    REQUIRE(elisa_learn_hierarchy_saved(path, lengths, 2) == 0 && lengths[0] == COUNTS && lengths[1] == size);
    REQUIRE(elisa_learn_hierarchy_load(copied_counts, COUNTS, copy, size, path) == 0);
    REQUIRE(memcmp(counts, copied_counts, sizeof counts) == 0 && memcmp(cells, copy, size * sizeof *cells) == 0);
    REQUIRE(elisa_learn_hierarchy_load(copied_counts, COUNTS, copy, size - 1, path) == FORMAT);
    REQUIRE(elisa_learn_hierarchy_saved("build/library_test/none", lengths, 2) == STORAGE);

    /* One that the library owns reads the same file, and explains any number of rows. */
    {
        ElisaLearnHierarchyRule gentle = {.prior = 1, .eta = 0.1, .spread_rate = 0.05, .floor = 1e-3};
        uint64_t own = 0, other = 0, numbers[2], sizes[LEVELS];
        float whole[ROWS * SENSORS], learned[SENSORS * CAUSES + 2 * SENSORS], after[SENSORS * CAUSES + 2 * SENSORS];
        const size_t all = sizeof learned / sizeof *learned;
        double precision[SENSORS];
        REQUIRE(elisa_learn_owned_hierarchy_open(widths, 1, 1, 0, &own, 1) == SHAPE && elisa_learn_owned_hierarchy_open(widths, LEVELS, 0, 0, &own, 1) == SETTING);
        REQUIRE(elisa_learn_owned_hierarchy_open(widths, LEVELS, 1, 0, &own, 1) == 0 && elisa_learn_owned_hierarchy_learn(own, &gentle) == UNSEEN);
        REQUIRE(elisa_learn_owned_hierarchy_counts(own, numbers, 2) == 0 && numbers[0] == LEVELS && numbers[1] == 0);
        REQUIRE(elisa_learn_owned_hierarchy_complete(own, whole, SENSORS) == UNSEEN);
        REQUIRE(elisa_learn_owned_hierarchy_load(path, &other, 1) == 0 && elisa_learn_owned_hierarchy_widths(other, sizes, LEVELS) == 0 && sizes[0] == SENSORS);
        REQUIRE(elisa_learn_owned_hierarchy_complete(other, whole, ROWS * SENSORS) == 0 && memcmp(whole, completed, sizeof whole) == 0);
        REQUIRE(elisa_learn_owned_hierarchy_learned(other, learned, all) == 0 && memcmp(learned, cells, sizeof learned) == 0);
        REQUIRE(elisa_learn_owned_hierarchy_take_over(own, learned, all) == 0 && elisa_learn_owned_hierarchy_take_over(own, learned, all - 1) == SHAPE);
        REQUIRE(elisa_learn_owned_hierarchy_precisions(own, 0, precision, SENSORS) == 0 && precision[5] < precision[0]);
        REQUIRE(elisa_learn_owned_hierarchy_precisions(own, 1, precision, CAUSES) == SHAPE);
        REQUIRE(elisa_learn_owned_hierarchy_see(own, &gentle, rows, ROWS * SENSORS - 1, 50, 1) == SHAPE);
        REQUIRE(elisa_learn_owned_hierarchy_see(own, &gentle, rows, SENSORS, 50, 1) == 0 && elisa_learn_owned_hierarchy_see(own, &gentle, rows, ROWS * SENSORS, 50, 0) == 0);
        REQUIRE(elisa_learn_owned_hierarchy_read(own, 1, 3, whole, ROWS * CAUSES) == 0 && memcmp(whole, part(counts, cells, 1, 3, ROWS * CAUSES), ROWS * CAUSES * sizeof *whole) == 0);
        REQUIRE(elisa_learn_owned_hierarchy_see(own, &gentle, rows, SENSORS, 0, 1) == SETTING);
        REQUIRE(elisa_learn_owned_hierarchy_counts(own, numbers, 2) == 0 && numbers[1] == ROWS);
        REQUIRE(elisa_learn_owned_hierarchy_close(other) == 0 && elisa_learn_owned_hierarchy_copy(own, &other, 1) == 0);
        REQUIRE(elisa_learn_owned_hierarchy_learn(own, &gentle) == 0 && elisa_learn_owned_hierarchy_learned(other, after, all) == 0);
        REQUIRE(memcmp(after, learned, sizeof after) == 0 && elisa_learn_owned_hierarchy_learned(own, after, all) == 0 && memcmp(after, learned, sizeof after) != 0);
        after[0] = INFINITY;
        REQUIRE(elisa_learn_owned_hierarchy_take_over(own, after, all) == SETTING);
        REQUIRE(elisa_learn_owned_hierarchy_predict(own, 1, causes, CAUSES, guess, SENSORS) == 0 && elisa_learn_owned_hierarchy_predict(own, 0, causes, CAUSES, guess, SENSORS) == SHAPE);
        REQUIRE(elisa_learn_owned_hierarchy_save(own, path) == 0 && elisa_learn_owned_hierarchy_save(0, path) == SHAPE);
        REQUIRE(elisa_learn_owned_hierarchy_close(own) == 0 && elisa_learn_owned_hierarchy_close(other) == 0 && elisa_learn_owned_hierarchy_close(0) == 0);
    }

    REQUIRE(elisa_learn_hierarchy_predict(counts, COUNTS, cells, size, 1, causes, CAUSES, guess, SENSORS) == 0);
    REQUIRE(elisa_learn_hierarchy_predict(counts, COUNTS, cells, size, 0, causes, CAUSES, guess, SENSORS) == SHAPE);
    REQUIRE(elisa_learn_hierarchy_see(counts, COUNTS, cells, size, &rule, rows, SENSORS, 50, 1) == SHAPE);
    rule.prior = 0;
    REQUIRE(elisa_learn_hierarchy_see(counts, COUNTS, cells, size, &rule, rows, ROWS * SENSORS, 50, 1) == SETTING);
    REQUIRE(elisa_learn_hierarchy_describe(counts, COUNTS, 0, widths, LEVELS) == SHAPE);
    free(cells);
    free(copy);
}

typedef struct {
    uint64_t *counts;
    float *cells;
    size_t length, size;
} Network;

#define NET(network) (network).counts, (network).length, (network).cells, (network).size

static Network made(uint64_t width) {
    const uint64_t widths[LAYERS + 1] = {INPUTS, width, 1}, activations[LAYERS] = {1, 0}, extras[LAYERS] = {8, 0};
    Network network = {.length = (size_t)elisa_learn_network_counts(LAYERS)};
    network.counts = calloc(network.length, sizeof *network.counts);
    REQUIRE(network.counts != NULL);
    REQUIRE(elisa_learn_network_describe(network.counts, network.length, BATCH, widths, LAYERS + 1, activations, LAYERS, extras, LAYERS, 2) == 0);
    network.size = (size_t)elisa_learn_network_cells(network.counts, network.length);
    network.cells = calloc(network.size, sizeof *network.cells);
    REQUIRE(network.cells != NULL && elisa_learn_network_begin(NET(network), 3) == 0);
    return network;
}

static void ended(Network network) {
    free(network.counts);
    free(network.cells);
}

static uint64_t width_of(Network network) { return network.counts[6]; }

/* A layer too small for what it has to learn grows until it does, and the answers stay as they were at each growth. */
static void sized(const char *path) {
    ElisaLearnCapacityRule rule = {.good = 0.002, .idle = 0.02, .gain = 0.05, .settle = 100, .least = 1, .most = MOST, .grow = 4};
    ElisaLearnNetworkRule step = {.dt = 1, .tau_m = 1, .tau_r = 1, .eta = 0.01, .momentum = 0.9, .second_decay = 0.999, .epsilon = 1e-8, .adam = 1};
    double state[18 + 2 * MOST], copy[18 + 2 * MOST], loss = 0;
    const size_t cells = (size_t)elisa_learn_capacity_cells(MOST);
    uint32_t seed = 7, kept[MOST];
    uint64_t change[2], grown = 0;
    float inputs[FRAMES * INPUTS], targets[FRAMES], before[FRAMES], after[FRAMES];
    Network network = made(FEW);
    REQUIRE(cells == sizeof state / sizeof *state && elisa_learn_capacity_begin(state, cells, &rule, FEW) == 0);
    for (int lesson = 0; lesson < 6000; ++lesson) {
        float missed;
        /* Each batch is shown for some steps, until the errors have come down to the first layer. */
        for (int row = 0; row < FRAMES; ++row) {
            const float x = row < BATCH ? drawn(&seed) : inputs[(row - BATCH) * INPUTS];
            const float y = row < BATCH ? drawn(&seed) : inputs[(row - BATCH) * INPUTS + 1];
            inputs[row * INPUTS] = x;
            inputs[row * INPUTS + 1] = y;
            targets[row] = sinf(3 * x) * y;
        }
        REQUIRE(elisa_learn_network_train(NET(network), &step, inputs, FRAMES * INPUTS, targets, FRAMES, &loss, 1) == 0);
        missed = (float)loss;
        REQUIRE(elisa_learn_capacity_observe(state, cells, NET(network), 0, NULL, 0, &missed, 1, change, 2, kept, MOST) == 0);
        if (change[0] == STAY) continue;
        if (change[0] == GROW)
            for (uint32_t neuron = 0; neuron < width_of(network); ++neuron) kept[neuron] = neuron;
        {
            const uint64_t stay = change[0] == KEEP ? change[1] : width_of(network);
            Network changed = made(change[0] == KEEP ? stay : stay + change[1]);
            REQUIRE(elisa_learn_network_predict(NET(network), &step, inputs, FRAMES * INPUTS, before, FRAMES) == 0);
            REQUIRE(elisa_learn_capacity_change(state, cells, NET(network), NET(changed), 0, kept, stay, lesson) == 0);
            REQUIRE(elisa_learn_network_predict(NET(changed), &step, inputs, FRAMES * INPUTS, after, FRAMES) == 0);
            for (int row = 0; change[0] == GROW && row < FRAMES; ++row) REQUIRE(fabsf(before[row] - after[row]) < 1e-5f);
            grown += change[0] == GROW;
            ended(network);
            network = changed;
        }
    }
    REQUIRE(grown != 0 && width_of(network) > FEW && width_of(network) <= MOST && loss < 0.02);
    REQUIRE(elisa_learn_capacity_save(state, cells, path) == 0 && elisa_learn_capacity_load(copy, cells, path) == 0);
    REQUIRE(memcmp(state, copy, sizeof state) == 0);
    REQUIRE(elisa_learn_capacity_observe(state, cells, NET(network), 1, NULL, 0, inputs, 1, change, 2, kept, MOST) == SHAPE);
    rule.least = 0;
    REQUIRE(elisa_learn_capacity_begin(state, cells, &rule, FEW) == SETTING);
    ended(network);
}

int main(int count, char **arguments) {
    REQUIRE(count == 3);
    explained(arguments[1]);
    sized(arguments[2]);
    puts("hierarchies and capacity: ok");
    return 0;
}
