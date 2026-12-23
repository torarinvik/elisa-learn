/* Leaves a network to the library, learns through the arrays it lends, and lets it keep more moments. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn_networks.h"

enum { BATCH = 3, INPUTS = 2, HIDDEN = 4, OUTPUTS = 1, LAYERS = 2, STEPS = 60 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

typedef struct {
    uint64_t *counts;
    size_t length;
    float *cells;
    size_t size;
} Lent;

static Lent lent(uint64_t handle) {
    uint64_t found[4];
    REQUIRE(elisa_learn_network_lend(handle, found, 4) == 0);
    return (Lent){(uint64_t *)(uintptr_t)found[0], (size_t)found[1], (float *)(uintptr_t)found[2], (size_t)found[3]};
}

static double learned(Lent network, ElisaLearnNetworkRule *rule, int steps) {
    static const float inputs[BATCH * INPUTS] = {0.5f, -1.0f, 0.25f, 1.0f, -0.5f, 0.75f}, targets[BATCH] = {1.0f, -1.0f, 0.5f};
    double loss = 0;
    for (int step = 0; step < steps; step++)
        REQUIRE(elisa_learn_network_train(network.counts, network.length, network.cells, network.size, rule, inputs,
                                          BATCH * INPUTS, targets, BATCH, &loss, 1) == 0);
    return loss;
}

int main(void) {
    const uint64_t widths[LAYERS + 1] = {INPUTS, HIDDEN, OUTPUTS}, activations[LAYERS] = {1, 0}, extras[LAYERS] = {0, 0};
    uint64_t counts[32], handle, former, nothing;
    size_t length = (size_t)elisa_learn_network_counts(LAYERS), size;
    ElisaLearnNetworkRule plain = {.dt = 1, .tau_m = 1, .tau_r = 1, .eta = 0.05}, adam = plain;
    float *cells, *kept;
    double loss;

    adam.momentum = 0.9, adam.second_decay = 0.999, adam.epsilon = 1e-8, adam.adam = 1;
    REQUIRE(length <= 32);
    REQUIRE(elisa_learn_network_describe(counts, length, BATCH, widths, LAYERS + 1, activations, LAYERS, extras, LAYERS, 0) == 0);
    size = (size_t)elisa_learn_network_cells(counts, length);
    cells = calloc(size, sizeof *cells);
    kept = calloc(size, sizeof *kept);
    REQUIRE(cells != NULL && kept != NULL);
    REQUIRE(elisa_learn_network_begin(counts, length, cells, size, 7) == 0);

    /* The library's network is a copy, and learns the same through what is lent of it. */
    REQUIRE(elisa_learn_network_own(counts, length, cells, size - 1, &handle, 1) == 1);
    REQUIRE(elisa_learn_network_own(counts, length, cells, size, &handle, 1) == 0 && handle != 0);
    Lent network = lent(handle);
    REQUIRE(network.length == length && network.size == size && network.cells != cells);
    REQUIRE(memcmp(network.cells, cells, size * sizeof *cells) == 0 && memcmp(network.counts, counts, length * sizeof *counts) == 0);
    loss = learned(network, &plain, 5);
    REQUIRE(loss == learned((Lent){counts, length, cells, size}, &plain, 5));
    REQUIRE(memcmp(network.cells, cells, size * sizeof *cells) == 0 && network.counts[2] == 5);

    /* With more moments the cells move, and the former ones stay as they were for whoever still reads them. */
    memcpy(kept, network.cells, size * sizeof *kept);
    REQUIRE(elisa_learn_network_remember(handle, 3, &former, 1) == 1);
    REQUIRE(elisa_learn_network_remember(handle, 2, &former, 1) == 0 && former != 0);
    Lent wider = lent(handle);
    REQUIRE(wider.cells != network.cells && wider.size > size && wider.counts[2] == 5 && wider.counts[4] == 2);
    loss = learned(wider, &adam, 1);
    REQUIRE(learned(wider, &adam, STEPS) < loss);
    REQUIRE(memcmp(network.cells, kept, size * sizeof *kept) == 0 && network.counts[2] == 5);
    REQUIRE(elisa_learn_network_disown(former) == 0);
    REQUIRE(elisa_learn_network_remember(handle, 1, &nothing, 1) == 0 && nothing == 0 && lent(handle).cells == wider.cells);

    /* Two networks learn as a population, and each gets back what its member has. */
    {
        uint64_t others[2] = {handle, 0}, shared[32];
        float *both = calloc(2 * wider.size, sizeof *both);
        REQUIRE(both != NULL && elisa_learn_network_own(counts, length, cells, size, &others[1], 1) == 0);
        memcpy(shared, wider.counts, length * sizeof *shared);
        REQUIRE(elisa_learn_networks_gather(others, 2, shared, length, both, wider.size) == 1);
        REQUIRE(elisa_learn_networks_gather(others, 2, shared, length, both, 2 * wider.size) == 0 && shared[2] == wider.counts[2]);
        REQUIRE(memcmp(both, wider.cells, wider.size * sizeof *both) == 0);
        both[0] = 11, both[wider.size] = 12;
        REQUIRE(elisa_learn_networks_scatter(shared, length, both, 2 * wider.size, others, 2) == 1);
        REQUIRE(elisa_learn_network_remember(others[1], 2, &nothing, 1) == 0 && elisa_learn_network_disown(nothing) == 0);
        REQUIRE(elisa_learn_networks_scatter(shared, length, both, 2 * wider.size, others, 2) == 0);
        REQUIRE(lent(handle).cells[0] == 11 && lent(others[1]).cells[0] == 12 && lent(others[1]).counts[2] == shared[2]);
        REQUIRE(elisa_learn_network_disown(others[1]) == 0);
        free(both);
    }

    REQUIRE(elisa_learn_network_disown(handle) == 0 && elisa_learn_network_disown(0) == 0);
    REQUIRE(elisa_learn_network_lend(0, counts, 4) == 1);
    free(cells);
    free(kept);
    return 0;
}
