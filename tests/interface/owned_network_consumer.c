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

static uint64_t owned(uint64_t activation, uint64_t seed) {
    const uint64_t widths[LAYERS + 1] = {INPUTS, HIDDEN, OUTPUTS}, activations[LAYERS] = {activation, 0}, extras[LAYERS] = {0, 0};
    uint64_t counts[32], handle;
    const size_t length = (size_t)elisa_learn_network_counts(LAYERS);
    REQUIRE(length <= 32);
    REQUIRE(elisa_learn_network_describe(counts, length, BATCH, widths, LAYERS + 1, activations, LAYERS, extras, LAYERS, 0) == 0);
    const size_t size = (size_t)elisa_learn_network_cells(counts, length);
    float *cells = calloc(size, sizeof *cells);
    REQUIRE(cells != NULL && elisa_learn_network_begin(counts, length, cells, size, seed) == 0);
    REQUIRE(elisa_learn_network_own(counts, length, cells, size, &handle, 1) == 0);
    free(cells);
    return handle;
}

static void as_before(uint64_t handle, uint64_t other) {
    const Lent left = lent(handle), right = lent(other);
    REQUIRE(left.size == right.size && memcmp(left.cells, right.cells, left.size * sizeof *left.cells) == 0);
    REQUIRE(memcmp(left.counts, right.counts, left.length * sizeof *left.counts) == 0);
}

/* Two networks go together, with targets or with errors, as each goes through `train` or on its own. */
static void run_by_number(void) {
    enum { FRAMES = 4, NETWORKS = 2 };
    static float inputs[NETWORKS * FRAMES * BATCH * INPUTS], signals[NETWORKS * FRAMES * BATCH], rates[NETWORKS * FRAMES * BATCH * HIDDEN],
        apart[NETWORKS * FRAMES * BATCH * HIDDEN];
    const size_t given = FRAMES * BATCH * INPUTS, told = FRAMES * BATCH, kept = FRAMES * BATCH * HIDDEN;
    ElisaLearnNetworkRule rule = {.dt = 0.1, .tau_m = 0.5, .tau_r = 0.2, .eta = 0.05, .threads = 2};
    ElisaLearnNetworkChunk targets = {.supervised = 1}, errors = {.recorded = 1}, nowhere = {.recorded = LAYERS + 1};
    uint64_t both[NETWORKS] = {owned(1, 7), owned(0, 9)}, alone[NETWORKS] = {owned(1, 7), owned(0, 9)}, twice[NETWORKS] = {both[0], both[0]};
    double losses[NETWORKS], expected[NETWORKS];
    for (size_t place = 0; place < NETWORKS * given; place++) inputs[place] = (float)(place * 7 % 11) / 5.5f - 1.0f;
    for (size_t place = 0; place < NETWORKS * told; place++) signals[place] = (float)(place * 5 % 13) / 6.5f - 1.0f;

    REQUIRE(elisa_learn_networks_run(both, 2, &rule, &targets, inputs, 2 * given, signals, 2 * told, losses, 2, NULL, 0) == 0);
    for (size_t index = 0; index < NETWORKS; index++) {
        const Lent one = lent(alone[index]);
        REQUIRE(elisa_learn_network_train(one.counts, one.length, one.cells, one.size, &rule, inputs + index * given, given,
                                          signals + index * told, told, &expected[index], 1) == 0);
        REQUIRE(losses[index] == expected[index] && losses[index] > 0);
        as_before(both[index], alone[index]);
    }
    REQUIRE(elisa_learn_networks_run(both, 2, &rule, &errors, inputs, 2 * given, signals, 2 * told, NULL, 0, rates, 2 * kept) == 0);
    for (size_t index = 0; index < NETWORKS; index++) {
        REQUIRE(elisa_learn_networks_run(&alone[index], 1, &rule, &errors, inputs + index * given, given, signals + index * told, told,
                                         NULL, 0, apart + index * kept, kept) == 0);
        as_before(both[index], alone[index]);
    }
    REQUIRE(memcmp(rates, apart, sizeof rates) == 0 && rates[kept - 1] != 0 && rates[2 * kept - 1] != 0);

    /* What does not fit is refused and changes nothing. */
    REQUIRE(elisa_learn_networks_run(both, 0, &rule, &targets, inputs, 0, signals, 0, losses, 0, NULL, 0) == 1);
    REQUIRE(elisa_learn_networks_run(twice, 2, &rule, &targets, inputs, 2 * given, signals, 2 * told, losses, 2, NULL, 0) == 1);
    REQUIRE(elisa_learn_networks_run(both, 2, &rule, &targets, inputs, 2 * given, signals, 2 * told, losses, 1, NULL, 0) == 1);
    REQUIRE(elisa_learn_networks_run(both, 2, &rule, &errors, inputs, 2 * given, signals, 2 * told, losses, 2, rates, 2 * kept) == 1);
    REQUIRE(elisa_learn_networks_run(both, 2, &rule, &targets, inputs, 2 * given, signals, 2 * told, losses, 2, rates, 2 * kept) == 1);
    REQUIRE(elisa_learn_networks_run(both, 2, &rule, &nowhere, inputs, 2 * given, signals, 2 * told, NULL, 0, rates, 2 * kept) == 1);
    rule.adam = 1;
    REQUIRE(elisa_learn_networks_run(both, 2, &rule, &targets, inputs, 2 * given, signals, 2 * told, losses, 2, NULL, 0) == 11);
    for (size_t index = 0; index < NETWORKS; index++) {
        as_before(both[index], alone[index]);
        REQUIRE(elisa_learn_network_disown(both[index]) == 0 && elisa_learn_network_disown(alone[index]) == 0);
    }
}

static uint64_t steps_of(uint64_t handle) {
    return lent(handle).counts[2];
}

/* A chain learns as the network whose layers it has, and a layer with another form keeps what both forms have. */
static void made_of_layers(void) {
    ElisaLearnNetworkRule rule = {.dt = 1, .tau_m = 1, .tau_r = 1, .eta = 0.05};
    const uint64_t whole = owned(1, 7);
    uint64_t parts[LAYERS] = {0, 0}, chained = 0, former = 1, found = 0;
    learned(lent(whole), &rule, 3);
    for (uint64_t layer = 0; layer < LAYERS; layer++)
        REQUIRE(elisa_learn_network_layer(whole, layer, &parts[layer], 1) == 0 && steps_of(parts[layer]) == 3 && lent(parts[layer]).counts[1] == 1);
    REQUIRE(elisa_learn_network_layer(whole, LAYERS, &found, 1) == 1 && elisa_learn_network_layer(0, 0, &found, 1) == 1 && found == 0);

    REQUIRE(elisa_learn_networks_chain(parts, LAYERS, &chained, 1) == 0);
    as_before(chained, whole);
    REQUIRE(learned(lent(chained), &rule, 5) == learned(lent(whole), &rule, 5));
    as_before(chained, whole);
    REQUIRE(steps_of(parts[0]) == 3 && steps_of(chained) == 8);

    /* Parts in the wrong order, none at all, and parts that have not taken the same steps. */
    const uint64_t swapped[LAYERS] = {parts[1], parts[0]}, nobody[LAYERS] = {parts[0], 0};
    REQUIRE(elisa_learn_networks_chain(swapped, LAYERS, &found, 1) == 1 && elisa_learn_networks_chain(nobody, LAYERS, &found, 1) == 1);
    REQUIRE(elisa_learn_networks_chain(parts, 0, &found, 1) == 1);
    lent(parts[1]).counts[2] += 1;
    REQUIRE(elisa_learn_networks_chain(parts, LAYERS, &found, 1) == 1 && found == 0);

    /* The same form changes nothing. With plasticity (8) the layer learns on at the full rate as before. */
    const Lent before = lent(chained);
    REQUIRE(elisa_learn_network_reshape(chained, 0, 1, 0, &former, 1) == 0 && former == 0 && lent(chained).cells == before.cells);
    REQUIRE(elisa_learn_network_reshape(chained, LAYERS, 1, 0, &former, 1) == 1 && elisa_learn_network_reshape(chained, 0, 999, 0, &former, 1) == 11);
    REQUIRE(elisa_learn_network_reshape(0, 0, 1, 0, &former, 1) == 1 && lent(chained).cells == before.cells);
    REQUIRE(elisa_learn_network_reshape(chained, 0, 1, 8, &former, 1) == 0 && former != 0);
    REQUIRE(lent(former).cells == before.cells && lent(chained).cells != before.cells && lent(chained).size > before.size);
    REQUIRE(learned(lent(chained), &rule, 5) == learned(lent(whole), &rule, 5));
    REQUIRE(steps_of(former) == 8 && steps_of(chained) == 13);

    const uint64_t all[] = {whole, parts[0], parts[1], chained, former};
    for (size_t place = 0; place < sizeof all / sizeof *all; place++) REQUIRE(elisa_learn_network_disown(all[place]) == 0);
}

/* Other batches, time constants and neurons make new networks, and leave the one they come from as it is. */
static void changed(void) {
    enum { WIDER = 5 };
    ElisaLearnNetworkRule rule = {.dt = 1, .tau_m = 1, .tau_r = 1, .eta = 0.05};
    const uint64_t source = owned(1, 7), same = owned(1, 7);
    const uint64_t slow[2 * LAYERS] = {HIDDEN, HIDDEN, 0, 0}, none[2 * LAYERS] = {0}, wrong[2 * LAYERS] = {HIDDEN, HIDDEN - 1, 0, 0};
    const float times[2 * HIDDEN] = {1, 1, 1, 1, 1, 1, 1, 1};
    const uint32_t every[HIDDEN] = {0, 1, 2, 3}, absent[1] = {HIDDEN};
    uint64_t found[5] = {0}, refused = 0;
    learned(lent(source), &rule, 3), learned(lent(same), &rule, 3);

    REQUIRE(elisa_learn_network_with_batch(source, WIDER, &found[0], 1) == 0 && elisa_learn_network_with_batch(found[0], BATCH, &found[1], 1) == 0);
    REQUIRE(lent(found[0]).counts[0] == WIDER && lent(found[0]).size > lent(source).size && steps_of(found[0]) == 3);
    /* The weights are the first cells. What is not learned rests. */
    REQUIRE(memcmp(lent(found[1]).cells, lent(source).cells, INPUTS * HIDDEN * sizeof(float)) == 0);
    const Lent whole = lent(same);
    REQUIRE(elisa_learn_network_rest(whole.counts, whole.length, whole.cells, whole.size) == 0);
    as_before(found[1], same);

    REQUIRE(elisa_learn_network_with_times(source, slow, 2 * LAYERS, times, 2 * HIDDEN, &found[2], 1) == 0);
    REQUIRE(lent(found[2]).size == lent(source).size + 2 * HIDDEN);
    REQUIRE(elisa_learn_network_with_times(found[2], none, 2 * LAYERS, NULL, 0, &found[3], 1) == 0);
    as_before(found[3], source);
    REQUIRE(elisa_learn_network_resized(source, 0, every, HIDDEN, 2, 9, &found[4], 1) == 0 && lent(found[4]).counts[6] == HIDDEN + 2);
    REQUIRE(learned(lent(found[2]), &rule, 1) == learned(lent(found[3]), &rule, 1));

    REQUIRE(elisa_learn_network_with_batch(0, 1, &refused, 1) == 1 && elisa_learn_network_with_batch(source, 0, &refused, 1) == 1);
    REQUIRE(elisa_learn_network_with_batch(source, UINT64_MAX, &refused, 1) == 1);
    REQUIRE(elisa_learn_network_with_times(source, wrong, 2 * LAYERS, times, 2 * HIDDEN - 1, &refused, 1) == 1);
    REQUIRE(elisa_learn_network_with_times(source, slow, 2 * LAYERS, times, HIDDEN, &refused, 1) == 1);
    REQUIRE(elisa_learn_network_with_times(source, slow, LAYERS, times, 2 * HIDDEN, &refused, 1) == 1);
    REQUIRE(elisa_learn_network_resized(source, 0, absent, 1, 0, 9, &refused, 1) == 1 && elisa_learn_network_resized(source, 0, NULL, 0, 0, 9, &refused, 1) == 1);
    REQUIRE(elisa_learn_network_resized(source, LAYERS, every, 1, 0, 9, &refused, 1) == 1 && refused == 0);
    for (size_t place = 0; place < sizeof found / sizeof *found; place++) REQUIRE(elisa_learn_network_disown(found[place]) == 0);
    REQUIRE(elisa_learn_network_disown(source) == 0 && elisa_learn_network_disown(same) == 0);
}

/* Networks of which only one has learned by Adam join a population, and one that is taken out goes on where it was. */
static void joined(void) {
    ElisaLearnNetworkRule plain = {.dt = 1, .tau_m = 1, .tau_r = 1, .eta = 0.05, .threads = 1}, adam = plain;
    adam.adam = 1, adam.momentum = 0.9, adam.second_decay = 0.999, adam.epsilon = 1e-8;
    uint64_t both[2] = {owned(1, 3), owned(1, 4)}, mixed[2] = {both[0], owned(0, 5)}, nobody[2] = {both[0], 0};
    uint64_t population = 0, one = 0, former = 0, apart[3] = {9, 9, 9};
    REQUIRE(elisa_learn_network_remember(both[1], 2, &former, 1) == 0);
    learned(lent(both[0]), &plain, 3), learned(lent(both[1]), &adam, 5);
    REQUIRE(elisa_learn_networks_join(mixed, 2, apart, 3, &population, 1) == 1 && population == 0);
    REQUIRE(apart[0] == 4 && apart[1] == 1 && apart[2] == 0);
    REQUIRE(elisa_learn_networks_join(nobody, 2, apart, 3, &population, 1) == 1 && elisa_learn_networks_join(both, 0, apart, 3, &population, 1) == 1);
    REQUIRE(elisa_learn_networks_join(both, 2, apart, 3, &population, 1) == 0 && population != 0 && apart[0] == 0);
    REQUIRE(elisa_learn_network_part(population, 2, &one, 1) == 1 && one == 0);
    REQUIRE(elisa_learn_network_part(population, 1, &one, 1) == 0 && steps_of(one) == 5);
    as_before(one, both[1]);
    REQUIRE(learned(lent(one), &adam, 5) == learned(lent(both[1]), &adam, 5));
    as_before(one, both[1]);
    const uint64_t all[] = {both[0], both[1], mixed[1], former, population, one};
    for (size_t index = 0; index < sizeof all / sizeof *all; index++) REQUIRE(elisa_learn_network_disown(all[index]) == 0);
}

int main(void) {
    run_by_number();
    made_of_layers();
    changed();
    joined();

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
        /* With room for them, a population keeps the steps that each network has taken, and learns by them. */
        uint64_t apart[36];
        lent(others[1]).counts[2] = shared[2] + 3, lent(others[1]).counts[3] = shared[3] + 2;
        memcpy(apart, shared, length * sizeof *apart);
        REQUIRE(elisa_learn_networks_gather(others, 2, apart, length + 2, both, 2 * wider.size) == 1);
        REQUIRE(elisa_learn_networks_gather(others, 2, apart, length + 4, both, 2 * wider.size) == 0);
        REQUIRE(memcmp(apart, shared, length * sizeof *apart) == 0 && apart[length] == shared[2] && apart[length + 1] == shared[3]);
        REQUIRE(apart[length + 2] == shared[2] + 3 && apart[length + 3] == shared[3] + 2);
        REQUIRE(elisa_learn_network_rest(apart, length + 4, both, 2 * wider.size) == 0);
        apart[length] += 1;
        REQUIRE(elisa_learn_network_rest(apart, length + 4, both, 2 * wider.size) == 1);
        apart[length] -= 1, apart[length + 2] += 1;
        REQUIRE(elisa_learn_networks_scatter(apart, length + 4, both, 2 * wider.size, others, 2) == 0);
        REQUIRE(lent(handle).counts[2] == shared[2] && lent(others[1]).counts[2] == shared[2] + 4 && lent(others[1]).counts[3] == shared[3] + 2);
        REQUIRE(elisa_learn_network_disown(others[1]) == 0);
        free(both);
    }

    /* What Python wrote as text is a network or a population of the library's, and a file of the other kind is refused. */
    uint64_t read[2], one;
    uint8_t why[256] = {0};
    REQUIRE(elisa_learn_network_read("tests/networks/written_by_python/network.json", 0, read, 2, why, sizeof why) == 0 && read[1] == 1);
    REQUIRE(elisa_learn_network_disown(read[0]) == 0);
    REQUIRE(elisa_learn_network_read("tests/networks/written_by_python/population.json", 1, read, 2, why, sizeof why) == 0 && read[1] == 2);
    REQUIRE(elisa_learn_network_part(read[0], 1, &one, 1) == 0 && lent(one).counts[0] == 4 && elisa_learn_network_disown(one) == 0);
    REQUIRE(elisa_learn_network_disown(read[0]) == 0);
    REQUIRE(elisa_learn_network_read("tests/networks/written_by_python/network.json", 1, read, 2, why, sizeof why) == 7 && read[0] == 0);
    REQUIRE(strstr((char *)why, "does not hold a population") != NULL);
    REQUIRE(elisa_learn_network_read("no such file", 0, read, 2, why, sizeof why) == 6);
    REQUIRE(elisa_learn_network_disown(handle) == 0 && elisa_learn_network_disown(0) == 0);
    REQUIRE(elisa_learn_network_lend(0, counts, 4) == 1);
    free(cells);
    free(kept);
    return 0;
}
