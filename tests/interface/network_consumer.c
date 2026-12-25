/* Trains, saves, resumes and uses a network through the generated headers alone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_networks.h"

enum { BATCH = 4, INPUTS = 2, HIDDEN = 16, OUTPUTS = 1, LAYERS = 2, STEPS = 40, PASSES = 400, NETWORKS = 3 };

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

static Network described(void) {
    const uint64_t widths[LAYERS + 1] = {INPUTS, HIDDEN, OUTPUTS}, activations[LAYERS] = {1, 0}, extras[LAYERS] = {8, 0};
    Network network = {NULL, NULL, (size_t)elisa_learn_network_counts(LAYERS), 0};
    network.counts = calloc(network.length, sizeof *network.counts);
    REQUIRE(network.counts != NULL);
    REQUIRE(elisa_learn_network_describe(network.counts, network.length, BATCH, widths, LAYERS + 1, activations, LAYERS, extras,
                                         LAYERS, 2) == 0);
    network.size = (size_t)elisa_learn_network_cells(network.counts, network.length);
    network.cells = calloc(network.size, sizeof *network.cells);
    REQUIRE(network.size > 0 && network.cells != NULL);
    return network;
}

static void released(Network *network) {
    free(network->counts);
    free(network->cells);
}

/* Two plain layers learn under inputs and signals that stay, in one call as in two. */
static void coupled(void) {
    const uint64_t widths[3] = {INPUTS, 3, 1}, plain[2] = {0, 0};
    const float inputs[2 * INPUTS] = {1, 2, -1, 1}, signals[2] = {0.5f, -0.25f};
    ElisaLearnNetworkRule rule = {.dt = 0.25, .tau_m = 2, .tau_r = 1, .eta = 0.125, .second_decay = 0.999, .epsilon = 1e-8};
    uint64_t counts[2][64];
    float cells[2][256] = {{0}};
    const size_t length = (size_t)elisa_learn_network_counts(2);
    REQUIRE(length <= 64);
    size_t size = 0;
    for (int each = 0; each < 2; each++) {
        REQUIRE(elisa_learn_network_describe(counts[each], length, 2, widths, 3, plain, 2, plain, 2, 0) == 0);
        size = (size_t)elisa_learn_network_cells(counts[each], length);
        REQUIRE(size <= 256 && elisa_learn_network_begin(counts[each], length, cells[each], size, 5) == 0);
    }
    float before[256];
    memcpy(before, cells[0], sizeof before);
    REQUIRE(elisa_learn_network_advance_coupled(counts[0], length, cells[0], size, &rule, inputs, 2 * INPUTS, signals, 2, 4) == 0);
    for (int turn = 0; turn < 2; turn++)
        REQUIRE(elisa_learn_network_advance_coupled(counts[1], length, cells[1], size, &rule, inputs, 2 * INPUTS, signals, 2, 2) == 0);
    REQUIRE(memcmp(cells[0], cells[1], size * sizeof(float)) == 0 && memcmp(cells[0], before, size * sizeof(float)) != 0);
    REQUIRE(counts[0][2] == 4 && counts[1][2] == 4);
    REQUIRE(elisa_learn_network_advance_coupled(counts[1], length, cells[1], size, &rule, inputs, INPUTS, signals, 2, 1) != 0);
    rule.momentum = 0.9;
    REQUIRE(elisa_learn_network_advance_coupled(counts[1], length, cells[1], size, &rule, inputs, 2 * INPUTS, signals, 2, 1) != 0);
    REQUIRE(memcmp(cells[0], cells[1], size * sizeof(float)) == 0);
}

/* Published functions take these, so they keep the sizes that programs were built with. */
_Static_assert(sizeof(ElisaLearnNetworkRule) == 13 * sizeof(double) + 4 * sizeof(uint32_t), "the rule has another size");
_Static_assert(sizeof(ElisaLearnFitPlan) == 6 * sizeof(uint64_t) + 4 * sizeof(uint32_t), "the plan has another size");

int main(int count, char **values) {
    /* Whether exactly one of two inputs is on, held for STEPS steps. */
    static const float rows[BATCH][INPUTS] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}}, answers[BATCH] = {0, 1, 1, 0};
    static float inputs[STEPS * BATCH * INPUTS], targets[STEPS * BATCH], rates[STEPS * BATCH];
    ElisaLearnNetworkRule rule = {.dt = 0.1, .tau_m = 0.4, .tau_r = 0.4, .eta = 0.01, .momentum = 0.9,
                                  .second_decay = 0.999, .epsilon = 1e-8, .adam = 1};
    double first, loss, again;
    uint64_t layers, cells;
    REQUIRE(count == 2 && elisa_learn_abi_version() == 1);
    coupled();
    for (size_t step = 0; step < STEPS; step++) {
        memcpy(inputs + step * BATCH * INPUTS, rows, sizeof rows);
        memcpy(targets + step * BATCH, answers, sizeof answers);
    }

    Network network = described();
    REQUIRE(elisa_learn_network_begin(network.counts, network.length, network.cells, network.size, 1) == 0);
    REQUIRE(elisa_learn_network_evaluate(network.counts, network.length, network.cells, network.size, &rule, inputs,
                                         STEPS * BATCH * INPUTS, targets, STEPS * BATCH, &first, 1) == 0);
    for (int pass = 0; pass < PASSES; pass++) {
        REQUIRE(elisa_learn_network_rest(network.counts, network.length, network.cells, network.size) == 0);
        REQUIRE(elisa_learn_network_train(network.counts, network.length, network.cells, network.size, &rule, inputs,
                                          STEPS * BATCH * INPUTS, targets, STEPS * BATCH, &loss, 1) == 0);
    }
    REQUIRE(network.counts[2] == (uint64_t)STEPS * PASSES);
    REQUIRE(elisa_learn_network_predict(network.counts, network.length, network.cells, network.size, &rule, inputs,
                                        STEPS * BATCH * INPUTS, rates, STEPS * BATCH) == 0);
    REQUIRE(isfinite(loss) && loss < first / 10);
    for (size_t row = 0; row < BATCH; row++) REQUIRE(fabsf(rates[(STEPS - 1) * BATCH + row] - answers[row]) < 0.3f);

    /* A trial can go on from where the network is, and its frames can last. */
    const ElisaLearnNetworkTrial lasting = {.copies = 2}, onward = {.onward = 1};
    float slow[2 * STEPS * BATCH], here[STEPS * BATCH];
    double judged;
    REQUIRE(elisa_learn_network_answer(network.counts, network.length, network.cells, network.size, &rule, (ElisaLearnNetworkTrial *)&lasting,
                                       inputs, STEPS * BATCH * INPUTS, slow, 2 * STEPS * BATCH) == 0);
    REQUIRE(memcmp(slow, rates, BATCH * sizeof *rates) == 0 && elisa_learn_network_answer(network.counts, network.length, network.cells,
            network.size, &rule, (ElisaLearnNetworkTrial *)&lasting, inputs, STEPS * BATCH * INPUTS, slow, STEPS * BATCH) == 1);
    REQUIRE(elisa_learn_network_answer(network.counts, network.length, network.cells, network.size, &rule, (ElisaLearnNetworkTrial *)&onward,
                                       inputs, STEPS * BATCH * INPUTS, here, STEPS * BATCH) == 0);
    REQUIRE(elisa_learn_network_judge(network.counts, network.length, network.cells, network.size, &rule, (ElisaLearnNetworkTrial *)&onward,
                                      inputs, STEPS * BATCH * INPUTS, targets, STEPS * BATCH, &judged, 1) == 0 && judged < first / 10);
    REQUIRE(network.counts[2] == (uint64_t)STEPS * PASSES);

    char table[512];
    uint64_t table_length = 0;
    REQUIRE(elisa_learn_network_table(network.counts, network.length, NULL, 0, &table_length, 1) == 0 && table_length > 0 && table_length < sizeof table);
    REQUIRE(elisa_learn_network_table(network.counts, network.length, (uint8_t *)table, table_length, &table_length, 1) == 0);
    REQUIRE(memcmp(table, "layer  inputs", 13) == 0 && elisa_learn_network_table(network.counts, network.length, (uint8_t *)table, 1, &table_length, 1) == 1);

    /* The library says where each part of a layer lies. */
    uint64_t weights[2], plasticity[2];
    REQUIRE(elisa_learn_network_place(network.counts, network.length, 0, 0, weights, 2) == 0 && weights[1] == INPUTS * HIDDEN);
    REQUIRE(elisa_learn_network_place(network.counts, network.length, 0, 14, plasticity, 2) == 0);
    REQUIRE(plasticity[1] == weights[1] + HIDDEN && network.cells[plasticity[0]] == 1.0f);
    REQUIRE(elisa_learn_network_place(network.counts, network.length, 1, 14, weights, 2) == 0 && weights[1] == 0);
    REQUIRE(elisa_learn_network_place(network.counts, network.length, LAYERS, 0, weights, 2) == 1);

    /* One call takes the same passes. */
    static double passed[PASSES], etas[PASSES], seconds[PASSES];
    uint64_t passes[2];
    ElisaLearnFitPlan plan = {.copies = 1, .hold = 1, .rested = 1};
    for (int pass = 0; pass < PASSES; pass++) etas[pass] = rule.eta;
    Network fitted = described();
    REQUIRE(elisa_learn_network_begin(fitted.counts, fitted.length, fitted.cells, fitted.size, 1) == 0);
    REQUIRE(elisa_learn_network_fit(fitted.counts, fitted.length, fitted.cells, fitted.size, &rule, &plan,
                                    etas, PASSES, inputs, STEPS * BATCH * INPUTS, targets, STEPS * BATCH, NULL, 0, NULL, 0,
                                    passed, PASSES, NULL, 0, seconds, PASSES, passes, 2, NULL) == 0);
    REQUIRE(passes[0] == PASSES && passes[1] == 0 && passed[PASSES - 1] == loss);
    REQUIRE(memcmp(fitted.cells, network.cells, network.size * sizeof *network.cells) == 0);

    /* Cells for more networks make a population, and the first of these starts from the same seed. */
    static float all_inputs[NETWORKS * STEPS * BATCH * INPUTS], all_targets[NETWORKS * STEPS * BATCH];
    float *cells_of_all = calloc(NETWORKS * network.size, sizeof *cells_of_all);
    double losses[NETWORKS], alone;
    REQUIRE(cells_of_all != NULL);
    for (int one = 0; one < NETWORKS; one++) {
        memcpy(all_inputs + one * STEPS * BATCH * INPUTS, inputs, sizeof inputs);
        memcpy(all_targets + one * STEPS * BATCH, targets, sizeof targets);
    }
    REQUIRE(elisa_learn_network_begin(fitted.counts, fitted.length, cells_of_all, NETWORKS * network.size, 1) == 0);
    REQUIRE(elisa_learn_network_train(fitted.counts, fitted.length, cells_of_all, NETWORKS * network.size, &rule, all_inputs,
                                      NETWORKS * STEPS * BATCH * INPUTS, all_targets, NETWORKS * STEPS * BATCH, losses,
                                      NETWORKS) == 0);
    REQUIRE(elisa_learn_network_begin(fitted.counts, fitted.length, fitted.cells, fitted.size, 1) == 0);
    REQUIRE(elisa_learn_network_train(fitted.counts, fitted.length, fitted.cells, fitted.size, &rule, inputs,
                                      STEPS * BATCH * INPUTS, targets, STEPS * BATCH, &alone, 1) == 0);
    REQUIRE(losses[0] == alone && losses[1] != alone);
    REQUIRE(memcmp(cells_of_all, fitted.cells, fitted.size * sizeof *fitted.cells) == 0);
    /* Networks that have taken steps of their own say so after the counts that they share, in a file too. */
    uint64_t each[64], read[64], needed = 0, held = 0;
    float *cells_read = calloc(NETWORKS * network.size, sizeof *cells_read);
    const uint64_t all = fitted.length + 2 * NETWORKS;
    REQUIRE(cells_read != NULL && all <= 64);
    memcpy(each, fitted.counts, fitted.length * sizeof *each);
    for (int one = 0; one < NETWORKS; one++) each[fitted.length + 2 * one] = each[2] + 5 * one, each[fitted.length + 2 * one + 1] = each[3] + 4 * one;
    REQUIRE(elisa_learn_network_save(each, all, cells_of_all, NETWORKS * network.size, values[1]) == 0);
    REQUIRE(elisa_learn_network_saved_sizes(values[1], &needed, 1, &held, 1) == 0 && needed == all && held == NETWORKS * network.size);
    REQUIRE(elisa_learn_network_load(read, fitted.length, cells_read, held, values[1]) == 7);
    REQUIRE(elisa_learn_network_load(read, needed, cells_read, held, values[1]) == 0);
    REQUIRE(memcmp(read, each, all * sizeof *read) == 0 && memcmp(cells_read, cells_of_all, held * sizeof *cells_read) == 0);
    double losses_read[NETWORKS];
    REQUIRE(elisa_learn_network_train(each, all, cells_of_all, held, &rule, all_inputs, NETWORKS * STEPS * BATCH * INPUTS, all_targets,
                                      NETWORKS * STEPS * BATCH, losses, NETWORKS) == 0);
    REQUIRE(elisa_learn_network_train(read, all, cells_read, held, &rule, all_inputs, NETWORKS * STEPS * BATCH * INPUTS, all_targets,
                                      NETWORKS * STEPS * BATCH, losses_read, NETWORKS) == 0);
    REQUIRE(memcmp(losses_read, losses, sizeof losses) == 0 && memcmp(cells_read, cells_of_all, held * sizeof *cells_read) == 0);
    REQUIRE(memcmp(read, each, all * sizeof *read) == 0 && read[fitted.length + 2] == read[2] + 5);
    free(cells_read);
    free(cells_of_all);
    released(&fitted);

    /* A resumed network learns the same as one that never stopped. */
    REQUIRE(elisa_learn_network_save(network.counts, network.length, network.cells, network.size, values[1]) == 0);
    REQUIRE(elisa_learn_network_saved(values[1], &layers, 1, &cells, 1) == 0 && layers == LAYERS && cells == network.size);
    Network resumed = described();
    REQUIRE(elisa_learn_network_load(resumed.counts, resumed.length, resumed.cells, resumed.size, values[1]) == 0);
    REQUIRE(elisa_learn_network_train(network.counts, network.length, network.cells, network.size, &rule, inputs,
                                      STEPS * BATCH * INPUTS, targets, STEPS * BATCH, &loss, 1) == 0);
    REQUIRE(elisa_learn_network_train(resumed.counts, resumed.length, resumed.cells, resumed.size, &rule, inputs,
                                      STEPS * BATCH * INPUTS, targets, STEPS * BATCH, &again, 1) == 0);
    REQUIRE(loss == again && memcmp(network.cells, resumed.cells, network.size * sizeof *network.cells) == 0);
    REQUIRE(elisa_learn_network_train(network.counts, network.length, network.cells, network.size - 1, &rule, inputs,
                                      STEPS * BATCH * INPUTS, targets, STEPS * BATCH, &loss, 1) == 1);
    released(&network);
    released(&resumed);
    return 0;
}
