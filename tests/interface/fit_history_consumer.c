/* Fits a network into a history that the library owns, takes the fit up again, and gets the history back from a file. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn_networks.h"

enum { BATCH = 4, INPUTS = 2, HIDDEN = 8, OUTPUTS = 2, LAYERS = 2, STEPS = 20, PASSES = 30, SOME = 10, SHAPE = 1, FORMAT = 7 };
enum { ROWS = STEPS * BATCH, COUNTS = 64 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

/* What the library lends of a history. */
typedef struct {
    double *losses;
    uint64_t loss_count;
    double *validation;
    uint64_t validation_count;
    double *scores;
    uint64_t score_count;
    double *seconds;
    uint64_t second_count;
    uint64_t *passes, pass_count, *best_counts, best_length;
    float *best_cells;
    uint64_t best_size;
} History;

typedef struct {
    uint64_t counts[COUNTS];
    float *cells;
    size_t length, size;
} Network;

static float inputs[ROWS * INPUTS], targets[ROWS * OUTPUTS];

static Network started(void) {
    static const uint64_t widths[LAYERS + 1] = {INPUTS, HIDDEN, OUTPUTS}, activations[LAYERS] = {1, 0}, extras[LAYERS];
    Network network = {.length = (size_t)elisa_learn_network_counts(LAYERS)};
    REQUIRE(network.length <= COUNTS);
    REQUIRE(elisa_learn_network_describe(network.counts, network.length, BATCH, widths, LAYERS + 1, activations, LAYERS, extras,
                                         LAYERS, 2) == 0);
    network.size = (size_t)elisa_learn_network_cells(network.counts, network.length);
    network.cells = calloc(network.size, sizeof *network.cells);
    REQUIRE(network.cells != NULL);
    REQUIRE(elisa_learn_network_begin(network.counts, network.length, network.cells, network.size, 3) == 0);
    return network;
}

static History lent(uint64_t handle) {
    History history;
    _Static_assert(sizeof history == 14 * sizeof(uint64_t), "every place and every count is one word");
    REQUIRE(elisa_learn_fit_history_lend(handle, (uint64_t *)&history, 14) == 0);
    return history;
}

static uint64_t opened(Network *network, uint64_t passes) {
    ElisaLearnHistoryPlan plan = {.passes = passes, .validated = 1, .keeps_best = 1};
    uint64_t handle = 0;
    REQUIRE(elisa_learn_fit_history_open(network->counts, network->length, network->cells, network->size, &plan, &handle, 1) == 0);
    return handle;
}

/* Take every pass that the history has room for. */
static int32_t fitted(Network *network, uint64_t handle, const char *path, uint32_t resumed) {
    History history = lent(handle);
    double rates[PASSES];
    ElisaLearnNetworkRule rule = {.dt = 0.1, .tau_m = 0.4, .tau_r = 0.4, .momentum = 0.9, .second_decay = 0.999, .epsilon = 1e-8,
                                  .adam = 1};
    ElisaLearnFitPlan plan = {.copies = 1, .hold = 1, .rested = 1, .restored = 1, .shuffled = 1, .seed = 5};
    ElisaLearnFitObserver observer = {.fit_path = (uint8_t *)path, .resumed = resumed, .hold = 1};
    for (int pass = 0; pass < PASSES; pass++) rates[pass] = 0.02;
    return elisa_learn_network_fit_observed(
        network->counts, network->length, network->cells, network->size, &rule, &plan, &observer, rates, history.second_count,
        inputs, ROWS * INPUTS, targets, ROWS * OUTPUTS, inputs, ROWS * INPUTS, targets, ROWS * OUTPUTS, NULL, 0, NULL, 0, NULL, 0,
        history.losses, history.loss_count, history.validation, history.validation_count, history.scores, history.score_count,
        history.seconds, history.second_count, history.passes, history.pass_count, history.best_counts, history.best_length,
        history.best_cells, history.best_size, NULL);
}

int main(int count, char **values) {
    REQUIRE(count == 3);
    for (int row = 0; row < ROWS; row++) {
        inputs[row * INPUTS] = (float)(row / 2 % 2);
        inputs[row * INPUTS + 1] = (float)(row % 2);
        targets[row * OUTPUTS + (row / 2 + row) % 2] = 1.0f;
    }

    Network whole = started(), halved = started(), resumed = started();
    uint64_t all = opened(&whole, PASSES), some = opened(&halved, SOME), rest = opened(&resumed, PASSES), loaded = 0, longer = 0;
    History full = lent(all), part = lent(some), taken_up = lent(rest);
    REQUIRE(full.loss_count == PASSES && full.score_count == 0 && full.scores == NULL && full.best_size == whole.size);
    REQUIRE(fitted(&whole, all, NULL, 0) == 0 && full.passes[0] == PASSES && full.passes[1] > 0);
    REQUIRE(full.validation[PASSES - 1] < full.validation[0]);

    /* Ten passes and then the rest are the same as all of them. */
    REQUIRE(fitted(&halved, some, values[1], 0) == 0 && part.passes[0] == SOME);
    REQUIRE(fitted(&resumed, rest, values[1], 1) == 0);
    REQUIRE(memcmp(full.losses, taken_up.losses, PASSES * sizeof(double)) == 0);
    REQUIRE(memcmp(full.best_cells, taken_up.best_cells, whole.size * sizeof(float)) == 0);
    REQUIRE(memcmp(whole.cells, resumed.cells, whole.size * sizeof(float)) == 0);

    /* The history itself comes back, and can be given room for more. */
    REQUIRE(elisa_learn_fit_history_save(some, values[2]) == 0 && elisa_learn_fit_history_load(values[2], &loaded, 1) == 0);
    REQUIRE(memcmp(lent(loaded).losses, part.losses, SOME * sizeof(double)) == 0 && lent(loaded).passes[1] == part.passes[1]);
    REQUIRE(elisa_learn_fit_history_prolong(loaded, PASSES, &longer, 1) == 0 && lent(longer).loss_count == PASSES);
    REQUIRE(memcmp(lent(longer).validation, part.validation, SOME * sizeof(double)) == 0 && lent(longer).losses[SOME] == 0);

    /* Too little room, no history, and a file that holds something else are refused. */
    REQUIRE(elisa_learn_fit_history_prolong(some, SOME - 1, &longer, 1) == SHAPE);
    REQUIRE(elisa_learn_fit_history_lend(0, (uint64_t *)&part, 14) == SHAPE);
    REQUIRE(elisa_learn_fit_history_load(values[1], &loaded, 1) == FORMAT);

    REQUIRE(elisa_learn_fit_history_close(all) == 0 && elisa_learn_fit_history_close(some) == 0);
    REQUIRE(elisa_learn_fit_history_close(rest) == 0 && elisa_learn_fit_history_close(loaded) == 0);
    REQUIRE(elisa_learn_fit_history_close(longer) == 0 && elisa_learn_fit_history_close(0) == 0);
    free(whole.cells);
    free(halved.cells);
    free(resumed.cells);
    puts("fit histories: ok");
    return 0;
}
