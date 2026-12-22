/* Teaches a network to act from whole rollouts, stops in the middle of one and carries on, through the headers alone. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_networks.h"
#include "elisa_learn_policies.h"

enum { ROWS = 16, INPUTS = 3, HIDDEN = 16, ACTIONS = 2, LAYERS = 2, COUNTS = 13, ROOM = 4, ROLLOUTS = 60 };
enum { SHAPE = 1, UNSTARTED = 20, FULL = 22 };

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

typedef struct {
    uint64_t counts[COUNTS], choice_count, cell_count;
    uint32_t *choices;
    float *cells;
} Record;

/* What the library's functions take for a network and for a record. */
#define NET(network) (network).counts, (network).length, (network).cells, (network).size
#define WHOLE(record) (record).counts, COUNTS, (record).choices, (record).choice_count, (record).cells, (record).cell_count

static const ElisaLearnRolloutRule rule = {.dt = 0.1, .tau_m = 0.1, .tau_r = 0.1, .eta = 0.02, .momentum = 0.9,
                                           .second_decay = 0.999, .epsilon = 1e-8, .adam = 1};

static Network begun(void) {
    const uint64_t widths[LAYERS + 1] = {INPUTS, HIDDEN, ACTIONS + 1}, activations[LAYERS] = {1, 0}, extras[LAYERS] = {0, 0};
    Network network = {NULL, NULL, (size_t)elisa_learn_network_counts(LAYERS), 0};
    network.counts = calloc(network.length, sizeof *network.counts);
    REQUIRE(network.counts != NULL);
    REQUIRE(elisa_learn_network_describe(network.counts, network.length, ROWS, widths, LAYERS + 1, activations, LAYERS, extras,
                                         LAYERS, 2) == 0);
    network.size = (size_t)elisa_learn_network_cells(network.counts, network.length);
    network.cells = calloc(network.size, sizeof *network.cells);
    REQUIRE(network.cells != NULL && elisa_learn_network_begin(NET(network), 1) == 0);
    return network;
}

static void lent(Record *record) {
    record->choices = calloc(record->choice_count, sizeof *record->choices);
    record->cells = calloc(record->cell_count, sizeof *record->cells);
    REQUIRE(record->choices != NULL && record->cells != NULL);
}

static Record recorded(const Network *network, uint64_t room) {
    ElisaLearnRolloutAims aims = {.discount = 0.9f, .reach = 0.95f, .entropy = 0.01f, .guess = 0.5f, .even = 1, .seed = 3};
    Record record = {{0}, 0, 0, NULL, NULL};
    REQUIRE(elisa_learn_rollout_sizes(network->counts, network->length, room, &record.choice_count, 1, &record.cell_count, 1) == 0);
    lent(&record);
    REQUIRE(elisa_learn_rollout_begin(WHOLE(record), network->counts, network->length, room, &aims) == 0);
    return record;
}

static void released(Record *record) {
    free(record->choices);
    free(record->cells);
}

static int stepped(Network *network, Record *record, const float *rewards, const uint32_t *ended, const float *seen,
                   uint32_t *actions) {
    return elisa_learn_rollout_step(NET(*network), WHOLE(*record), (ElisaLearnRolloutRule *)&rule, rewards, ROWS, NULL, 0, ended,
                                    ended ? ROWS : 0, seen, ROWS * INPUTS, actions, ROWS);
}

static int learned(Network *network, Record *record, double *report) {
    return elisa_learn_rollout_learn(NET(*network), WHOLE(*record), (ElisaLearnRolloutRule *)&rule, 1, report, 4);
}

int main(int count, char **values) {
    REQUIRE(count == 3 && elisa_learn_abi_version() == 1);
    Network network = begun();
    Record record = recorded(&network, ROOM);
    static const float dark[ROWS * INPUTS], nothing[ROWS];
    uint32_t actions[ROWS], ended[ROWS], draw = 5;
    double report[4], first = 0;
    REQUIRE(learned(&network, &record, report) == UNSTARTED);
    for (int turn = 0; turn < ROLLOUTS; turn++) {
        /* A light on one of two sides. Choosing its side pays two steps later. */
        float seen[ROWS * INPUTS] = {0}, pays[ROWS];
        uint32_t sides[ROWS];
        for (int row = 0; row < ROWS; row++) {
            draw = draw * 1664525u + 1013904223u;
            sides[row] = draw >> 31;
            seen[row * INPUTS + sides[row]] = seen[row * INPUTS + 2] = 1.0f;
            ended[row] = 1;
        }
        REQUIRE(elisa_learn_rollout_start(NET(network), WHOLE(record), (ElisaLearnRolloutRule *)&rule, seen, ROWS * INPUTS,
                                          actions, ROWS) == 0);
        for (int row = 0; row < ROWS; row++) pays[row] = actions[row] == sides[row];
        REQUIRE(stepped(&network, &record, nothing, NULL, dark, actions) == 0);
        REQUIRE(stepped(&network, &record, pays, ended, dark, actions) == 0);
        REQUIRE(learned(&network, &record, report) == 0);
        first = turn == 0 ? report[0] : first;
    }
    /* Half of the steps pay at best. */
    REQUIRE(first < 0.4 && report[0] > 0.45);

    /* A full record moves to a larger one, and a rollout stopped in its middle teaches the same once it carries on. */
    REQUIRE(elisa_learn_rollout_start(NET(network), WHOLE(record), (ElisaLearnRolloutRule *)&rule, dark, ROWS * INPUTS, actions,
                                      ROWS) == 0);
    REQUIRE(stepped(&network, &record, nothing, NULL, dark, actions) == 0);
    REQUIRE(elisa_learn_network_save(NET(network), values[1]) == 0 && elisa_learn_rollout_save(WHOLE(record), values[2]) == 0);
    Network resumed = begun();
    Record smaller = {{0}, 0, 0, NULL, NULL}, larger = recorded(&network, 2 * ROOM);
    REQUIRE(elisa_learn_network_load(NET(resumed), values[1]) == 0);
    REQUIRE(elisa_learn_rollout_saved(values[2], &smaller.choice_count, 1, &smaller.cell_count, 1) == 0);
    lent(&smaller);
    REQUIRE(elisa_learn_rollout_load(WHOLE(smaller), values[2]) == 0);
    REQUIRE(elisa_learn_rollout_move(network.counts, network.length, WHOLE(smaller), WHOLE(larger)) == 0);
    /* A record may shrink to the frames it has, and no further. */
    REQUIRE(elisa_learn_rollout_move(network.counts, network.length, WHOLE(larger), WHOLE(smaller)) == 0);
    REQUIRE(elisa_learn_rollout_move(network.counts, network.length, WHOLE(smaller), WHOLE(larger)) == 0);
    for (int step = 2; step < ROOM; step++) {
        uint32_t others[ROWS];
        REQUIRE(stepped(&network, &record, nothing, NULL, dark, actions) == 0);
        REQUIRE(stepped(&resumed, &larger, nothing, NULL, dark, others) == 0);
        REQUIRE(memcmp(actions, others, sizeof actions) == 0);
    }
    REQUIRE(stepped(&network, &record, nothing, NULL, dark, actions) == FULL);
    Record tight = recorded(&network, 2);
    REQUIRE(elisa_learn_rollout_move(network.counts, network.length, WHOLE(larger), WHOLE(tight)) == SHAPE);
    released(&tight);
    double again[4];
    REQUIRE(learned(&network, &record, report) == 0 && learned(&resumed, &larger, again) == 0);
    REQUIRE(memcmp(report, again, sizeof report) == 0);
    REQUIRE(memcmp(network.cells, resumed.cells, network.size * sizeof *network.cells) == 0);
    REQUIRE(network.counts[2] == resumed.counts[2] && network.counts[3] == resumed.counts[3]);
    released(&record);
    released(&smaller);
    released(&larger);
    free(network.counts);
    free(network.cells);
    free(resumed.counts);
    free(resumed.cells);
    return 0;
}
