/* Learns on a GPU what actions lead to from histories of its own. The arguments are the backend's name and folder. The processor,
 * which gets the same histories and plans, says what is right. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_networks.h"
#include "elisa_learn_predictions.h"

enum { STEPS = 9, BATCH = 4, ROWS = STEPS * BATCH, INPUTS = 2, HIDDEN = 12, LAYERS = 2, TURNS = 3 };
enum { ACTIONS = 3, FEATURES = 2, COEFFICIENTS = 2, COUNTS = 5 + 3 * LAYERS + 1 };
enum { SHAPE = 1, NONFINITE = 2, CANCELLED = 5, SETTING = 11, NO_SUCH = 24, EMPTY = 25, RUNNING = 56 };
/* How a history says what followed. */
enum { DENSE, EVENTS, LISTED, WAYS };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n%s\n", __LINE__, #condition, (const char *)message); \
            exit(1);                                                  \
        }                                                             \
    } while (0)

typedef struct {
    float observations[ROWS * INPUTS], features[ROWS * FEATURES];
    uint32_t actions[ROWS], events[ROWS];
} History;

/* The library's memory of a network. */
typedef struct {
    uint64_t *counts;
    float *cells;
    size_t size;
} Network;

static uint8_t message[256];
static uint64_t device;
static const uint64_t offsets[ACTIONS + 1] = {0, 2, 4, 5};
static const uint32_t allowed[5] = {1, 2, 1, 2, 2};
static const float catalog[ACTIONS * COEFFICIENTS] = {1, 0, 0.5f, -1, 0.25f, 0.75f}, trust[FEATURES] = {0.5f, 1.5f};
static const ElisaLearnSuccessorRule rule = {.dt = 0.1, .tau_m = 0.4, .tau_r = 0.1, .eta = 0.01, .momentum = 0.9, .second_decay = 0.999,
                                             .epsilon = 1e-8, .adam = 1};
static const ElisaLearnSuccessorPlan whole = {.features = FEATURES, .actions = ACTIONS, .block = STEPS, .passes = 1, .start = 1};

/* Every third action was seen by nobody. */
static History lived(int turn) {
    History history;
    for (int row = 0; row < ROWS; row++) {
        const int seen = row % 3 != 2;
        history.actions[row] = seen ? (uint32_t)((row * 5 + turn) % ACTIONS) + 1 : 0;
        history.events[row] = seen ? (history.actions[row] == 3 ? 2 : (uint32_t)(row / 2 % 2) + 1) : 0;
        for (int input = 0; input < INPUTS; input++)
            history.observations[row * INPUTS + input] = (float)sin(0.9 * row + 1.3 * input + turn);
        for (int feature = 0; feature < FEATURES; feature++)
            history.features[row * FEATURES + feature] = (float)cos(0.4 * row + feature + turn);
    }
    return history;
}

static uint64_t owned(int composed) {
    const uint64_t widths[LAYERS] = {INPUTS, HIDDEN};
    uint64_t counts[COUNTS], network = 0;
    REQUIRE(elisa_learn_successor_describe(counts, COUNTS, BATCH, widths, LAYERS, FEATURES * (composed ? COEFFICIENTS : ACTIONS), 2) == 0);
    const size_t size = (size_t)elisa_learn_network_cells(counts, COUNTS);
    float *cells = calloc(size, sizeof *cells);
    REQUIRE(cells != NULL && elisa_learn_successor_begin(counts, COUNTS, cells, size, 0.1, 5) == 0);
    REQUIRE(elisa_learn_network_own(counts, COUNTS, cells, size, &network, 1) == 0);
    free(cells);
    return network;
}

/* The network as it is here, with all that a copy of it has learned. */
static Network lent(uint64_t network) {
    uint64_t found[4];
    REQUIRE(elisa_learn_network_lend(network, found, 4) == 0 && found[1] == COUNTS);
    return (Network){(uint64_t *)(uintptr_t)found[0], (float *)(uintptr_t)found[2], (size_t)found[3]};
}

static int32_t there(uint64_t copy, const ElisaLearnSuccessorPlan *plan, const ElisaLearnReplayPlan *way, const History *seen, int told,
                     int composed, int trusts, double *loss, uint32_t *cancelled) {
    return elisa_learn_device_successor_learn(
        copy, &rule, plan, way, seen->observations, ROWS * INPUTS, seen->actions, ROWS, told == DENSE ? seen->features : NULL,
        told == DENSE ? ROWS * FEATURES : 0, told == DENSE ? NULL : seen->events, told == DENSE ? 0 : ROWS,
        told == LISTED ? offsets : NULL, told == LISTED ? ACTIONS + 1 : 0, told == LISTED ? allowed : NULL, told == LISTED ? 5 : 0,
        composed ? catalog : NULL, composed ? ACTIONS * COEFFICIENTS : 0, trusts ? trust : NULL, trusts ? FEATURES : 0, loss, 1, message,
        sizeof message, cancelled);
}

static int32_t here(Network network, const ElisaLearnSuccessorPlan *plan, const History *seen, int told, int composed, int trusts,
                    double *loss) {
    return elisa_learn_successor_learn(
        network.counts, COUNTS, network.cells, network.size, &rule, plan, seen->observations, ROWS * INPUTS, seen->actions, ROWS,
        told == DENSE ? seen->features : NULL, told == DENSE ? ROWS * FEATURES : 0, told == DENSE ? NULL : seen->events,
        told == DENSE ? 0 : ROWS, told == LISTED ? offsets : NULL, told == LISTED ? ACTIONS + 1 : 0, told == LISTED ? allowed : NULL,
        told == LISTED ? 5 : 0, composed ? catalog : NULL, composed ? ACTIONS * COEFFICIENTS : 0, trusts ? trust : NULL,
        trusts ? FEATURES : 0, loss, 1);
}

static double furthest(Network left, Network right) {
    double most = 0;
    REQUIRE(left.size == right.size && memcmp(left.counts, right.counts, COUNTS * sizeof *left.counts) == 0);
    for (size_t cell = 0; cell < left.size; cell++) most = fmax(most, fabs((double)left.cells[cell] - right.cells[cell]));
    return most;
}

/* Several histories in turn teach a copy what they teach a network here. */
static void learns(ElisaLearnSuccessorPlan plan, int told, int composed, int trusts) {
    const ElisaLearnReplayPlan fastest = {0};
    const uint64_t network = owned(composed), other = owned(composed);
    uint64_t copy = 0;
    REQUIRE(elisa_learn_device_network_open(network, device, &copy, 1, message, sizeof message) == 0);
    for (int turn = 0; turn < TURNS; turn++) {
        const History history = lived(turn);
        double found = 0, wanted = 0;
        REQUIRE(here(lent(other), &plan, &history, told, composed, trusts, &wanted) == 0);
        REQUIRE(there(copy, &plan, &fastest, &history, told, composed, trusts, &found, NULL) == 0);
        REQUIRE(wanted > 0 && fabs(found - wanted) < 1e-5);
    }
    REQUIRE(furthest(lent(network), lent(other)) < 1e-4);
    elisa_learn_device_network_close(copy);
    REQUIRE(elisa_learn_network_disown(network) == 0 && elisa_learn_network_disown(other) == 0);
}

typedef struct {
    uint64_t copy;
    int asks;
} Taught;

/* Asks a copy that learns in blocks to learn from a history too. */
static int32_t meddles(void *context, uint32_t kind, uint64_t block, uint64_t steps, double *losses, uint64_t count) {
    Taught *taught = context;
    const ElisaLearnReplayPlan fastest = {0};
    const History history = lived(1);
    double loss = 7;
    (void)kind, (void)block, (void)steps, (void)losses, (void)count;
    REQUIRE(there(taught->copy, &whole, &fastest, &history, DENSE, 0, 0, &loss, NULL) == RUNNING && loss == 7);
    REQUIRE(strcmp((const char *)message, "elisa_learn_device_network_train") == 0);
    taught->asks++;
    return 0;
}

/* A copy takes no lessons while it is learning from others. */
static void takes_turns(void) {
    static const float targets[ROWS * FEATURES * ACTIONS];
    ElisaLearnNetworkRule dense = {.dt = 0.1, .tau_m = 0.4, .tau_r = 0.1, .eta = 0.01};
    ElisaLearnBlockPlan plan = {.length = 3, .forgetting = 0.99, .damping = 0.1, .curvature_decay = 0.95, .step_bound = 0.02};
    ElisaLearnBlockDetails details = {0};
    const uint64_t network = owned(0);
    const History history = lived(0);
    const double rate = 0.01;
    Taught taught = {0};
    ElisaLearnBlockWatcher watcher = {.context = &taught, .paused = meddles, .watches = 1};
    double loss;
    REQUIRE(elisa_learn_device_network_open(network, device, &taught.copy, 1, message, sizeof message) == 0);
    REQUIRE(elisa_learn_device_network_train(taught.copy, &dense, &plan, &details, &rate, 1, history.observations, ROWS * INPUTS, targets,
                                             ROWS * FEATURES * ACTIONS, &loss, 1, &watcher, message, sizeof message, NULL) == 0);
    REQUIRE(taught.asks == STEPS / 3);
    elisa_learn_device_network_close(taught.copy);
    REQUIRE(elisa_learn_network_disown(network) == 0);
}

/* What the device cannot do, or does not fit, is refused before it learns anything. */
static void refuses(void) {
    const ElisaLearnReplayPlan fastest = {0}, unknown = {.passes = 9};
    const uint64_t network = owned(0), same = owned(0);
    const History history = lived(0);
    History wrong = history;
    ElisaLearnSuccessorPlan plan = whole;
    uint64_t copy = 0;
    uint32_t cancelled = 1;
    double loss = -1;
    REQUIRE(elisa_learn_device_network_open(network, device, &copy, 1, message, sizeof message) == 0);
    plan.forward = 1;
    REQUIRE(there(copy, &plan, &fastest, &history, DENSE, 0, 0, &loss, NULL) == SETTING && message[0] != 0);
    plan = whole, plan.checkpoint = 3;
    REQUIRE(there(copy, &plan, &fastest, &history, DENSE, 0, 0, &loss, NULL) == SETTING);
    plan = whole, plan.block = 4, plan.reset = 1;
    REQUIRE(there(copy, &plan, &fastest, &history, DENSE, 0, 0, &loss, NULL) == SETTING);
    plan = whole, plan.block = 4;
    REQUIRE(there(copy, &plan, &fastest, &history, DENSE, 0, 1, &loss, NULL) == SETTING);
    plan = whole, plan.block = 0;
    REQUIRE(there(copy, &plan, &fastest, &history, DENSE, 0, 0, &loss, NULL) == SHAPE);
    REQUIRE(there(copy, &whole, &fastest, &history, DENSE, 1, 0, &loss, NULL) == SHAPE);
    REQUIRE(there(0, &whole, &fastest, &history, DENSE, 0, 0, &loss, NULL) == SHAPE);
    REQUIRE(there(copy, &whole, &unknown, &history, DENSE, 0, 0, &loss, NULL) == SETTING);
    REQUIRE(there(copy, &whole, &fastest, &history, DENSE, 0, 0, &loss, &cancelled) == CANCELLED);
    wrong.actions[0] = ACTIONS + 1;
    REQUIRE(there(copy, &whole, &fastest, &wrong, DENSE, 0, 0, &loss, NULL) == NO_SUCH);
    wrong = history, wrong.features[0] = NAN;
    REQUIRE(there(copy, &whole, &fastest, &wrong, DENSE, 0, 0, &loss, NULL) == NONFINITE);
    wrong = history, memset(wrong.actions, 0, sizeof wrong.actions);
    REQUIRE(there(copy, &whole, &fastest, &wrong, DENSE, 0, 0, &loss, NULL) == EMPTY);
    REQUIRE(loss == -1 && furthest(lent(network), lent(same)) == 0);
    elisa_learn_device_network_close(copy);
    REQUIRE(elisa_learn_network_disown(network) == 0 && elisa_learn_network_disown(same) == 0);
}

int main(int count, char **values) {
    ElisaLearnSuccessorPlan pieces = whole, onward = whole, rested = whole;
    if (count < 3) return 0;
    REQUIRE(elisa_learn_device_open(values[1], values[2], &device, 1, message, sizeof message) == 0);
    pieces.block = 4;
    onward.block = 4, onward.start = 0, onward.passes = 2;
    rested.block = 3, rested.reset = 1;
    for (int told = 0; told < WAYS; told++)
        for (int composed = 0; composed < 2; composed++) learns(told == EVENTS ? pieces : whole, told, composed, 0);
    learns(onward, DENSE, 0, 0);
    learns(rested, LISTED, 1, 0);
    learns(whole, DENSE, 0, 1);
    refuses();
    takes_turns();
    elisa_learn_device_close(device);
    return 0;
}
