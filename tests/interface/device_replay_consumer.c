/* Learns what actions lead to from a history that a GPU keeps, whose backend's name and folder are the arguments. The processor,
 * which gets every batch put together, says what is right. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_networks.h"
#include "elisa_learn_predictions.h"

enum { EXAMPLES = 6, STEPS = 9, ROWS = EXAMPLES * STEPS, BATCH = 4, BATCHES = 5, INPUTS = 2, HIDDEN = 12, LAYERS = 2 };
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

static History history;
static uint8_t message[256];
static uint64_t device;
static const uint64_t offsets[ACTIONS + 1] = {0, 2, 4, 5};
static const uint32_t allowed[5] = {1, 2, 1, 2, 2};
static const float catalog[ACTIONS * COEFFICIENTS] = {1, 0, 0.5f, -1, 0.25f, 0.75f};
static const uint32_t batches[BATCHES * BATCH] = {0, 5, 2, 2, 1, 3, 4, 0, 5, 1, 1, 3, 2, 4, 0, 5, 3, 2, 1, 0};
static ElisaLearnSuccessorRule rule = {.dt = 0.1, .tau_m = 0.4, .tau_r = 0.1, .eta = 0.01, .momentum = 0.9, .second_decay = 0.999,
                                       .epsilon = 1e-8, .adam = 1};

/* Every third action was seen by nobody, and the last example ends early. */
static void remember(void) {
    for (int row = 0; row < ROWS; row++) {
        const int seen = row % 3 != 2 && row < ROWS - 4;
        history.actions[row] = seen ? (uint32_t)(row * 5 % ACTIONS) + 1 : 0;
        history.events[row] = seen ? (history.actions[row] == 3 ? 2 : (uint32_t)(row / 2 % 2) + 1) : 0;
        for (int input = 0; input < INPUTS; input++) history.observations[row * INPUTS + input] = (float)sin(0.9 * row + 1.3 * input);
        for (int feature = 0; feature < FEATURES; feature++)
            history.features[row * FEATURES + feature] = seen ? (float)cos(0.4 * row + feature) : 0;
    }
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

static int32_t kept(const History *seen, int way, int composed, size_t rows, uint64_t *replay) {
    ElisaLearnSuccessorPlan plan = {.features = FEATURES, .actions = ACTIONS, .block = STEPS};
    return elisa_learn_device_replay_keep(device, &plan, seen->observations, rows * INPUTS, seen->actions, rows,
                                          way == DENSE ? seen->features : NULL, way == DENSE ? rows * FEATURES : 0,
                                          way == DENSE ? NULL : seen->events, way == DENSE ? 0 : rows, way == LISTED ? offsets : NULL,
                                          way == LISTED ? ACTIONS + 1 : 0, way == LISTED ? allowed : NULL, way == LISTED ? 5 : 0,
                                          composed ? catalog : NULL, composed ? ACTIONS * COEFFICIENTS : 0, replay, 1, message, sizeof message);
}

static int32_t trained(uint64_t copy, uint64_t replay, const uint32_t *numbers, size_t count, ElisaLearnReplayPlan plan, double *losses,
                       uint32_t *cancelled) {
    return elisa_learn_device_replay_train(copy, &rule, &plan, replay, numbers, count, losses, count / BATCH, message, sizeof message,
                                           cancelled);
}

/* One batch on the processor, a step of every sample after another. */
static double taught(uint64_t *counts, float *cells, size_t size, const uint32_t *batch, int way, int composed) {
    static History part;
    ElisaLearnSuccessorPlan plan = {.features = FEATURES, .actions = ACTIONS, .block = STEPS, .passes = 1, .start = 1};
    const size_t rows = STEPS * BATCH;
    double loss = 0;
    for (size_t row = 0; row < rows; row++) {
        const size_t from = batch[row % BATCH] * STEPS + row / BATCH;
        memcpy(part.observations + row * INPUTS, history.observations + from * INPUTS, INPUTS * sizeof *part.observations);
        memcpy(part.features + row * FEATURES, history.features + from * FEATURES, FEATURES * sizeof *part.features);
        part.actions[row] = history.actions[from];
        part.events[row] = history.events[from];
    }
    REQUIRE(elisa_learn_successor_learn(counts, COUNTS, cells, size, &rule, &plan, part.observations, rows * INPUTS, part.actions, rows,
                                        way == DENSE ? part.features : NULL, way == DENSE ? rows * FEATURES : 0,
                                        way == DENSE ? NULL : part.events, way == DENSE ? 0 : rows, way == LISTED ? offsets : NULL,
                                        way == LISTED ? ACTIONS + 1 : 0, way == LISTED ? allowed : NULL, way == LISTED ? 5 : 0,
                                        composed ? catalog : NULL, composed ? ACTIONS * COEFFICIENTS : 0, NULL, 0, &loss, 1) == 0);
    return loss;
}

static double furthest(uint64_t network, const float *cells, size_t size) {
    uint64_t found[4];
    double most = 0;
    REQUIRE(elisa_learn_network_lend(network, found, 4) == 0 && found[3] == size);
    for (size_t cell = 0; cell < size; cell++) most = fmax(most, fabs((double)((const float *)(uintptr_t)found[2])[cell] - cells[cell]));
    return most;
}

/* Batches picked by number teach the copy what the same batches teach the network here, however many go to the device at once. */
static void learns(int way, int composed, uint64_t most) {
    const uint64_t network = owned(composed), other = owned(composed);
    uint64_t copy = 0, replay = 0, found[4];
    double losses[BATCHES];
    REQUIRE(elisa_learn_device_network_open(network, device, &copy, 1, message, sizeof message) == 0);
    REQUIRE(kept(&history, way, composed, ROWS, &replay) == 0 && replay != 0);
    REQUIRE(trained(copy, replay, batches, BATCHES * BATCH, (ElisaLearnReplayPlan){.most = most}, losses, NULL) == 0);
    REQUIRE(elisa_learn_network_lend(other, found, 4) == 0);
    for (int batch = 0; batch < BATCHES; batch++) {
        const double loss = taught((uint64_t *)(uintptr_t)found[0], (float *)(uintptr_t)found[2], (size_t)found[3],
                                   batches + batch * BATCH, way, composed);
        REQUIRE(fabs(loss - losses[batch]) < 1e-5);
    }
    REQUIRE(furthest(network, (const float *)(uintptr_t)found[2], (size_t)found[3]) < 1e-4);
    elisa_learn_device_replay_release(replay);
    elisa_learn_device_network_close(copy);
    REQUIRE(elisa_learn_network_disown(network) == 0 && elisa_learn_network_disown(other) == 0);
}

/* What does not fit is refused before the device learns from it, and a training that is given up leaves the network alone. */
static void refuses(void) {
    static History wrong;
    const uint64_t network = owned(0), same = owned(0);
    const uint32_t beyond[BATCH] = {0, 1, 2, EXAMPLES};
    uint64_t copy = 0, replay = 7, found[4];
    uint32_t cancelled = 1;
    const ElisaLearnReplayPlan fastest = {0}, unknown = {.passes = 9};
    double losses[BATCHES];
    REQUIRE(kept(&history, DENSE, 0, ROWS - 1, &replay) == SHAPE && replay == 0);
    wrong = history, wrong.actions[0] = ACTIONS + 1;
    REQUIRE(kept(&wrong, DENSE, 0, ROWS, &replay) == NO_SUCH);
    wrong = history, wrong.features[0] = NAN;
    REQUIRE(kept(&wrong, DENSE, 0, ROWS, &replay) == NONFINITE);
    wrong = history, memset(wrong.actions, 0, sizeof wrong.actions);
    REQUIRE(kept(&wrong, DENSE, 0, ROWS, &replay) == EMPTY && replay == 0);
    REQUIRE(kept(&history, DENSE, 0, ROWS, &replay) == 0);
    REQUIRE(elisa_learn_device_replay_bytes(replay) == 4 * (1 + ROWS * (INPUTS + FEATURES + 1)) && elisa_learn_device_replay_bytes(0) == 0);
    REQUIRE(elisa_learn_device_replay_check(replay, batches, BATCHES * BATCH, BATCH) == 0);
    REQUIRE(elisa_learn_device_replay_check(replay, batches, BATCH - 1, BATCH) == SHAPE);
    REQUIRE(elisa_learn_device_replay_check(replay, batches, BATCH, 0) == SHAPE && elisa_learn_device_replay_check(0, batches, BATCH, BATCH) == SHAPE);
    REQUIRE(elisa_learn_device_replay_check(replay, beyond, BATCH, BATCH) == NO_SUCH);
    REQUIRE(elisa_learn_device_network_open(network, device, &copy, 1, message, sizeof message) == 0);
    REQUIRE(trained(0, replay, batches, BATCH, fastest, losses, NULL) == SHAPE && trained(copy, 0, batches, BATCH, fastest, losses, NULL) == SHAPE);
    REQUIRE(trained(copy, replay, batches, BATCH - 1, fastest, losses, NULL) == SHAPE);
    REQUIRE(trained(copy, replay, beyond, BATCH, fastest, losses, NULL) == NO_SUCH);
    REQUIRE(trained(copy, replay, batches, BATCH, unknown, losses, NULL) == SETTING);
    REQUIRE(trained(copy, replay, batches, BATCHES * BATCH, fastest, losses, &cancelled) == CANCELLED);
    REQUIRE(elisa_learn_network_lend(same, found, 4) == 0);
    REQUIRE(furthest(network, (const float *)(uintptr_t)found[2], (size_t)found[3]) == 0);
    elisa_learn_device_replay_release(replay);
    elisa_learn_device_replay_release(0);
    elisa_learn_device_network_close(copy);
    REQUIRE(elisa_learn_network_disown(network) == 0 && elisa_learn_network_disown(same) == 0);
}

typedef struct {
    uint64_t copy, replay;
    int asks;
} Taught;

/* Asks a copy that learns in blocks to learn from the replay too. */
static int32_t meddles(void *context, uint32_t kind, uint64_t block, uint64_t steps, double *losses, uint64_t count) {
    Taught *taught_there = context;
    double loss = 7;
    (void)kind, (void)block, (void)steps, (void)losses, (void)count;
    REQUIRE(trained(taught_there->copy, taught_there->replay, batches, BATCH, (ElisaLearnReplayPlan){0}, &loss, NULL) == RUNNING);
    taught_there->asks++;
    return 0;
}

/* A copy takes no replay while it is learning from something else. */
static void takes_turns(void) {
    static const float inputs[BATCH * INPUTS], targets[BATCH * FEATURES * ACTIONS];
    ElisaLearnNetworkRule dense = {.dt = 0.1, .tau_m = 0.4, .tau_r = 0.1, .eta = 0.01};
    ElisaLearnBlockPlan plan = {.length = 1, .forgetting = 0.99, .damping = 0.1, .curvature_decay = 0.95, .step_bound = 0.02};
    ElisaLearnBlockDetails details = {0};
    const uint64_t network = owned(0);
    const double rate = 0.01;
    Taught all = {0};
    ElisaLearnBlockWatcher watcher = {.context = &all, .paused = meddles, .watches = 1};
    double loss;
    REQUIRE(elisa_learn_device_network_open(network, device, &all.copy, 1, message, sizeof message) == 0);
    REQUIRE(kept(&history, DENSE, 0, ROWS, &all.replay) == 0);
    REQUIRE(elisa_learn_device_network_train(all.copy, &dense, &plan, &details, &rate, 1, inputs, BATCH * INPUTS, targets,
                                             BATCH * FEATURES * ACTIONS, &loss, 1, &watcher, message, sizeof message, NULL) == 0);
    REQUIRE(all.asks == 1);
    elisa_learn_device_replay_release(all.replay);
    elisa_learn_device_network_close(all.copy);
    REQUIRE(elisa_learn_network_disown(network) == 0);
}

int main(int count, char **values) {
    if (count < 3) return 0;
    remember();
    REQUIRE(elisa_learn_device_open(values[1], values[2], &device, 1, message, sizeof message) == 0);
    for (int way = 0; way < WAYS; way++)
        for (int composed = 0; composed < 2; composed++) learns(way, composed, way == DENSE ? 2 : 0);
    refuses();
    takes_turns();
    elisa_learn_device_close(device);
    return 0;
}
