/* Runs and trains the library's networks through their copy on a GPU. The backend's name, its folder and a file to write are the arguments.
 * The processor and the block learner that visits a device for each call say what is right. */
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_credit.h"
#include "elisa_learn_networks.h"

enum { BATCH = 4, INPUTS = 2, HIDDEN = 16, OUTPUTS = 1, LAYERS = 2, STEPS = 40, NETWORKS = 2, PROGRESS = 8 };
enum { LENGTH = 5 + 3 * LAYERS + 1, FRAMES = STEPS * BATCH, PARAMETERS = (INPUTS + 1) * HIDDEN + (HIDDEN + 1) * OUTPUTS };
enum { SHAPE = 1, CANCELLED = 5, STORAGE = 6, FORMAT = 7, SETTING = 11, DIVERGED = 12, DEVICE = 21, FOLLOWED = 53, RUNNING = 56 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n%s\n", __LINE__, #condition, (const char *)message); \
            exit(1);                                                  \
        }                                                             \
    } while (0)

typedef struct {
    uint64_t *counts;
    float *cells;
    size_t size;
} Lent;

static float inputs[NETWORKS * FRAMES * INPUTS], targets[NETWORKS * FRAMES];
static uint8_t message[256];
static uint64_t device;
static ElisaLearnNetworkRule rule = {.dt = 0.1, .tau_m = 0.4, .tau_r = 0.4, .eta = 0.05};
static ElisaLearnBlockWatcher nobody = {0};
static ElisaLearnBlockDetails nothing = {0};

/* Networks of the library's own, COUNT of them. */
static uint64_t owned(size_t count) {
    const uint64_t widths[LAYERS + 1] = {INPUTS, HIDDEN, OUTPUTS}, activations[LAYERS] = {1, 0}, extras[LAYERS] = {0, 0};
    uint64_t counts[LENGTH], network = 0;
    REQUIRE(elisa_learn_network_describe(counts, LENGTH, BATCH, widths, LAYERS + 1, activations, LAYERS, extras, LAYERS, 0) == 0);
    const size_t size = count * (size_t)elisa_learn_network_cells(counts, LENGTH);
    float *cells = calloc(size, sizeof *cells);
    REQUIRE(cells != NULL && elisa_learn_network_begin(counts, LENGTH, cells, size, 1) == 0);
    REQUIRE(elisa_learn_network_own(counts, LENGTH, cells, size, &network, 1) == 0);
    free(cells);
    return network;
}

static uint64_t copied(uint64_t network) {
    uint64_t copy = 0;
    const int32_t status = elisa_learn_device_network_open(network, device, &copy, 1, message, sizeof message);
    if (status != 0) fprintf(stderr, "%s\n", (const char *)message);
    REQUIRE(status == 0 && copy != 0);
    return copy;
}

static Lent lent(uint64_t network) {
    uint64_t found[4];
    REQUIRE(elisa_learn_network_lend(network, found, 4) == 0 && found[1] == LENGTH);
    return (Lent){(uint64_t *)(uintptr_t)found[0], (float *)(uintptr_t)found[2], (size_t)found[3]};
}

static void close_both(uint64_t copy, uint64_t network) {
    elisa_learn_device_network_close(copy);
    REQUIRE(elisa_learn_network_disown(network) == 0);
}

static double furthest(const float *first, const float *second, size_t count) {
    double most = 0;
    for (size_t index = 0; index < count; index++) most = fmax(most, fabs((double)first[index] - second[index]));
    return most;
}

static int32_t ran(uint64_t copy, ElisaLearnNetworkRule *asked, ElisaLearnDeviceChunk chunk, size_t count, float *losses,
                   float *rates, size_t recorded) {
    return elisa_learn_device_network_run(copy, asked, &chunk, inputs, count * FRAMES * INPUTS, targets, count * FRAMES, losses,
                                          count, rates, recorded, message, sizeof message);
}

/* The networks of a copy that have taken different numbers of Adam steps learn as each does on a copy of its own. */
static void goes_by_its_own_steps(void) {
    const uint64_t steps[NETWORKS][2] = {{4, 3}, {60, 50}};
    const uint64_t whole = owned(NETWORKS);
    const Lent both = lent(whole);
    const size_t size = both.size / NETWORKS;
    ElisaLearnNetworkRule asked = rule;
    float losses[NETWORKS], loss;
    uint64_t counts[LENGTH + 2 * NETWORKS], network = 0, former, found[4];
    asked.eta = 0.002, asked.momentum = 0.9, asked.second_decay = 0.999, asked.epsilon = 1e-8, asked.adam = 1;
    memcpy(counts, both.counts, LENGTH * sizeof *counts);
    memcpy(counts + 2, steps[0], sizeof steps[0]);
    memcpy(counts + LENGTH, steps, sizeof steps);
    REQUIRE(elisa_learn_network_own(counts, LENGTH + 2, both.cells, both.size, &network, 1) == SHAPE);
    REQUIRE(elisa_learn_network_own(counts, LENGTH + 2 * NETWORKS, both.cells, both.size, &network, 1) == 0);
    const uint64_t copy = copied(network);
    REQUIRE(elisa_learn_device_network_remember(copy, 2, &former, 1, message, sizeof message) == 0);
    REQUIRE(elisa_learn_network_disown(former) == 0);
    for (int chunk = 0; chunk < 2; chunk++)
        REQUIRE(ran(copy, &asked, (ElisaLearnDeviceChunk){.supervised = 1}, NETWORKS, losses, NULL, 0) == 0);
    REQUIRE(elisa_learn_network_lend(network, found, 4) == 0 && found[1] == LENGTH + 2 * NETWORKS);
    const uint64_t *learned = (uint64_t *)(uintptr_t)found[0];
    const float *cells = (float *)(uintptr_t)found[2];
    for (size_t one = 0; one < NETWORKS; one++) {
        uint64_t alone = 0;
        memcpy(counts + 2, steps[one], sizeof steps[one]);
        REQUIRE(elisa_learn_network_own(counts, LENGTH, both.cells + one * size, size, &alone, 1) == 0);
        const uint64_t plain = copied(alone);
        REQUIRE(elisa_learn_device_network_remember(plain, 2, &former, 1, message, sizeof message) == 0);
        REQUIRE(elisa_learn_network_disown(former) == 0);
        ElisaLearnDeviceChunk chunk = {.supervised = 1};
        for (int turn = 0; turn < 2; turn++)
            REQUIRE(elisa_learn_device_network_run(plain, &asked, &chunk, inputs + one * FRAMES * INPUTS, FRAMES * INPUTS,
                                                   targets + one * FRAMES, FRAMES, &loss, 1, NULL, 0, message, sizeof message) == 0);
        const Lent own = lent(alone);
        REQUIRE(loss == losses[one] && memcmp(own.cells, cells + one * own.size, own.size * sizeof *cells) == 0);
        REQUIRE(own.counts[3] == steps[one][1] + 2 * STEPS && memcmp(own.counts + 2, learned + LENGTH + 2 * one, 2 * sizeof *learned) == 0);
        close_both(plain, alone);
    }
    close_both(copy, network);
    REQUIRE(elisa_learn_network_disown(whole) == 0);
}

/* Chunks a step at a time end as on the processor, and `lend` brings back what the copy learned. */
static void learns_as_the_processor(size_t count, int adam) {
    const uint64_t network = owned(count), other = owned(count), copy = copied(network);
    const Lent before = lent(network);
    uint64_t former = 0, unused = 0;
    float losses[NETWORKS];
    double expected[NETWORKS];
    ElisaLearnNetworkRule asked = rule;
    if (adam) {
        asked.eta = 0.002, asked.momentum = 0.9, asked.second_decay = 0.999, asked.epsilon = 1e-8, asked.adam = 1;
        REQUIRE(ran(copy, &asked, (ElisaLearnDeviceChunk){.supervised = 1}, count, losses, NULL, 0) == SETTING);
        REQUIRE(elisa_learn_device_network_remember(copy, 2, &former, 1, message, sizeof message) == 0 && former != 0);
        REQUIRE(elisa_learn_network_remember(other, 2, &unused, 1) == 0 && elisa_learn_network_disown(unused) == 0);
        /* The former cells can still be read. */
        REQUIRE(before.cells[0] == lent(former).cells[0]);
    }
    for (int chunk = 0; chunk < 3; chunk++) {
        const Lent host = lent(other);
        REQUIRE(ran(copy, &asked, (ElisaLearnDeviceChunk){.supervised = 1}, count, losses, NULL, 0) == 0);
        REQUIRE(elisa_learn_network_train(host.counts, LENGTH, host.cells, host.size, &asked, inputs, count * FRAMES * INPUTS,
                                          targets, count * FRAMES, expected, count) == 0);
        for (size_t index = 0; index < count; index++) REQUIRE(fabs(losses[index] - expected[index]) < 1e-5);
    }
    const Lent learned = lent(network), host = lent(other);
    REQUIRE(learned.size == host.size && furthest(learned.cells, host.cells, host.size) < 1e-4);
    REQUIRE(memcmp(learned.counts, host.counts, LENGTH * sizeof *host.counts) == 0 && learned.counts[2] == 3 * STEPS);
    REQUIRE(elisa_learn_network_disown(network) == FOLLOWED);
    if (former != 0) REQUIRE(elisa_learn_network_disown(former) == 0);
    close_both(copy, network);
    REQUIRE(elisa_learn_network_disown(other) == 0);
}

/* One network's rates from rest, driven by SIGNALS or, where these are NULL, by nothing. */
static int32_t driven_by(const float *signals, uint64_t copy, const ElisaLearnNetworkRule *still, const ElisaLearnDeviceChunk *way, float *rates) {
    float loss;
    REQUIRE(elisa_learn_device_network_rest(copy, message, sizeof message) == 0);
    return elisa_learn_device_network_run(copy, still, way, inputs, FRAMES * INPUTS, signals, signals == NULL ? 0 : FRAMES, &loss, 1, rates, FRAMES,
                                          message, sizeof message);
}

/* A chunk that learns nothing answers alike in blocks, step by step and timed, and leaves the weights alone. */
static void answers(void) {
    const uint64_t network = owned(1), copy = copied(network);
    ElisaLearnDeviceChunk ways[] = {{.recorded = LAYERS}, {.recorded = LAYERS, .timed = 1}, {.recorded = LAYERS, .block = 8}};
    static float first[FRAMES], other[FRAMES];
    ElisaLearnDeviceReport report;
    ElisaLearnNetworkRule still = rule;
    float loss, weight = lent(network).cells[0];
    still.eta = 0;
    for (size_t way = 0; way < 3; way++) {
        REQUIRE(elisa_learn_device_network_rest(copy, message, sizeof message) == 0);
        REQUIRE(ran(copy, &still, ways[way], 1, &loss, way == 0 ? first : other, FRAMES) == 0);
        REQUIRE(elisa_learn_device_network_report(copy, &report) == 0 && report.failed == 0 && report.bytes > 0 && report.seconds > 0);
        REQUIRE((report.forward_seconds > 0) == (way == 1));
        if (way > 0) REQUIRE(furthest(first, other, FRAMES) < 1e-5);
    }
    static const float zeros[FRAMES];
    for (size_t way = 0; way < 3; way++) {
        REQUIRE(driven_by(zeros, copy, &still, &ways[way], first) == 0 && driven_by(NULL, copy, &still, &ways[way], other) == 0);
        REQUIRE(memcmp(first, other, sizeof first) == 0);
        ways[way].supervised = 1;
        REQUIRE(driven_by(NULL, copy, &still, &ways[way], other) == SHAPE);
        ways[way].supervised = 0;
    }
    REQUIRE(lent(network).cells[0] == weight);
    REQUIRE(ran(copy, &rule, ways[2], 1, &loss, other, FRAMES) == SETTING);
    REQUIRE(ran(copy, &still, ways[0], 1, &loss, other, FRAMES - 1) == SHAPE);
    close_both(copy, network);
}

/* A trial says what the network here says and leaves the copy as it is. */
static void is_tried(size_t count, uint32_t onward, uint64_t copies) {
    const uint64_t network = owned(count), copy = copied(network);
    ElisaLearnNetworkTrial trial = {.onward = onward, .copies = copies};
    static float rates[2 * NETWORKS * FRAMES], expected[2 * NETWORKS * FRAMES];
    double losses[NETWORKS], wanted[NETWORKS];
    float loss[NETWORKS];
    const size_t steps = count * FRAMES * copies;
    REQUIRE(ran(copy, &rule, (ElisaLearnDeviceChunk){.supervised = 1}, count, loss, NULL, 0) == 0);
    REQUIRE(elisa_learn_device_network_answer(copy, &rule, &trial, inputs, count * FRAMES * INPUTS, rates, steps, message, sizeof message) == 0);
    REQUIRE(elisa_learn_device_network_judge(copy, &rule, &trial, inputs, count * FRAMES * INPUTS, targets, count * FRAMES, losses, count,
                                             message, sizeof message) == 0);
    const Lent host = lent(network);
    REQUIRE(host.counts[2] == STEPS);
    REQUIRE(elisa_learn_network_answer(host.counts, LENGTH, host.cells, host.size, &rule, &trial, inputs, count * FRAMES * INPUTS, expected, steps) == 0);
    REQUIRE(elisa_learn_network_judge(host.counts, LENGTH, host.cells, host.size, &rule, &trial, inputs, count * FRAMES * INPUTS, targets,
                                      count * FRAMES, wanted, count) == 0);
    REQUIRE(furthest(rates, expected, steps) < 1e-5);
    for (size_t index = 0; index < count; index++) REQUIRE(fabs(losses[index] - wanted[index]) < 1e-5);
    REQUIRE(elisa_learn_device_network_answer(copy, &rule, &trial, inputs, 1, rates, steps, message, sizeof message) == SHAPE);
    REQUIRE(elisa_learn_device_network_judge(0, &rule, &trial, inputs, 0, targets, 0, losses, count, message, sizeof message) == SHAPE);
    close_both(copy, network);
}

static uint64_t kept(const float *values, size_t count) {
    uint64_t frames = 0;
    uint64_t address = 0;
    REQUIRE(elisa_learn_device_frames_keep(device, values, count, &frames, 1, message, sizeof message) == 0 && frames != 0);
    REQUIRE(elisa_learn_device_frames_address(frames, &address, 1) == 0 && address != 0);
    return frames;
}

/* A chunk of frames that the device has teaches what the same frames do from here. */
static void reads_kept_frames(size_t count) {
    const uint64_t network = owned(count), other = owned(count), copy = copied(network), plain = copied(other);
    const uint64_t given = kept(inputs, count * FRAMES * INPUTS), wanted = kept(targets, count * FRAMES);
    ElisaLearnDeviceChunk chunk = {.supervised = 1}, blocks = {.supervised = 1, .block = 8};
    float losses[NETWORKS], expected[NETWORKS];
    for (int turn = 0; turn < 2; turn++) {
        REQUIRE(elisa_learn_device_network_run_kept(copy, &rule, &chunk, given, wanted, losses, count, NULL, 0, message, sizeof message) == 0);
        REQUIRE(ran(plain, &rule, chunk, count, expected, NULL, 0) == 0);
        for (size_t index = 0; index < count; index++) REQUIRE(fabs((double)losses[index] - expected[index]) < 1e-5);
    }
    REQUIRE(furthest(lent(network).cells, lent(other).cells, lent(other).size) < 1e-4);
    REQUIRE(elisa_learn_device_network_run_kept(copy, &rule, &chunk, wanted, given, losses, count, NULL, 0, message, sizeof message) == SHAPE);
    REQUIRE(elisa_learn_device_network_run_kept(copy, &rule, &blocks, given, wanted, losses, count, NULL, 0, message, sizeof message) == SETTING);
    elisa_learn_device_frames_release(given);
    elisa_learn_device_frames_release(wanted);
    close_both(copy, network);
    close_both(plain, other);
}

typedef struct {
    uint64_t copy;
    int calls, last;
    float scale;
} Seen;

typedef struct {
    uint64_t network;
    float weight;
} Reader;

/* Scales every gradient, and gives the training up at call `last`. */
static int32_t looked(void *context, uint32_t kind, uint64_t block, uint64_t steps, double *losses, uint64_t count) {
    Seen *seen = context;
    float gradient[PARAMETERS];
    REQUIRE(steps == 10 && count == 1 && losses[0] >= 0 && block < STEPS / 10);
    if (kind == 0) {
        REQUIRE(elisa_learn_device_network_gradient(seen->copy, 0, gradient, PARAMETERS, message, sizeof message) == 0);
        for (size_t index = 0; index < PARAMETERS; index++) gradient[index] *= seen->scale;
        REQUIRE(elisa_learn_device_network_replace_gradient(seen->copy, 0, gradient, PARAMETERS, message, sizeof message) == 0);
    }
    return ++seen->calls == seen->last;
}

static ElisaLearnBlockPlan planned(uint32_t curvature, double floor) {
    return (ElisaLearnBlockPlan){.length = 10, .forgetting = 0.99, .damping = 0.1, .damping_floor = floor, .curvature_decay = 0.95,
                                 .step_bound = 0.02, .calibrated = 1, .curvature = curvature, .probe_every = 2, .invert_every = 1,
                                 .trust = curvature != 0};
}

static int32_t taught(uint64_t copy, ElisaLearnBlockPlan *plan, double rate, double *loss, ElisaLearnBlockWatcher *watcher) {
    return elisa_learn_device_network_train(copy, &rule, plan, &nothing, &rate, 1, inputs, FRAMES * INPUTS, targets, FRAMES, loss, 1, watcher,
                                            message, sizeof message, NULL);
}

typedef struct {
    float scale;
    /* The number of the question or pause at which the training is to end, or 0. */
    int ending, giving_up;
    int asked, flagged, pauses, kinds;
    size_t numbers;
} Part;

static int32_t asked(void *context, uint32_t cancelled) {
    Part *part = context;
    part->flagged += cancelled != 0;
    return ++part->asked == part->ending;
}

/* Scales every gradient. */
static int32_t shared(void *context, uint32_t kind, uint64_t block, uint64_t steps, float *numbers, uint64_t count, double *losses,
                      uint64_t networks) {
    Part *part = context;
    REQUIRE(steps == 10 && networks == 1 && losses[0] >= 0 && block < STEPS / 10 && (numbers == NULL) == (kind == 2) &&
            (count == 0) == (kind == 2));
    part->kinds |= 1 << kind;
    if (kind == 0) part->numbers = (size_t)count;
    for (uint64_t index = 0; kind == 0 && part->scale != 1 && index < count; index++) numbers[index] *= part->scale;
    return ++part->pauses == part->giving_up;
}

static int32_t taught_with(uint64_t copy, ElisaLearnBlockPlan *plan, double rate, double *loss, Part *part, uint32_t *cancelled) {
    ElisaLearnBlockPartner partner = {.context = part, .ends = asked, .paused = shared};
    return elisa_learn_device_network_train_with(copy, &rule, plan, &nothing, &rate, 1, inputs, FRAMES * INPUTS, targets, FRAMES, loss, 1,
                                                 &partner, message, sizeof message, cancelled);
}

/* A partner is asked before a pass and before every block, sees all that each has left, and what it puts there is what is learned. */
static void takes_part(uint32_t curvature, double floor) {
    const uint64_t networks[2] = {owned(1), owned(1)}, copies[2] = {copied(networks[0]), copied(networks[1])};
    ElisaLearnBlockPlan plan = planned(curvature, floor), plain = {.length = 10, .forgetting = 0.99}, other = plain;
    Part silent = {.scale = 1}, ending = {.scale = 1, .ending = 4};
    uint32_t cancelled = 1;
    double loss, expected;
    REQUIRE(taught_with(0, &plan, 0.05, &loss, &silent, NULL) == SHAPE);
    REQUIRE(taught(copies[0], &plan, 0.05, &expected, &nobody) == 0);
    REQUIRE(taught_with(copies[1], &plan, 0.05, &loss, &silent, NULL) == 0 && fabs(loss - expected) < 1e-6);
    REQUIRE(silent.asked == STEPS / 10 + 1 && silent.kinds == (curvature != 0 ? 7 : 1));
    REQUIRE(silent.numbers == PARAMETERS + 3 * (HIDDEN + 1));
    REQUIRE(furthest(lent(networks[0]).cells, lent(networks[1]).cells, lent(networks[0]).size) < 1e-5);
    for (int place = 0; place < 2; place++) close_both(copies[place], networks[place]);
    if (curvature != 0) return;

    const uint64_t halved = owned(1), slower = owned(1), one = copied(halved), two = copied(slower);
    REQUIRE(taught_with(one, &plain, 0.05, &loss, &(Part){.scale = 0.5f}, NULL) == 0);
    REQUIRE(taught_with(two, &other, 0.025, &expected, &(Part){.scale = 1}, NULL) == 0 && fabs(loss - expected) < 1e-6);
    REQUIRE(furthest(lent(halved).cells, lent(slower).cells, lent(halved).size) < 1e-6);
    REQUIRE(taught_with(one, &plain, 0.05, &loss, &ending, &cancelled) == CANCELLED && lent(halved).counts[2] == STEPS + 20);
    REQUIRE(ending.flagged == 4 && ending.pauses == 2);
    REQUIRE(taught_with(one, &plain, 0.05, &loss, &(Part){.scale = NAN}, NULL) == DIVERGED);
    close_both(one, halved);
    close_both(two, slower);
}

/* Blocks learn as `elisa_learn_blocks_train` learns on the same device, and go on from call to call. */
static void learns_in_blocks(uint32_t curvature, double floor) {
    const uint64_t network = owned(1), other = owned(1), copy = copied(network);
    ElisaLearnBlockPlan plan = planned(curvature, floor);
    const Lent host = lent(other);
    const size_t kept = (size_t)elisa_learn_blocks_values(host.counts, LENGTH, 1, &plan);
    const double rates[3] = {0.05, 0.05, 0.05};
    uint64_t progress[PROGRESS];
    double *values = calloc(kept, sizeof *values), loss, expected[3], seconds[4], damping;
    ElisaLearnDeviceReport report;
    REQUIRE(values != NULL);
    REQUIRE(elisa_learn_blocks_begin(host.counts, LENGTH, host.cells, host.size, progress, PROGRESS, values, kept, &plan) == 0);
    REQUIRE(elisa_learn_blocks_train(host.counts, LENGTH, host.cells, host.size, progress, PROGRESS, values, kept, &rule, &plan, rates,
                                     3, inputs, FRAMES * INPUTS, targets, FRAMES, expected, 3, seconds, 4, device, message,
                                     sizeof message, NULL) == 0);
    for (int pass = 0; pass < 3; pass++) {
        REQUIRE(taught(copy, &plan, rates[pass], &loss, &nobody) == 0);
        REQUIRE(fabs(loss - expected[pass]) < 1e-5);
    }
    REQUIRE(furthest(lent(network).cells, host.cells, host.size) < 1e-4);
    REQUIRE(elisa_learn_device_network_report(copy, &report) == 0 && report.continues == 1);
    for (uint32_t continues = 0; continues < 2; continues++) {
        REQUIRE(elisa_learn_device_network_follow_on(copy, continues, message, sizeof message) == 0);
        REQUIRE(elisa_learn_device_network_report(copy, &report) == 0 && report.continues == continues);
    }
    REQUIRE(report.blocks == progress[0] && report.folds == progress[1] && report.kept == progress[2] && report.refused == progress[3]);
    REQUIRE((report.curvature != 0) == (curvature != 0) && (floor >= 0.001 || report.curvature != 1));
    REQUIRE(elisa_learn_device_network_dampings(copy, &damping, 1) == 0);
    REQUIRE(curvature == 0 || damping == values[0]);
    free(values);
    close_both(copy, network);
    REQUIRE(elisa_learn_network_disown(other) == 0);
}

/* What a copy has learned goes on on another, and on the processor. */
static void moves_learning(uint32_t curvature, double floor) {
    const uint64_t network = owned(1), copy = copied(network);
    ElisaLearnBlockPlan plan = planned(curvature, floor);
    uint64_t other = 0, learning = 0, progress[PROGRESS];
    double rate = 0.04, loss, expected, damping;
    REQUIRE(taught(copy, &plan, 0.05, &loss, &nobody) == 0);
    const Lent first = lent(network);
    const size_t kept = (size_t)elisa_learn_device_network_learning_values(copy);
    REQUIRE(kept == elisa_learn_blocks_values(first.counts, LENGTH, 1, &plan) && elisa_learn_device_network_learning_values(0) == 0);
    double *values = calloc(kept, sizeof *values);
    REQUIRE(values != NULL);
    REQUIRE(elisa_learn_device_network_learning_read(copy, progress, PROGRESS, values, kept - 1, message, sizeof message) == SHAPE);
    REQUIRE(elisa_learn_device_network_learning_read(copy, progress, PROGRESS, values, kept, message, sizeof message) == 0);
    REQUIRE(elisa_learn_network_own(first.counts, LENGTH, first.cells, first.size, &other, 1) == 0);
    const uint64_t next = copied(other);
    REQUIRE(elisa_learn_device_network_learning_write(next, progress, PROGRESS, values, kept - 1, message, sizeof message) == SHAPE);
    REQUIRE(elisa_learn_device_network_learning_write(next, progress, PROGRESS, values, kept, message, sizeof message) == 0);
    REQUIRE(elisa_learn_device_network_dampings(next, &damping, 1) == 0 && damping == values[0]);

    uint64_t counts[LENGTH];
    float *cells = calloc(first.size, sizeof *cells);
    REQUIRE(cells != NULL);
    memcpy(counts, first.counts, sizeof counts);
    memcpy(cells, first.cells, first.size * sizeof *cells);
    REQUIRE(elisa_learn_block_learning_open(counts, LENGTH, 1, &learning, 1) == 0);
    REQUIRE(elisa_learn_block_learning_write(learning, counts, LENGTH, cells, first.size, progress, PROGRESS, values, kept) == 0);
    REQUIRE(taught(copy, &plan, rate, &expected, &nobody) == 0);
    REQUIRE(taught(next, &plan, rate, &loss, &nobody) == 0 && loss == expected);
    REQUIRE(furthest(lent(network).cells, lent(other).cells, first.size) == 0);
    REQUIRE(elisa_learn_block_learning_train(learning, counts, LENGTH, cells, first.size, &rule, &plan, &nothing, &rate, 1, inputs, FRAMES * INPUTS,
                                             targets, FRAMES, &loss, 1, NULL, NULL) == 0);
    REQUIRE(fabs(loss - expected) < 1e-5 && furthest(lent(network).cells, cells, first.size) < 1e-4);
    REQUIRE(elisa_learn_block_learning_close(learning) == 0);
    free(cells);
    free(values);
    close_both(copy, network);
    close_both(next, other);
}

/* A network, its copy on the device or what it learns in blocks on the processor, and the curvature's floor. */
typedef struct {
    uint64_t network, copy, learning;
    size_t count;
    double floor;
} Taught;

static Taught begun(uint64_t network, int there, size_t count, double floor) {
    Taught all = {.network = network, .copy = there ? copied(network) : 0, .count = count, .floor = floor};
    REQUIRE(there || elisa_learn_block_learning_open(lent(network).counts, LENGTH, count, &all.learning, 1) == 0);
    return all;
}

static void let_go(Taught all) {
    if (all.copy != 0) elisa_learn_device_network_close(all.copy);
    else REQUIRE(elisa_learn_block_learning_close(all.learning) == 0);
    REQUIRE(elisa_learn_network_disown(all.network) == 0);
}

static size_t learned_by(Taught all, uint64_t *progress, double *values, size_t room) {
    const size_t kept = (size_t)(all.copy != 0 ? elisa_learn_device_network_learning_values(all.copy) : elisa_learn_block_learning_values(all.learning));
    REQUIRE(kept <= room);
    REQUIRE((all.copy != 0 ? elisa_learn_device_network_learning_read(all.copy, progress, PROGRESS, values, kept, message, sizeof message)
                           : elisa_learn_block_learning_read(all.learning, progress, PROGRESS, values, kept)) == 0);
    return kept;
}

static void with_room(uint64_t copy, uint64_t network, uint64_t moments) {
    uint64_t former = 0;
    REQUIRE((copy != 0 ? elisa_learn_device_network_remember(copy, moments, &former, 1, message, sizeof message)
                       : elisa_learn_network_remember(network, moments, &former, 1)) == 0);
    REQUIRE(former == 0 || elisa_learn_network_disown(former) == 0);
}

/* The same network with room for its moments, made from all that can be read of the first, which goes. */
static Taught made_from(Taught all, uint64_t moments) {
    static double values[4096];
    uint64_t progress[PROGRESS], network = 0;
    const size_t kept = learned_by(all, progress, values, 4096);
    const Lent from = lent(all.network);
    REQUIRE(elisa_learn_network_own(from.counts, LENGTH, from.cells, from.size, &network, 1) == 0);
    with_room(0, network, moments);
    const Taught next = begun(network, all.copy != 0, all.count, all.floor);
    const Lent own = lent(network);
    REQUIRE((next.copy != 0 ? elisa_learn_device_network_learning_write(next.copy, progress, PROGRESS, values, kept, message, sizeof message)
                            : elisa_learn_block_learning_write(next.learning, own.counts, LENGTH, own.cells, own.size, progress, PROGRESS, values, kept)) == 0);
    let_go(all);
    return next;
}

/* One call: plain (p), with momentum (m) or Adam (a), or along a curvature (c), whose first step settles its floor and bound. */
static void taught_by(Taught all, char way, int settled, double *losses) {
    ElisaLearnNetworkRule asked = rule;
    ElisaLearnBlockPlan plan = planned(way == 'c', way == 'c' ? all.floor : 0);
    const double rate = way == 'c' ? 0.3 : way == 'a' ? 0.005 : 0.02;
    const size_t count = all.count;
    if (way == 'm') asked.momentum = 0.8;
    if (way == 'a') asked.adam = 1, asked.momentum = 0.9, asked.second_decay = 0.999, asked.epsilon = 1e-4;
    if (settled) plan.damping_floor *= 2, plan.step_bound *= 2;
    const Lent now = lent(all.network);
    REQUIRE((all.copy != 0 ? elisa_learn_device_network_train(all.copy, &asked, &plan, &nothing, &rate, 1, inputs, count * FRAMES * INPUTS, targets,
                                                              count * FRAMES, losses, count, &nobody, message, sizeof message, NULL)
                           : elisa_learn_block_learning_train(all.learning, now.counts, LENGTH, now.cells, now.size, &asked, &plan, &nothing, &rate, 1,
                                                              inputs, count * FRAMES * INPUTS, targets, count * FRAMES, losses, count, NULL, NULL)) == 0);
}

/* A network that gets room for momentum or Adam keeps all that it has learned in blocks, on the device and on the processor. */
static void forgets_nothing(const char *ways, size_t count, double floor) {
    static double kept[4096], expected[4096];
    double losses[2][NETWORKS], wanted[NETWORKS];
    uint64_t progress[2][PROGRESS], counted[PROGRESS];
    Taught grown[2], made[2];
    for (int there = 0; there < 2; there++) {
        grown[there] = begun(owned(count), there, count, floor);
        made[there] = begun(owned(count), there, count, floor);
    }
    for (size_t call = 0; ways[call] != 0; call++) {
        const uint64_t moments = ways[call] == 'a' ? 2 : ways[call] == 'm';
        for (int there = 0; there < 2; there++) {
            if (lent(grown[there].network).counts[4] < moments) {
                with_room(grown[there].copy, grown[there].network, moments);
                made[there] = made_from(made[there], moments);
            }
            taught_by(grown[there], ways[call], call > 0, losses[there]);
            taught_by(made[there], ways[call], 0, wanted);
            const Lent own = lent(grown[there].network), other = lent(made[there].network);
            REQUIRE(memcmp(losses[there], wanted, count * sizeof *wanted) == 0);
            REQUIRE(own.size == other.size && memcmp(own.cells, other.cells, own.size * sizeof *own.cells) == 0);
            const size_t values = learned_by(grown[there], progress[there], kept, 4096);
            REQUIRE(learned_by(made[there], counted, expected, 4096) == values && memcmp(kept, expected, values * sizeof *kept) == 0);
            REQUIRE(memcmp(progress[there], counted, 6 * sizeof *counted) == 0);
        }
        /* Both count the same blocks and folds, and learn the same but for rounding. */
        REQUIRE(memcmp(progress[0], progress[1], 5 * sizeof *counted) == 0);
        for (size_t one = 0; one < count; one++) REQUIRE(fabs(losses[0][one] - losses[1][one]) < 1e-3 * losses[0][one]);
    }
    for (int there = 0; there < 2; there++) let_go(grown[there]), let_go(made[there]);
}

/* A refusal names the setting, before anything runs. */
static void names_the_mistake(void) {
    const uint64_t network = owned(1), copy = copied(network);
    ElisaLearnBlockPlan good = planned(1, 0.01), wrong[8];
    ElisaLearnBlockDetails details = {.samples = {.first = 9, .whole = 10}}, unknown = {.device = {.passes = 77}};
    static const char *const names[8] = {"block", "forgetting", "whiten", "whiten_band", "curvature_decay", "step_bound", "probe_every", "invert_every"};
    double loss;
    for (size_t index = 0; index < 8; index++) wrong[index] = good;
    wrong[0].length = 0, wrong[1].forgetting = 1.5, wrong[2].whiten = -1, wrong[3].whiten_band = NAN;
    wrong[4].curvature_decay = 1, wrong[5].step_bound = INFINITY, wrong[6].probe_every = 0, wrong[7].invert_every = 0;
    REQUIRE(elisa_learn_blocks_check(&good, &nothing, 0.1, BATCH, message, sizeof message) == 0 && message[0] == 0);
    for (size_t index = 0; index < 8; index++) {
        REQUIRE(elisa_learn_blocks_check(&wrong[index], &nothing, 0.1, BATCH, message, sizeof message) == SETTING);
        REQUIRE(strstr((const char *)message, names[index]) != NULL);
        message[0] = 0;
        REQUIRE(taught(copy, &wrong[index], 0.05, &loss, &nobody) == SETTING && strstr((const char *)message, names[index]) != NULL);
    }
    REQUIRE(elisa_learn_blocks_check(&good, &details, 0.1, BATCH, message, sizeof message) == SETTING);
    REQUIRE(strstr((const char *)message, "first_sample") != NULL);
    REQUIRE(elisa_learn_blocks_check(&good, &unknown, 0.1, BATCH, message, sizeof message) == SETTING);
    REQUIRE(elisa_learn_blocks_check(&good, &nothing, 0.1, BATCH, message, 0) == 0);
    close_both(copy, network);
}

/* A copy goes on from its file as it would have without, and the block learner here can read it. */
static void goes_on_from(const char *path, uint32_t curvature, double floor, int mixed) {
    const uint64_t network = owned(1), copy = copied(network);
    ElisaLearnBlockPlan plan = planned(curvature, floor), other = planned(!curvature, floor);
    uint64_t numbers[2], sizes[3];
    double loss, expected, damping, before;
    REQUIRE(taught(copy, &plan, 0.05, &loss, &nobody) == 0);
    REQUIRE(elisa_learn_device_network_save(copy, path, message, sizeof message) == 0);
    REQUIRE(elisa_learn_device_network_load(path, device, numbers, 2, message, sizeof message) == 0 && numbers[0] != 0 && numbers[1] != 0);
    REQUIRE(elisa_learn_blocks_saved(path, sizes, 3) == 0 && sizes[0] == LAYERS && sizes[1] == lent(network).size);
    REQUIRE(elisa_learn_device_network_dampings(copy, &before, 1) == 0 && elisa_learn_device_network_dampings(numbers[1], &damping, 1) == 0);
    REQUIRE(damping == before);
    /* Blocks of the other kind may come first. A curvature of the file rests meanwhile. */
    for (int turn = 0; turn < 4; ++turn) {
        ElisaLearnBlockPlan *next = turn < 2 && mixed ? &other : &plan;
        REQUIRE(taught(copy, next, 0.04, &expected, &nobody) == 0 && taught(numbers[1], next, 0.04, &loss, &nobody) == 0 && loss == expected);
        REQUIRE(elisa_learn_device_network_dampings(copy, &before, 1) == 0);
        REQUIRE(elisa_learn_device_network_dampings(numbers[1], &damping, 1) == 0 && damping == before);
    }
    REQUIRE(furthest(lent(network).cells, lent(numbers[0]).cells, lent(network).size) == 0);
    close_both(copy, network);
    close_both(numbers[1], numbers[0]);
}

/* A file that is not there or no checkpoint makes nothing. */
static void refuses_files(const char *path) {
    uint64_t numbers[2] = {7, 7};
    REQUIRE(elisa_learn_device_network_load("no/such/file", device, numbers, 2, message, sizeof message) == STORAGE && numbers[0] == 0 && numbers[1] == 0);
    FILE *file = fopen(path, "wb");
    REQUIRE(file != NULL && fputs("nothing of the kind", file) >= 0 && fclose(file) == 0);
    REQUIRE(elisa_learn_device_network_load(path, device, numbers, 2, message, sizeof message) == FORMAT && numbers[1] == 0);
    REQUIRE(elisa_learn_device_network_save(0, path, message, sizeof message) == SHAPE);
}

/* Reads the network between the blocks, which finds what each has learned. */
static int32_t read(void *context, uint32_t kind, uint64_t block, uint64_t steps, double *losses, uint64_t count) {
    Reader *reader = context;
    (void)kind, (void)steps, (void)losses, (void)count;
    const float weight = lent(reader->network).cells[0];
    REQUIRE(block == 0 || weight != reader->weight);
    reader->weight = weight;
    return 0;
}

/* Whoever reads the network while it learns, and after that, gets the latest weights. */
static void is_read(void) {
    const uint64_t network = owned(1), other = owned(1), copy = copied(network), plain = copied(other);
    ElisaLearnBlockPlan plan = planned(0, 0);
    Reader reader = {.network = network};
    ElisaLearnBlockWatcher watcher = {.context = &reader, .paused = read, .watches = 1};
    double loss, expected;
    REQUIRE(taught(copy, &plan, 0.02, &loss, &watcher) == 0 && taught(plain, &plan, 0.02, &expected, &nobody) == 0);
    REQUIRE(fabs(loss - expected) < 1e-5 && lent(network).cells[0] != reader.weight);
    REQUIRE(furthest(lent(network).cells, lent(other).cells, lent(other).size) < 1e-4);
    close_both(copy, network);
    close_both(plain, other);
}

/* A gradient made twice as long moves the weights as twice the rate does, and a training given up says so. */
static void is_watched(void) {
    const uint64_t network = owned(1), other = owned(1), copy = copied(network), plain = copied(other);
    ElisaLearnBlockPlan plan = planned(0, 0);
    Seen seen = {.copy = copy, .scale = 2};
    ElisaLearnBlockWatcher watcher = {.context = &seen, .paused = looked, .watches = 1};
    double loss, expected;
    REQUIRE(taught(copy, &plan, 0.02, &loss, &watcher) == 0 && seen.calls == STEPS / 10);
    REQUIRE(taught(plain, &plan, 0.04, &expected, &nobody) == 0 && fabs(loss - expected) < 1e-5);
    REQUIRE(furthest(lent(network).cells, lent(other).cells, lent(other).size) < 1e-4);
    seen.last = seen.calls + 2;
    REQUIRE(taught(copy, &plan, 0.02, &loss, &watcher) == CANCELLED);
    REQUIRE(taught(copy, &plan, 0.02, &loss, &nobody) == 0);
    close_both(copy, network);
    close_both(plain, other);
}

/* Sequences with a rate each end as one call for each of them. */
static void takes_each_sequence(uint32_t curvature) {
    const uint64_t network = owned(1), other = owned(1), copy = copied(network), single = copied(other);
    const double rates[4] = {0.05, 0.01, 0.0, 0.03};
    double losses[4], loss;
    ElisaLearnBlockPlan plan = planned(curvature, 0.01);
    plan.sequence = 10, plan.calibrated = 0, plan.trust = 0;
    REQUIRE(elisa_learn_device_network_train_each(copy, &rule, &plan, &nothing, rates, 4, inputs, FRAMES * INPUTS, targets, FRAMES, losses, 4,
                                                  &nobody, message, sizeof message, NULL) == 0);
    for (size_t sequence = 0; sequence < 4; sequence++) {
        REQUIRE(elisa_learn_device_network_train_each(single, &rule, &plan, &nothing, rates + sequence, 1, inputs + sequence * 10 * BATCH * INPUTS,
                                                      10 * BATCH * INPUTS, targets + sequence * 10 * BATCH, 10 * BATCH, &loss, 1, &nobody,
                                                      message, sizeof message, NULL) == 0);
        REQUIRE(fabs(loss - losses[sequence]) < 1e-5);
    }
    REQUIRE(furthest(lent(network).cells, lent(other).cells, lent(other).size) < 1e-4);
    REQUIRE(lent(network).counts[2] == STEPS);
    close_both(copy, network);
    close_both(single, other);
}

/* Sequences picked from examples teach the same whether the device gathers them or this program does. */
static void picks_examples(uint32_t curvature) {
    enum { EXAMPLES = 8, LONG = 10, SEQUENCES = 3 };
    const uint64_t network = owned(1), other = owned(1), copy = copied(network), plain = copied(other);
    uint64_t there[2] = {0};
    const double rates[SEQUENCES] = {0.05, 0.02, 0.03};
    const uint32_t batches[SEQUENCES * BATCH] = {0, 7, 3, 3, 1, 2, 4, 5, 6, 0, 1, 7}, beyond[SEQUENCES * BATCH] = {EXAMPLES};
    ElisaLearnBlockPlan plan = planned(curvature, 0.01);
    double losses[SEQUENCES], expected[SEQUENCES];
    plan.sequence = LONG, plan.calibrated = 0, plan.trust = 0;
    REQUIRE(elisa_learn_device_network_keep_examples(copy, inputs, EXAMPLES * LONG * INPUTS, targets, EXAMPLES * LONG - 1, there, 2, message,
                                                     sizeof message) == SHAPE);
    REQUIRE(elisa_learn_device_network_keep_examples(copy, inputs, EXAMPLES * LONG * INPUTS, targets, EXAMPLES * LONG, there, 2, message,
                                                     sizeof message) == 0 && there[0] != 0 && there[1] != 0);
    REQUIRE(elisa_learn_device_network_train_examples(copy, &rule, &plan, &nothing, rates, SEQUENCES, inputs, EXAMPLES * LONG * INPUTS, targets,
                                                      EXAMPLES * LONG, there[0], there[1], batches, SEQUENCES * BATCH, losses, SEQUENCES, &nobody,
                                                      message, sizeof message, NULL) == 0);
    REQUIRE(elisa_learn_device_network_train_examples(plain, &rule, &plan, &nothing, rates, SEQUENCES, inputs, EXAMPLES * LONG * INPUTS, targets,
                                                      EXAMPLES * LONG, 0, 0, batches, SEQUENCES * BATCH, expected, SEQUENCES, &nobody,
                                                      message, sizeof message, NULL) == 0);
    for (size_t sequence = 0; sequence < SEQUENCES; sequence++) REQUIRE(fabs(losses[sequence] - expected[sequence]) < 1e-5);
    REQUIRE(furthest(lent(network).cells, lent(other).cells, lent(other).size) < 1e-4);
    REQUIRE(elisa_learn_device_network_train_examples(copy, &rule, &plan, &nothing, rates, SEQUENCES, inputs, EXAMPLES * LONG * INPUTS, targets,
                                                      EXAMPLES * LONG, there[0], there[1], beyond, SEQUENCES * BATCH, losses, SEQUENCES, &nobody,
                                                      message, sizeof message, NULL) == SHAPE);
    elisa_learn_device_frames_release(there[0]);
    elisa_learn_device_frames_release(there[1]);
    close_both(copy, network);
    close_both(plain, other);
}

/* Fits the network, or its likeness behind COPY where that is not 0, as OBSERVER watches, and answers the status. */
static int32_t fitted_by(ElisaLearnFitObserver observer, uint64_t copy, Lent network, double *losses, double *validation, uint64_t *best) {
    const double rates[3] = {0.05, 0.02, 0.01};
    ElisaLearnFitPlan plan = {.copies = 2, .hold = 1, .rested = 1, .restored = 1};
    ElisaLearnFitPlace place = {0};
    uint64_t best_counts[LENGTH], passes[2];
    double seconds[3];
    float *best_cells = calloc(network.size, sizeof *best_cells);
    REQUIRE(best_cells != NULL);
    const int32_t status = copy == 0
        ? elisa_learn_network_fit_observed(network.counts, LENGTH, network.cells, network.size, &rule, &plan, &observer, rates, 3, inputs,
                                           FRAMES * INPUTS, targets, FRAMES, inputs, FRAMES * INPUTS, targets, FRAMES, NULL, 0, NULL, 0, NULL, 0,
                                           losses, 3, validation, 3, NULL, 0, seconds, 3, passes, 2, best_counts, LENGTH, best_cells,
                                           network.size, NULL)
        : elisa_learn_device_network_fit(copy, &rule, &plan, &observer, rates, 3, inputs, FRAMES * INPUTS, targets, FRAMES, inputs,
                                         FRAMES * INPUTS, targets, FRAMES, NULL, 0, NULL, 0, NULL, 0, losses, 3, validation, 3, NULL, 0, seconds,
                                         3, passes, 2, best_counts, LENGTH, best_cells, network.size, &place, message, sizeof message, NULL);
    free(best_cells);
    *best = passes[1];
    return status;
}

static int32_t fitted(uint64_t copy, Lent network, double *losses, double *validation, uint64_t *best) {
    return fitted_by((ElisaLearnFitObserver){.hold = 1}, copy, network, losses, validation, best);
}

typedef struct {
    uint64_t copy, network;
    int asks, last, closes;
} Meanwhile;

/* A fit that times its phases reports them, and teaches what one that does not teaches. */
static void times_a_fit(void) {
    const double rates[2] = {0.05, 0.02};
    const uint64_t networks[2] = {owned(1), owned(1)}, copies[2] = {copied(networks[0]), copied(networks[1])};
    ElisaLearnFitPlan plan = {.copies = 2, .hold = 1, .rested = 1};
    ElisaLearnFitObserver observer = {.hold = 1};
    double losses[2][2], seconds[2];
#define FIT(call, place)                                                                                                                  \
    call(copies[place], &rule, &plan, &observer, rates, 2, inputs, FRAMES * INPUTS, targets, FRAMES, NULL, 0, NULL, 0, NULL, 0, NULL, 0,   \
         NULL, 0, losses[place], 2, NULL, 0, NULL, 0, seconds, 2, passes, 2, NULL, 0, NULL, 0, &(ElisaLearnFitPlace){0}, message,          \
         sizeof message, NULL)
    uint64_t passes[2];
    ElisaLearnDeviceReport report;
    REQUIRE(FIT(elisa_learn_device_network_fit_timed, 0) == 0 && passes[0] == 2);
    REQUIRE(elisa_learn_device_network_report(copies[0], &report) == 0);
    REQUIRE(report.forward_seconds > 0 && report.feedback_seconds > 0 && report.learning_seconds > 0);
    REQUIRE(FIT(elisa_learn_device_network_fit, 1) == 0 && passes[0] == 2);
    REQUIRE(elisa_learn_device_network_report(copies[1], &report) == 0);
    REQUIRE(report.forward_seconds == 0 && report.feedback_seconds == 0 && report.learning_seconds == 0);
#undef FIT
    /* CUDA and ROCm take the phases apart as matrix products, which add up in another order. */
    REQUIRE(fabs(losses[0][0] - losses[1][0]) < 1e-6 && fabs(losses[0][1] - losses[1][1]) < 1e-6);
    for (int place = 0; place < 2; place++) REQUIRE(elisa_learn_device_network_bring_back(copies[place], message, sizeof message) == 0);
    REQUIRE(furthest(lent(networks[0]).cells, lent(networks[1]).cells, lent(networks[0]).size) < 1e-5);
    for (int place = 0; place < 2; place++) close_both(copies[place], networks[place]);
}

/* Asks a copy that learns in blocks for changes, which are refused, and for answers, which it gives. */
static int32_t meddles(void *context, uint32_t kind, uint64_t block, uint64_t steps, double *losses, uint64_t count) {
    Meanwhile *all = context;
    ElisaLearnBlockPlan plan = planned(0, 0);
    ElisaLearnDeviceChunk chunk = {.supervised = 1};
    const ElisaLearnNetworkTrial trial = {.copies = 1};
    double loss = 7, validation[3], damping;
    static double unread[3];
    float found = 7;
    uint64_t former = 7, best, progress[PROGRESS];
    (void)kind, (void)block, (void)steps, (void)losses, (void)count;
    memset(message, 0, sizeof message);
    REQUIRE(taught(all->copy, &plan, 0.02, &loss, &nobody) == RUNNING && loss == 7);
    REQUIRE(strcmp((const char *)message, "elisa_learn_device_network_train") == 0);
    REQUIRE(strcmp((const char *)elisa_learn_running_call(all->copy), "elisa_learn_device_network_train") == 0);
    REQUIRE(ran(all->copy, &rule, chunk, 1, &found, NULL, 0) == RUNNING && found == 7);
    REQUIRE(elisa_learn_device_network_rest(all->copy, message, sizeof message) == RUNNING);
    REQUIRE(elisa_learn_device_network_send(all->copy, message, sizeof message) == RUNNING);
    REQUIRE(elisa_learn_device_network_remember(all->copy, 2, &former, 1, message, sizeof message) == RUNNING && former == 0);
    REQUIRE(fitted(all->copy, lent(all->network), unread, validation, &best) == RUNNING);
    REQUIRE(elisa_learn_device_network_progress(all->copy, progress, PROGRESS, &damping, 1) == 0);
    REQUIRE(elisa_learn_device_network_go_on(all->copy, progress, PROGRESS, &damping, 1) == RUNNING);
    REQUIRE(elisa_learn_network_disown(all->network) == FOLLOWED);
    REQUIRE(elisa_learn_device_network_judge(all->copy, &rule, &trial, inputs, FRAMES * INPUTS, targets, FRAMES, &loss, 1, message, sizeof message) == 0);
    REQUIRE(elisa_learn_device_network_scale(all->copy, 0, 1, message, sizeof message) == 0);
    if (all->closes) elisa_learn_device_network_close(all->copy);
    return ++all->asks == all->last;
}

/* Between the passes of a fit the copy may do anything but go, or change its shape. */
static int32_t uses(void *context, uint64_t pass, uint32_t stage, double *numbers, uint64_t count) {
    Meanwhile *all = context;
    ElisaLearnBlockPlan plan = planned(0, 0);
    uint64_t former = 7;
    float found;
    double loss;
    (void)pass, (void)stage, (void)numbers, (void)count;
    REQUIRE(elisa_learn_device_network_remember(all->copy, 2, &former, 1, message, sizeof message) == RUNNING);
    REQUIRE(strcmp((const char *)message, "elisa_learn_device_network_fit") == 0);
    REQUIRE(ran(all->copy, &rule, (ElisaLearnDeviceChunk){.supervised = 1}, 1, &found, NULL, 0) == 0);
    REQUIRE(taught(all->copy, &plan, 0.02, &loss, &nobody) == 0 && elisa_learn_device_network_rest(all->copy, message, sizeof message) == 0);
    REQUIRE(strcmp((const char *)elisa_learn_running_call(all->copy), "elisa_learn_device_network_fit") == 0);
    if (all->closes) elisa_learn_device_network_close(all->copy);
    all->asks++;
    return 0;
}

/* A copy that runs a function of its caller's is neither changed nor lost, and closes at the end where it was asked to. */
static void is_used_meanwhile(uint32_t curvature) {
    const uint64_t network = owned(1), other = owned(1), copy = copied(network), plain = copied(other);
    ElisaLearnBlockPlan plan = planned(curvature, 0.01);
    Meanwhile all = {.copy = copy, .network = network};
    ElisaLearnBlockWatcher watcher = {.context = &all, .paused = meddles, .watches = 1};
    double loss, expected, losses[3], validation[3];
    uint64_t best;
    REQUIRE(taught(copy, &plan, 0.02, &loss, &watcher) == 0 && taught(plain, &plan, 0.02, &expected, &nobody) == 0);
    REQUIRE(all.asks > 0 && fabs(loss - expected) < 1e-5 && furthest(lent(network).cells, lent(other).cells, lent(other).size) < 1e-4);
    /* The copy is free again after a call that was given up, and after one whose loss grew beyond all numbers. */
    all.last = all.asks + 1;
    REQUIRE(taught(copy, &plan, 0.02, &loss, &watcher) == CANCELLED && taught(copy, &plan, 0.02, &loss, &nobody) == 0);
    REQUIRE(elisa_learn_device_network_rest(copy, message, sizeof message) == 0);
    const ElisaLearnFitObserver observer = {.context = &all, .hold = 1, .watch = uses, .stages = 1};
    all.asks = 0;
    REQUIRE(fitted_by(observer, copy, lent(network), losses, validation, &best) == 0 && all.asks == 3);
    REQUIRE(elisa_learn_network_disown(network) == FOLLOWED);
    all.closes = 1, all.last = 0;
    if (curvature) REQUIRE(taught(copy, &plan, 0.02, &loss, &watcher) == 0);
    else REQUIRE(fitted_by(observer, copy, lent(network), losses, validation, &best) == 0);
    REQUIRE(elisa_learn_network_disown(network) == 0);
    close_both(plain, other);
}

/* A fit ends as on the processor, with the best pass's network on both sides. */
static void fits(void) {
    const uint64_t network = owned(1), other = owned(1), copy = copied(network);
    double losses[3], validation[3], expected[3], held_out[3];
    uint64_t best, wanted;
    REQUIRE(fitted(copy, lent(network), losses, validation, &best) == 0);
    REQUIRE(fitted(0, lent(other), expected, held_out, &wanted) == 0 && best == wanted);
    for (size_t pass = 0; pass < 3; pass++) REQUIRE(fabs(losses[pass] - expected[pass]) < 1e-5 && fabs(validation[pass] - held_out[pass]) < 1e-5);
    REQUIRE(elisa_learn_device_network_bring_back(copy, message, sizeof message) == 0);
    REQUIRE(furthest(lent(network).cells, lent(other).cells, lent(other).size) < 1e-4);
    REQUIRE(lent(network).counts[2] == lent(other).counts[2]);
    close_both(copy, network);
    REQUIRE(elisa_learn_network_disown(other) == 0);
}

static int32_t practised(uint64_t copy, ElisaLearnCreditBlock *block, size_t steps, double *losses, uint64_t *rounds, uint32_t *cancelled) {
    ElisaLearnCreditRule descent = {.eta = rule.eta};
    ElisaLearnPractice practice = {.weight = 1};
    return elisa_learn_device_network_practise(copy, &descent, block, &practice, NULL, 0, inputs, steps * BATCH * INPUTS, targets,
                                               FRAMES * OUTPUTS, losses, 3, rounds, 1, message, sizeof message, cancelled);
}

/* Practice for an aim teaches the copy what it teaches the network here, and one that is given up or refused teaches nothing. */
static void practises(void) {
    const uint64_t network = owned(1), other = owned(1), copy = copied(network);
    const Lent host = lent(other);
    ElisaLearnCreditRule descent = {.eta = rule.eta};
    ElisaLearnPractice practice = {.weight = 1};
    ElisaLearnCreditBlock block = {.dt = rule.dt, .tau_m = rule.tau_m, .tau_r = rule.tau_r, .steps = 7, .fresh = 1}, going = block;
    double losses[3], expected[3];
    uint64_t rounds = 0, wanted = 0;
    uint32_t cancelled = 1;
    REQUIRE(practised(0, &block, STEPS, losses, &rounds, NULL) == SHAPE);
    REQUIRE(practised(copy, &block, STEPS - 1, losses, &rounds, NULL) == SHAPE);
    going.fresh = 0;
    REQUIRE(practised(copy, &going, STEPS, losses, &rounds, NULL) == SETTING);
    REQUIRE(practised(copy, &block, STEPS, losses, &rounds, &cancelled) == CANCELLED && rounds == 0);
    REQUIRE(furthest(lent(network).cells, host.cells, host.size) == 0 && lent(network).counts[2] == 0);
    REQUIRE(practised(copy, &block, STEPS, losses, &rounds, NULL) == 0 && rounds == 3);
    REQUIRE(elisa_learn_credit_practise_blocks(host.counts, LENGTH, host.cells, host.size, &descent, &block, &practice, NULL, 0, NULL, 0, inputs,
                                               FRAMES * INPUTS, targets, FRAMES * OUTPUTS, expected, 3, &wanted, 1) == 0 && wanted == 3);
    for (size_t round = 0; round < 3; round++) REQUIRE(fabs(losses[round] - expected[round]) < 1e-5);
    REQUIRE(lent(network).counts[2] == 3 * STEPS && host.counts[2] == 3 * STEPS);
    /* The two leave other activity behind their last step, of which the next practice reads nothing. */
    const Lent learned = lent(network);
    elisa_learn_network_rest(learned.counts, LENGTH, learned.cells, learned.size);
    elisa_learn_network_rest(host.counts, LENGTH, host.cells, host.size);
    REQUIRE(furthest(learned.cells, host.cells, host.size) < 1e-4);
    close_both(copy, network);
    REQUIRE(elisa_learn_network_disown(other) == 0);
}

/* What is done to the state of a trainer that was lent is what the network has learned. */
static void is_lent(size_t count) {
    enum { WORDS = 64 * LAYERS };
    const uint64_t network = owned(count), copy = copied(network);
    const size_t words = (size_t)elisa_learn_device_network_lent_words(copy);
    uint32_t layers[WORDS], ranges[2 * LAYERS * NETWORKS];
    ElisaLearnLentTrainer trainer = {0};
    ElisaLearnOutsideWork work = {.steps = 5, .adam_steps = 2};
    float loss[NETWORKS];
    REQUIRE(words > 0 && words <= WORDS);
    REQUIRE(elisa_learn_device_network_lend(copy, 1, &trainer, layers, words - 1, ranges, 2 * LAYERS * count, message, sizeof message) == SHAPE);
    REQUIRE(elisa_learn_device_network_lend(copy, 1, &trainer, layers, words, ranges, 2 * LAYERS * count, message, sizeof message) == 0);
    REQUIRE(trainer.library != 0 && trainer.trainer != 0 && trainer.state == lent(network).size && layers[0] == INPUTS && layers[1] == HIDDEN);
    float *state = malloc(lent(network).size * sizeof *state);
    /* The library that holds the functions by the backend's names is the borrower's to ask. */
    int32_t (*write)(uint64_t, const float *, size_t, uint32_t, uint8_t *, size_t);
    void *entry = dlsym((void *)(uintptr_t)trainer.library, "elisa_gpu_write");
    REQUIRE(state != NULL && entry != NULL);
    memcpy(&write, &entry, sizeof write);
    memcpy(state, lent(network).cells, lent(network).size * sizeof *state);
    state[0] = 42;
    REQUIRE(write(trainer.trainer, state, lent(network).size, 0, message, sizeof message) == 1);
    REQUIRE(elisa_learn_device_network_return(copy, &work) == 0);
    REQUIRE(lent(network).cells[0] == 42 && lent(network).counts[2] == 5 && lent(network).counts[3] == 2);
    free(state);
    work.failed = 1;
    REQUIRE(elisa_learn_device_network_return(copy, &work) == 0);
    REQUIRE(ran(copy, &rule, (ElisaLearnDeviceChunk){.supervised = 1}, count, loss, NULL, 0) == DEVICE);
    close_both(copy, network);
}

/* A borrower that has the library practise with the trainer it was lent teaches what the copy's own practice does. */
static void practises_with_a_lent_trainer(void) {
    enum { WORDS = 64 * LAYERS };
    const uint64_t network = owned(1), other = owned(1), copy = copied(network), plain = copied(other);
    const size_t words = (size_t)elisa_learn_device_network_lent_words(copy);
    uint32_t layers[WORDS], ranges[2 * LAYERS];
    ElisaLearnLentTrainer trainer = {0};
    ElisaLearnCreditRule descent = {.eta = rule.eta};
    ElisaLearnPractice practice = {.weight = 1};
    ElisaLearnCreditBlock block = {.dt = rule.dt, .tau_m = rule.tau_m, .tau_r = rule.tau_r, .steps = 7, .fresh = 1};
    double losses[3], expected[3];
    uint64_t counts[LENGTH], rounds = 0, wanted = 0;
    memcpy(counts, lent(network).counts, sizeof counts);
    REQUIRE(words <= WORDS);
    REQUIRE(elisa_learn_device_network_lend(copy, 1, &trainer, layers, words, ranges, 2 * LAYERS, message, sizeof message) == 0);
    const uint64_t live[4] = {trainer.library, trainer.trainer, (uint64_t)(uintptr_t)layers, trainer.state};
#define PRACTISE_LIVE(size)                                                                                                             \
    elisa_learn_credit_practise_live(live, size, counts, LENGTH, ranges, 2 * LAYERS, &descent, &block, &practice, NULL, 0, inputs,      \
                                     FRAMES * INPUTS, targets, FRAMES * OUTPUTS, losses, 3, &rounds, 1, message, sizeof message, NULL)
    REQUIRE(PRACTISE_LIVE(3) == SHAPE);
    REQUIRE(PRACTISE_LIVE(4) == 0 && rounds == 3 && counts[2] == 3 * STEPS);
#undef PRACTISE_LIVE
    REQUIRE(elisa_learn_device_network_return(copy, &(ElisaLearnOutsideWork){.steps = 3 * STEPS}) == 0);
    REQUIRE(practised(plain, &block, STEPS, expected, &wanted, NULL) == 0 && wanted == 3);
    REQUIRE(memcmp(losses, expected, sizeof losses) == 0 && lent(network).counts[2] == lent(other).counts[2]);
    REQUIRE(furthest(lent(network).cells, lent(other).cells, lent(other).size) == 0);
    close_both(copy, network);
    close_both(plain, other);
}

/* A borrower's descent begins with empty averages where the network's belong to another kind, as the copy's own does. */
static void begins_a_descent(size_t count) {
    const uint64_t network = owned(count), other = owned(count), copy = copied(network), plain = copied(other);
    ElisaLearnNetworkRule adam = rule, momentum = rule;
    uint64_t former = 0;
    float loss[NETWORKS];
    adam.adam = 1, adam.momentum = 0.9, adam.second_decay = 0.99, adam.epsilon = 1e-4, momentum.momentum = 0.9;
    REQUIRE(elisa_learn_device_network_begin_descent(0, &adam, message, sizeof message) == SHAPE);
    REQUIRE(elisa_learn_device_network_begin_descent(copy, &adam, message, sizeof message) == SETTING);
    for (int place = 0; place < 2; place++) {
        REQUIRE(elisa_learn_device_network_remember(place ? copy : plain, 2, &former, 1, message, sizeof message) == 0);
        REQUIRE(elisa_learn_network_disown(former) == 0);
        REQUIRE(ran(place ? copy : plain, &adam, (ElisaLearnDeviceChunk){.supervised = 1}, count, loss, NULL, 0) == 0);
    }
    REQUIRE(elisa_learn_device_network_begin_descent(copy, &adam, message, sizeof message) == 0);
    REQUIRE(lent(network).counts[3] == STEPS && furthest(lent(network).cells, lent(other).cells, lent(other).size) == 0);
    REQUIRE(elisa_learn_device_network_begin_descent(copy, &momentum, message, sizeof message) == 0);
    REQUIRE(lent(network).counts[3] == 0 && furthest(lent(network).cells, lent(other).cells, lent(other).size) > 0);
    for (int place = 0; place < 2; place++)
        REQUIRE(ran(place ? copy : plain, &momentum, (ElisaLearnDeviceChunk){.supervised = 1}, count, loss, NULL, 0) == 0);
    REQUIRE(lent(network).counts[2] == 2 * STEPS && lent(other).counts[3] == 0);
    REQUIRE(furthest(lent(network).cells, lent(other).cells, lent(other).size) == 0);
    close_both(copy, network);
    close_both(plain, other);
}

/* What a copy learned since the network was last read goes with it, and is not counted either. */
static void loses_what_nobody_read(size_t count) {
    const uint64_t network = owned(count), copy = copied(network);
    float losses[NETWORKS];
    REQUIRE(ran(copy, &rule, (ElisaLearnDeviceChunk){.supervised = 1}, count, losses, NULL, 0) == 0);
    const Lent read = lent(network);
    REQUIRE(read.counts[2] == STEPS);
    float *cells = malloc(read.size * sizeof *cells);
    REQUIRE(cells != NULL);
    memcpy(cells, read.cells, read.size * sizeof *cells);
    REQUIRE(ran(copy, &rule, (ElisaLearnDeviceChunk){.supervised = 1}, count, losses, NULL, 0) == 0);
    elisa_learn_device_network_close(copy);
    REQUIRE(lent(network).counts[2] == STEPS && memcmp(lent(network).cells, cells, read.size * sizeof *cells) == 0);
    free(cells);
    REQUIRE(elisa_learn_network_disown(network) == 0);
}

/* Cells that the program changes reach the copy with `send`, and a network has one copy at a time. */
static void is_written_to(void) {
    const uint64_t network = owned(1), copy = copied(network);
    uint64_t second = 7;
    float loss;
    ElisaLearnNetworkRule still = rule;
    still.eta = 0;
    REQUIRE(elisa_learn_device_network_open(network, device, &second, 1, message, sizeof message) == SETTING && second == 0);
    lent(network).cells[0] = 42;
    REQUIRE(elisa_learn_device_network_send(copy, message, sizeof message) == 0);
    REQUIRE(ran(copy, &still, (ElisaLearnDeviceChunk){.supervised = 1}, 1, &loss, NULL, 0) == 0);
    REQUIRE(lent(network).cells[0] == 42);
    close_both(copy, network);
}

typedef struct {
    uint64_t network;
    size_t place;
} Slowing;

/* Slows the first layer of one of the networks down. */
static int32_t slows_one(void *context, uint32_t kind, uint64_t block, uint64_t steps, double *losses, uint64_t count) {
    const Slowing *slowing = context;
    REQUIRE(kind == 0 && block == 0 && steps == 10 && count == NETWORKS && losses[0] >= 0);
    lent(slowing->network).cells[slowing->place] = 0.5f;
    return 0;
}

static int told_of_scales(int32_t status) {
    const int told = status == SETTING && strstr((const char *)message, "learning-rate scale") != NULL;
    message[0] = 0;
    return told;
}

/* A device teaches all networks at the scales of the first, so it takes none that have others, whenever they get them. */
static void refuses_other_scales(void) {
    const uint64_t network = owned(NETWORKS);
    const double rate = 0.05;
    double taught_losses[NETWORKS];
    float losses[NETWORKS];
    uint64_t place[2], copy = 7;
    ElisaLearnBlockPlan plan = planned(0, 0);
    ElisaLearnDeviceChunk chunk = {.supervised = 1};
    for (uint64_t layer = 0; layer < LAYERS; layer++) {
        const Lent both = lent(network);
        REQUIRE(elisa_learn_network_place(both.counts, LENGTH, layer, 9, place, 2) == 0 && place[1] == 1);
        both.cells[both.size / NETWORKS + place[0]] = 0.5f;
        REQUIRE(told_of_scales(elisa_learn_device_network_open(network, device, &copy, 1, message, sizeof message)) && copy == 0);
        both.cells[place[0]] = 0.5f;
        copy = copied(network);
        elisa_learn_device_network_close(copy);
        both.cells[place[0]] = both.cells[both.size / NETWORKS + place[0]] = 1;
    }
    REQUIRE(elisa_learn_network_place(lent(network).counts, LENGTH, 0, 9, place, 2) == 0);
    const size_t other = lent(network).size / NETWORKS + (size_t)place[0];
    copy = copied(network);
#define TEACH(watcher)                                                                                                             \
    elisa_learn_device_network_train(copy, &rule, &plan, &nothing, &rate, 1, inputs, NETWORKS * FRAMES * INPUTS, targets, NETWORKS * FRAMES, \
                                     taught_losses, NETWORKS, watcher, message, sizeof message, NULL)
    lent(network).cells[other] = 0.5f;
    REQUIRE(told_of_scales(elisa_learn_device_network_send(copy, message, sizeof message)));
    REQUIRE(told_of_scales(ran(copy, &rule, chunk, NETWORKS, losses, NULL, 0)));
    REQUIRE(told_of_scales(TEACH(&nobody)));
    lent(network).cells[other] = 1;
    REQUIRE(elisa_learn_device_network_send(copy, message, sizeof message) == 0);
    REQUIRE(ran(copy, &rule, chunk, NETWORKS, losses, NULL, 0) == 0 && TEACH(&nobody) == 0);
    Slowing slowing = {.network = network, .place = other};
    REQUIRE(told_of_scales(TEACH(&((ElisaLearnBlockWatcher){.context = &slowing, .paused = slows_one, .watches = 1}))));
    lent(network).cells[other] = 1;
    REQUIRE(elisa_learn_device_network_send(copy, message, sizeof message) == 0 && TEACH(&nobody) == 0);
#undef TEACH
    close_both(copy, network);
}

/* A borrower's blocks can follow the copy's: what the copy counts can be taken out, changed and put back. */
static void hands_over(uint32_t curvature, double floor) {
    const uint64_t network = owned(1), other = owned(1), copy = copied(network), plain = copied(other);
    ElisaLearnBlockPlan plan = planned(curvature, floor), later = planned(curvature, floor);
    uint64_t progress[PROGRESS];
    double damping = 0, loss, expected;
    REQUIRE(elisa_learn_device_network_settle(copy, &plan, message, sizeof message) == 0);
    REQUIRE(taught(copy, &plan, 0.05, &loss, &nobody) == 0 && taught(plain, &later, 0.05, &expected, &nobody) == 0 && loss == expected);
    REQUIRE(elisa_learn_device_network_progress(copy, progress, PROGRESS - 1, &damping, 1) == SHAPE);
    REQUIRE(elisa_learn_device_network_progress(copy, progress, PROGRESS, &damping, 1) == 0 && progress[4] == 1);
    REQUIRE(elisa_learn_device_network_go_on(copy, progress, PROGRESS, &damping, 1) == 0);
    REQUIRE(taught(copy, &plan, 0.05, &loss, &nobody) == 0 && taught(plain, &later, 0.05, &expected, &nobody) == 0 && loss == expected);
    REQUIRE(furthest(lent(network).cells, lent(other).cells, lent(other).size) == 0);
    if (curvature != 0) {
        /* The first plan settled these. */
        later.damping_floor = 2 * floor;
        later.invert_every = 7;
        REQUIRE(elisa_learn_device_network_settle(copy, &later, message, sizeof message) == 0);
        REQUIRE(later.damping_floor == floor && later.invert_every == 1);
        progress[0] = 40;
        damping = 0.5;
        REQUIRE(elisa_learn_device_network_go_on(copy, progress, PROGRESS, &damping, 1) == 0);
        REQUIRE(elisa_learn_device_network_dampings(copy, &loss, 1) == 0 && loss == 0.5);
    }
    progress[6] ^= 1;
    REQUIRE(elisa_learn_device_network_go_on(copy, progress, PROGRESS, &damping, 1) == SETTING);
    close_both(copy, network);
    close_both(plain, other);
}

/* What blocks leave on the device can be read and replaced: the calibrated boundary, where it lies, and the curvature. */
static void shows_what_blocks_leave(void) {
    enum { NEURONS = HIDDEN + OUTPUTS, KEPT = 3 * NEURONS };
    enum { FACTORS = HIDDEN * HIDDEN + (INPUTS + 1) * (INPUTS + 1) + OUTPUTS * OUTPUTS + (HIDDEN + 1) * (HIDDEN + 1) };
    const uint64_t network = owned(1), copy = copied(network);
    ElisaLearnBlockPlan plan = planned(2, 0.01);
    float kept[KEPT], again[KEPT];
    double loss, factors[FACTORS], traces = 0;
    uint64_t place[3] = {0}, sizes[3] = {0};
    REQUIRE(elisa_learn_device_network_block_sizes(copy, sizes, 2) == SHAPE && elisa_learn_device_network_block_sizes(0, sizes, 3) == SHAPE);
    REQUIRE(elisa_learn_device_network_block_sizes(copy, sizes, 3) == 0);
    REQUIRE(sizes[0] == PARAMETERS && sizes[1] == KEPT && sizes[2] == FACTORS);
    REQUIRE(elisa_learn_device_network_factors(copy, 0, factors, FACTORS, message, sizeof message) == SETTING);
    REQUIRE(taught(copy, &plan, 0.05, &loss, &nobody) == 0);
    REQUIRE(elisa_learn_device_network_boundary(copy, 0, kept, KEPT - 1, message, sizeof message) == SHAPE);
    REQUIRE(elisa_learn_device_network_boundary(copy, 1, kept, KEPT, message, sizeof message) == SHAPE);
    REQUIRE(elisa_learn_device_network_boundary(copy, 0, kept, KEPT, message, sizeof message) == 0);
    /* The sums of squares follow the sums of products. */
    REQUIRE(kept[NEURONS] > 0);
    for (size_t index = 0; index < KEPT; index++) kept[index] += 1;
    REQUIRE(elisa_learn_device_network_replace_boundary(copy, 0, kept, KEPT, message, sizeof message) == 0);
    REQUIRE(elisa_learn_device_network_boundary(copy, 0, again, KEPT, message, sizeof message) == 0 && memcmp(kept, again, sizeof kept) == 0);
    REQUIRE(elisa_learn_device_network_block_memory(copy, place, 2, message, sizeof message) == SHAPE);
    REQUIRE(elisa_learn_device_network_block_memory(copy, place, 3, message, sizeof message) == 0);
    REQUIRE(place[0] != 0 && place[1] >= PARAMETERS + KEPT && place[2] != 0);
    REQUIRE(elisa_learn_device_network_factors(copy, 0, factors, FACTORS - 1, message, sizeof message) == SHAPE);
    REQUIRE(elisa_learn_device_network_factors(copy, 0, factors, FACTORS, message, sizeof message) == 0);
    /* The first factor belongs to the hidden neurons: it is symmetric, and its diagonal holds means of squares. */
    for (size_t row = 0; row < HIDDEN; row++) {
        traces += factors[row * HIDDEN + row];
        for (size_t column = 0; column < row; column++) REQUIRE(factors[row * HIDDEN + column] == factors[column * HIDDEN + row]);
    }
    REQUIRE(traces > 0);
    close_both(copy, network);
}

int main(int count, char **values) {
    if (count < 4) return 0;
    for (size_t step = 0; step < NETWORKS * STEPS; step++)
        for (size_t row = 0; row < BATCH; row++) {
            const size_t place = step * BATCH + row;
            inputs[place * INPUTS] = (float)sin(0.3 * (double)step + (double)row);
            inputs[place * INPUTS + 1] = (float)cos(0.2 * (double)step - (double)row);
            targets[place] = 0.5f * inputs[place * INPUTS] - 0.25f * inputs[place * INPUTS + 1];
        }
    if (elisa_learn_device_open(values[1], values[2], &device, 1, message, sizeof message) != 0) {
        fprintf(stderr, "%s\n", (const char *)message);
        return 1;
    }
    learns_as_the_processor(1, 0);
    learns_as_the_processor(NETWORKS, 0);
    learns_as_the_processor(1, 1);
    goes_by_its_own_steps();
    answers();
    is_tried(1, 0, 1);
    is_tried(NETWORKS, 1, 2);
    reads_kept_frames(1);
    reads_kept_frames(NETWORKS);
    learns_in_blocks(0, 0);
    learns_in_blocks(1, 0.01);
    learns_in_blocks(1, 0.0001);
    takes_part(0, 0);
    takes_part(1, 0.01);
    takes_part(1, 0.0001);
    for (size_t count = 1; count <= NETWORKS; count += NETWORKS - 1) {
        static const char *const ways[] = {"cmc", "cac", "cmcmc", "cmcac", "cpc", "pma", "cpmcac"};
        for (size_t which = 0; which < sizeof ways / sizeof *ways; which++) {
            forgets_nothing(ways[which], count, 0.01);
            forgets_nothing(ways[which], count, 0.0001);
        }
    }
    names_the_mistake();
    moves_learning(0, 0);
    moves_learning(1, 0.01);
    moves_learning(1, 0.0001);
    for (int mixed = 0; mixed < 2; ++mixed) {
        goes_on_from(values[3], 0, 0, mixed);
        goes_on_from(values[3], 1, 0.01, mixed);
        goes_on_from(values[3], 1, 0.0001, mixed);
    }
    refuses_files(values[3]);
    is_watched();
    is_read();
    is_used_meanwhile(0);
    is_used_meanwhile(1);
    takes_each_sequence(0);
    takes_each_sequence(1);
    picks_examples(0);
    picks_examples(1);
    fits();
    practises();
    times_a_fit();
    is_written_to();
    refuses_other_scales();
    loses_what_nobody_read(1);
    loses_what_nobody_read(NETWORKS);
    is_lent(1);
    is_lent(NETWORKS);
    practises_with_a_lent_trainer();
    begins_a_descent(1);
    begins_a_descent(NETWORKS);
    hands_over(0, 0);
    hands_over(1, 0.01);
    hands_over(1, 0.0001);
    shows_what_blocks_leave();
    elisa_learn_device_close(device);
    return 0;
}
