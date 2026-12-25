/* Trains, saves and resumes a block learner through the generated headers alone, on the processor and on a GPU where a
 * backend's name and folder follow the checkpoint's path. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_networks.h"

enum { BATCH = 4, INPUTS = 2, HIDDEN = 16, OUTPUTS = 1, LAYERS = 2, STEPS = 40, PASSES = 60, PROGRESS = 8 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

typedef struct {
    uint64_t *counts, progress[PROGRESS];
    float *cells;
    double *values;
    size_t length, size, kept;
} Learner;

static float inputs[STEPS * BATCH * INPUTS], targets[STEPS * BATCH], predicted[STEPS * BATCH];
static double rates[PASSES];
static ElisaLearnNetworkRule rule = {.dt = 0.1, .tau_m = 0.4, .tau_r = 0.4};
static ElisaLearnBlockPlan plan = {.length = 10, .forgetting = 0.99, .damping = 0.1, .damping_floor = 0.01, .curvature_decay = 0.95,
                                   .step_bound = 0.02, .calibrated = 1, .curvature = 1, .probe_every = 2, .invert_every = 1, .trust = 1};

static Learner begun(void) {
    const uint64_t widths[LAYERS + 1] = {INPUTS, HIDDEN, OUTPUTS}, activations[LAYERS] = {1, 0}, extras[LAYERS] = {0, 0};
    Learner learner = {.length = (size_t)elisa_learn_network_counts(LAYERS)};
    REQUIRE((learner.counts = calloc(learner.length, sizeof *learner.counts)) != NULL);
    REQUIRE(elisa_learn_network_describe(learner.counts, learner.length, BATCH, widths, LAYERS + 1, activations, LAYERS, extras,
                                         LAYERS, 0) == 0);
    learner.size = (size_t)elisa_learn_network_cells(learner.counts, learner.length);
    learner.kept = (size_t)elisa_learn_blocks_values(learner.counts, learner.length, 1, &plan);
    REQUIRE((learner.cells = calloc(learner.size, sizeof *learner.cells)) != NULL);
    REQUIRE((learner.values = calloc(learner.kept, sizeof *learner.values)) != NULL);
    REQUIRE(elisa_learn_network_begin(learner.counts, learner.length, learner.cells, learner.size, 1) == 0);
    REQUIRE(elisa_learn_blocks_begin(learner.counts, learner.length, learner.cells, learner.size, learner.progress, PROGRESS,
                                     learner.values, learner.kept, &plan) == 0);
    return learner;
}

static void released(Learner *learner) {
    free(learner->counts);
    free(learner->cells);
    free(learner->values);
}

static void trained(Learner *learner, size_t passes, uint64_t device, double *losses, double seconds[4]) {
    uint8_t message[256] = "";
    const int32_t status = elisa_learn_blocks_train(learner->counts, learner->length, learner->cells, learner->size, learner->progress,
                                                    PROGRESS, learner->values, learner->kept, &rule, &plan, rates, passes, inputs,
                                                    STEPS * BATCH * INPUTS, targets, STEPS * BATCH, losses, passes, seconds, 4,
                                                    device, message, sizeof message, NULL);
    if (status != 0) fprintf(stderr, "%s: %s\n", elisa_learn_status_text(status), (const char *)message);
    REQUIRE(status == 0);
}

/* One step at a time along a curvature that this program keeps. A gradient of ones in a layer of n neurons and m inputs,
   the bias among them, gives factors of ones, whose damped step is 1 / ((n + damping) (m + damping)) everywhere. */
static void stepped(void) {
    enum { PARAMETERS = HIDDEN * (INPUTS + 1) + OUTPUTS * (HIDDEN + 1), FIRST = HIDDEN * (INPUTS + 1) };
    const double damping = 0.5, decay = 0.9;
    Learner learner = begun();
    const size_t values = (size_t)elisa_learn_curvature_values(learner.counts, learner.length);
    REQUIRE(values == HIDDEN * HIDDEN + 9 + 1 + (HIDDEN + 1) * (HIDDEN + 1));
    double *factors = calloc(2 * values, sizeof *factors), *inverses = factors + values;
    float gradient[PARAMETERS], step[PARAMETERS];
    REQUIRE(factors != NULL);
    REQUIRE(elisa_learn_curvature_invert(learner.counts, learner.length, factors, values, inverses, values, 0.0, 1.0, 0) == 20);
    for (int index = 0; index < PARAMETERS; index++) gradient[index] = 1.0f;
    for (int fold = 0; fold < 2; fold++)
        REQUIRE(elisa_learn_curvature_fold(learner.counts, learner.length, factors, values, gradient, PARAMETERS, decay, 0) == 0);
    REQUIRE(elisa_learn_curvature_invert(learner.counts, learner.length, factors, values, inverses, values, damping,
                                         1.0 - decay * decay, 0) == 0);
    REQUIRE(elisa_learn_curvature_divide(learner.counts, learner.length, inverses, values, gradient, PARAMETERS, step, PARAMETERS,
                                         0.0) == 0);
    for (int index = 0; index < PARAMETERS; index++) {
        const double neurons = index < FIRST ? HIDDEN : OUTPUTS, terms = index < FIRST ? INPUTS + 1 : HIDDEN + 1;
        REQUIRE(fabs(step[index] * (neurons + damping) * (terms + damping) - 1.0) < 1e-6);
    }
    /* A bound scales the step down to its root mean square. */
    REQUIRE(elisa_learn_curvature_divide(learner.counts, learner.length, inverses, values, gradient, PARAMETERS, step, PARAMETERS,
                                         0.001) == 0);
    REQUIRE(fabs(step[0] - 0.001) < 1e-9);
    REQUIRE(elisa_learn_curvature_fold(learner.counts, learner.length, factors, values, gradient, PARAMETERS - 1, decay, 0) == 1);
    REQUIRE(elisa_learn_curvature_fold(learner.counts, learner.length, factors, values, gradient, PARAMETERS, 1.0, 0) == 11);
    free(factors);
    released(&learner);
}

static int32_t detailed(Learner *learner, ElisaLearnBlockDetails details, double *loss) {
    double seconds[4];
    return elisa_learn_blocks_train_detailed(learner->counts, learner->length, learner->cells, learner->size, learner->progress, PROGRESS,
                                             learner->values, learner->kept, &rule, &plan, &details, rates, 1, inputs,
                                             STEPS * BATCH * INPUTS, targets, STEPS * BATCH, loss, 1, seconds, 4, 0, NULL, 0, NULL);
}

/* Neither a choice without a meaning nor samples outside their whole batch teach anything. */
static void chosen(void) {
    Learner learner = begun(), numbered = begun();
    double loss, again, seconds[4];
    const ElisaLearnBlockDetails refused[] = {
        {.device = {.passes = 4}}, {.device = {.products = 3}}, {.device = {.input_halves = 3}},
        {.device = {.half_rates = 1}}, /* without products that read halves */
        {.samples = {1, 0}}, {.samples = {1, BATCH}}, {.samples = {0, BATCH - 1}}, {.samples = {0, UINT32_MAX}}};
    for (size_t index = 0; index < sizeof refused / sizeof *refused; index++)
        REQUIRE(detailed(&learner, refused[index], &loss) == 11);
    /* The whole batch numbered as itself draws the probes of one that is not numbered. */
    trained(&learner, 1, 0, &loss, seconds);
    REQUIRE(detailed(&numbered, (ElisaLearnBlockDetails){.samples = {0, BATCH}}, &again) == 0 && again == loss);
    REQUIRE(memcmp(learner.cells, numbered.cells, learner.size * sizeof *learner.cells) == 0);
    released(&learner);
    released(&numbered);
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

static int32_t trained_with(Learner *learner, Part *part, double *rate, double *loss, uint32_t *cancelled) {
    const ElisaLearnBlockDetails nothing = {0};
    ElisaLearnBlockPartner partner = {.context = part, .ends = asked, .paused = shared};
    return elisa_learn_blocks_train_with(learner->counts, learner->length, learner->cells, learner->size, learner->progress, PROGRESS,
                                         learner->values, learner->kept, &rule, &plan, (ElisaLearnBlockDetails *)&nothing, rate, 1, inputs,
                                         STEPS * BATCH * INPUTS, targets, STEPS * BATCH, loss, 1, &partner, cancelled);
}

/* A partner is asked before a pass and before every block, sees all that each has left, and what it puts there is what is learned. */
static void takes_part(void) {
    const ElisaLearnBlockPlan curved = plan;
    const size_t blocks = STEPS / 10, parameters = HIDDEN * (INPUTS + 1) + OUTPUTS * (HIDDEN + 1);
    Learner alone = begun(), along = begun();
    Part silent = {.scale = 1};
    double loss, expected, seconds[4];
    trained(&alone, 1, 0, &expected, seconds);
    REQUIRE(trained_with(&along, &silent, rates, &loss, NULL) == 0 && loss == expected);
    REQUIRE(silent.asked == (int)blocks + 1 && silent.kinds == 7 && silent.numbers == parameters + 3 * (HIDDEN + OUTPUTS));
    REQUIRE(memcmp(alone.cells, along.cells, alone.size * sizeof *alone.cells) == 0);
    REQUIRE(memcmp(alone.values, along.values, alone.kept * sizeof *alone.values) == 0);
    released(&alone);
    released(&along);

    plan = (ElisaLearnBlockPlan){.length = 10, .forgetting = 0.99};
    Learner halved = begun(), slower = begun(), stopped = begun(), spoiled = begun();
    double whole_rate = 0.05, half_rate = 0.025;
    uint32_t cancelled = 1;
    REQUIRE(trained_with(&halved, &(Part){.scale = 0.5f}, &whole_rate, &loss, NULL) == 0);
    REQUIRE(trained_with(&slower, &(Part){.scale = 1}, &half_rate, &expected, NULL) == 0 && loss == expected);
    REQUIRE(memcmp(halved.cells, slower.cells, halved.size * sizeof *halved.cells) == 0);
    Part ending = {.scale = 1, .ending = 4}, giving_up = {.scale = 1, .giving_up = 1};
    REQUIRE(trained_with(&stopped, &ending, &whole_rate, &loss, &cancelled) == 5 && stopped.counts[2] == 20);
    REQUIRE(ending.flagged == 4 && ending.pauses == 2);
    REQUIRE(trained_with(&stopped, &giving_up, &whole_rate, &loss, NULL) == 5 && giving_up.asked == 2);
    REQUIRE(trained_with(&spoiled, &(Part){.scale = NAN}, &whole_rate, &loss, NULL) == 12);
    released(&halved);
    released(&slower);
    released(&stopped);
    released(&spoiled);
    plan = curved;
}

typedef struct {
    uint64_t learning;
    Learner *learner;
} Intruder;

static int32_t kept_with(uint64_t learning, Learner *learner, ElisaLearnBlockPlan *asked, double *loss, ElisaLearnBlockPartner *partner) {
    const ElisaLearnBlockDetails nothing = {0};
    double rate = 0.05;
    return elisa_learn_block_learning_train(learning, learner->counts, learner->length, learner->cells, learner->size, &rule, asked,
                                            (ElisaLearnBlockDetails *)&nothing, &rate, 1, inputs, STEPS * BATCH * INPUTS, targets,
                                            STEPS * BATCH, loss, 1, partner, NULL);
}

static int32_t never(void *context, uint32_t cancelled) {
    (void)context, (void)cancelled;
    return 0;
}

/* Nobody changes or frees a learning that a call is at work on. */
static int32_t intrudes(void *context, uint32_t kind, uint64_t block, uint64_t steps, float *numbers, uint64_t count, double *losses,
                        uint64_t networks) {
    Intruder *intruder = context;
    double loss;
    (void)kind, (void)block, (void)steps, (void)numbers, (void)count, (void)losses, (void)networks;
    REQUIRE(kept_with(intruder->learning, intruder->learner, &plan, &loss, NULL) == 56);
    REQUIRE(elisa_learn_block_learning_follow_on(intruder->learning, 0) == 56);
    REQUIRE(elisa_learn_block_learning_close(intruder->learning) == 56);
    return 0;
}

/* A learning that the library keeps takes plain blocks and curved ones in turn, as a learner does that had its curvature from
   the start, and what it goes on from can be copied into another. */
static void keeps_learning(void) {
    ElisaLearnBlockPlan plain = {.length = 10, .forgetting = 0.99, .calibrated = 1}, later = plan;
    const double rate = 0.05;
    Learner arrays = begun(), held = begun();
    uint64_t learning = 0, other = 0, progress[PROGRESS];
    double loss, expected, seconds[4];
    REQUIRE(elisa_learn_block_learning_open(held.counts, held.length, 0, &learning, 1) == 1);
    REQUIRE(elisa_learn_block_learning_open(held.counts, held.length, 1, &learning, 1) == 0 && learning != 0);
    REQUIRE(elisa_learn_block_learning_open(held.counts, held.length, 1, &other, 1) == 0);
    REQUIRE(elisa_learn_block_learning_values(learning) == elisa_learn_blocks_values(held.counts, held.length, 1, &plain));
    for (int turn = 0; turn < 4; turn++) {
        ElisaLearnBlockPlan *asked = turn == 1 || turn == 3 ? &later : &plain;
        /* The first step along the curvature has settled these. */
        if (turn == 3) later.damping_floor = 0.02, later.curvature_decay = 0.5, later.step_bound = 0.5, later.invert_every = 3;
        REQUIRE(elisa_learn_blocks_train(arrays.counts, arrays.length, arrays.cells, arrays.size, arrays.progress, PROGRESS, arrays.values,
                                         arrays.kept, &rule, asked == &later ? &plan : asked, &rate, 1, inputs, STEPS * BATCH * INPUTS,
                                         targets, STEPS * BATCH, &expected, 1, seconds, 4, 0, NULL, 0, NULL) == 0);
        REQUIRE(kept_with(learning, &held, asked, &loss, NULL) == 0 && loss == expected);
        REQUIRE(memcmp(arrays.cells, held.cells, held.size * sizeof *held.cells) == 0);
    }
    const size_t kept = (size_t)elisa_learn_block_learning_values(learning);
    double *values = calloc(kept, sizeof *values);
    REQUIRE(values != NULL && kept == arrays.kept);
    REQUIRE(elisa_learn_block_learning_read(learning, progress, PROGRESS, values, kept - 1) == 1);
    REQUIRE(elisa_learn_block_learning_read(learning, progress, PROGRESS, values, kept) == 0);
    REQUIRE(memcmp(values, arrays.values, kept * sizeof *values) == 0 && memcmp(progress, arrays.progress, sizeof progress) == 0);
    REQUIRE(elisa_learn_block_learning_read(learning, progress, PROGRESS, NULL, 0) == 0 && progress[1] == arrays.progress[1]);

    /* The processor has no half precision. */
    ElisaLearnBlockPlan halves = plain;
    halves.halves = 1;
    REQUIRE(kept_with(learning, &held, &halves, &loss, NULL) == 11 && memcmp(arrays.cells, held.cells, held.size * sizeof *held.cells) == 0);

    /* Another goes on from the copy, with a partner who leaves everything as it is. */
    Learner next = begun();
    memcpy(next.counts, held.counts, held.length * sizeof *held.counts);
    memcpy(next.cells, held.cells, held.size * sizeof *held.cells);
    REQUIRE(elisa_learn_block_learning_write(other, next.counts, next.length, next.cells, next.size, progress, PROGRESS, values, kept - 1) == 1);
    REQUIRE(elisa_learn_block_learning_write(other, next.counts, next.length, next.cells, next.size, progress, PROGRESS, values, kept) == 0);
    Part silent = {.scale = 1};
    REQUIRE(kept_with(learning, &held, &plan, &expected, NULL) == 0);
    REQUIRE(kept_with(other, &next, &plan, &loss, &(ElisaLearnBlockPartner){.context = &silent, .ends = asked, .paused = shared}) == 0);
    REQUIRE(loss == expected && silent.kinds == 7 && memcmp(held.cells, next.cells, held.size * sizeof *held.cells) == 0);

    Intruder intruder = {.learning = other, .learner = &next};
    REQUIRE(kept_with(other, &next, &plan, &loss, &(ElisaLearnBlockPartner){.context = &intruder, .ends = never, .paused = intrudes}) == 0);
    REQUIRE(elisa_learn_block_learning_follow_on(learning, 0) == 0 && elisa_learn_block_learning_read(learning, progress, PROGRESS, values, kept) == 0);
    REQUIRE(progress[4] == 0 && elisa_learn_block_learning_train(0, NULL, 0, NULL, 0, &rule, &plan, NULL, NULL, 0, NULL, 0, NULL, 0, NULL, 0, NULL, NULL) == 1);
    REQUIRE(elisa_learn_block_learning_close(learning) == 0 && elisa_learn_block_learning_close(other) == 0 && elisa_learn_block_learning_close(0) == 0);
    free(values);
    released(&arrays);
    released(&held);
    released(&next);
}

/* Networks that have taken different numbers of Adam steps learn in one call as each does in a call of its own, also after
   a checkpoint, which `saved_sizes` says the room for. */
static void goes_as_alone(const char *path, uint64_t device) {
    enum { NETWORKS = 2, LENGTH = 5 + 3 * LAYERS + 1, WHOLE = LENGTH + 2 * NETWORKS };
    const uint64_t widths[LAYERS + 1] = {INPUTS, HIDDEN, OUTPUTS}, activations[LAYERS] = {1, 0}, extras[LAYERS] = {0, 0};
    const uint64_t steps[NETWORKS][2] = {{7, 5}, {90, 80}};
    ElisaLearnNetworkRule adam = rule;
    ElisaLearnBlockPlan blocks = {.length = 10, .forgetting = 0.99};
    adam.momentum = 0.9, adam.second_decay = 0.999, adam.epsilon = 1e-8, adam.adam = 1;
    uint64_t counts[WHOLE] = {0}, again[WHOLE] = {0}, progress[PROGRESS] = {0}, sizes[3];
    uint8_t message[256] = "";
    const double slow[2] = {0.002, 0.001};
    double losses[2 * NETWORKS], seconds[4];
    static float all_inputs[NETWORKS * STEPS * BATCH * INPUTS], all_targets[NETWORKS * STEPS * BATCH];
    for (int one = 0; one < NETWORKS; one++) {
        memcpy(all_inputs + one * STEPS * BATCH * INPUTS, inputs, sizeof inputs);
        memcpy(all_targets + one * STEPS * BATCH, targets, sizeof targets);
    }
    REQUIRE(elisa_learn_network_describe(counts, LENGTH, BATCH, widths, LAYERS + 1, activations, LAYERS, extras, LAYERS, 2) == 0);
    const size_t size = (size_t)elisa_learn_network_cells(counts, LENGTH);
    float *cells = calloc(4 * size, sizeof *cells), *alone = cells + 2 * size;
    REQUIRE(cells != NULL && elisa_learn_network_begin(counts, LENGTH, cells, 2 * size, 1) == 0);
    memcpy(counts + 2, steps[0], sizeof steps[0]);
    memcpy(counts + LENGTH, steps, sizeof steps);
    memcpy(alone, cells, 2 * size * sizeof *cells);
    double *values = calloc((size_t)elisa_learn_blocks_values(counts, WHOLE, NETWORKS, &blocks), sizeof *values);
    const size_t kept = (size_t)elisa_learn_blocks_values(counts, WHOLE, NETWORKS, &blocks);
    REQUIRE(values != NULL && kept > 0);
    REQUIRE(elisa_learn_blocks_begin(counts, WHOLE, cells, 2 * size, progress, PROGRESS, values, kept, &blocks) == 0);
    /* A device has one learning-rate scale for each layer, whichever network it is of. */
    uint64_t place[2];
    REQUIRE(elisa_learn_network_place(counts, LENGTH, 1, 9, place, 2) == 0 && place[1] == 1);
    if (device != 0) {
        cells[size + place[0]] = 0.5f;
        REQUIRE(elisa_learn_blocks_train(counts, WHOLE, cells, 2 * size, progress, PROGRESS, values, kept, &adam, &blocks, slow, 1, all_inputs,
                                         NETWORKS * STEPS * BATCH * INPUTS, all_targets, NETWORKS * STEPS * BATCH, losses, NETWORKS, seconds, 4,
                                         device, message, sizeof message, NULL) == 11);
        REQUIRE(strstr((const char *)message, "learning-rate scale") != NULL && counts[2] == steps[0][0]);
        cells[size + place[0]] = 1;
    }
    for (int pass = 0; pass < 2; pass++) {
        const int32_t status = elisa_learn_blocks_train(counts, WHOLE, cells, 2 * size, progress, PROGRESS, values, kept, &adam, &blocks,
                                                        slow + pass, 1, all_inputs, NETWORKS * STEPS * BATCH * INPUTS, all_targets,
                                                        NETWORKS * STEPS * BATCH, losses, NETWORKS, seconds, 4, device, message,
                                                        sizeof message, NULL);
        if (status != 0) fprintf(stderr, "%s\n", (const char *)message);
        REQUIRE(status == 0);
        if (pass == 1) break;
        REQUIRE(elisa_learn_blocks_save(counts, WHOLE, cells, 2 * size, progress, PROGRESS, values, kept, path) == 0);
        REQUIRE(elisa_learn_blocks_saved_sizes(path, sizes, 3) == 0 && sizes[0] == WHOLE && sizes[1] == 2 * size && sizes[2] == kept);
        REQUIRE(elisa_learn_blocks_load(again, LENGTH, cells, 2 * size, progress, PROGRESS, values, kept, path) == 7);
        REQUIRE(elisa_learn_blocks_load(again, WHOLE, cells, 2 * size, progress, PROGRESS, values, kept, path) == 0);
        REQUIRE(memcmp(again, counts, sizeof counts) == 0);
    }
    for (int one = 0; one < NETWORKS; one++) {
        uint64_t own[LENGTH], fresh[PROGRESS] = {0};
        memcpy(own, counts, sizeof own);
        memcpy(own + 2, steps[one], sizeof steps[one]);
        REQUIRE(elisa_learn_blocks_begin(own, LENGTH, alone + one * size, size, fresh, PROGRESS, values, kept / 2, &blocks) == 0);
        REQUIRE(elisa_learn_blocks_train(own, LENGTH, alone + one * size, size, fresh, PROGRESS, values, kept / 2, &adam, &blocks, slow,
                                         2, inputs, STEPS * BATCH * INPUTS, targets, STEPS * BATCH, losses, 2, seconds, 4, device,
                                         message, sizeof message, NULL) == 0);
        REQUIRE(own[2] == steps[one][0] + 2 * STEPS && own[3] == steps[one][1] + 2 * STEPS / 10);
        REQUIRE(memcmp(own + 2, counts + LENGTH + 2 * one, 2 * sizeof *own) == 0);
    }
    REQUIRE(memcmp(cells, alone, 2 * size * sizeof *cells) == 0);
    free(values);
    free(cells);
}

/* Every device of a backend opens by its number, and nothing else has one. */
static void opened(const char *backend, const char *folder) {
    const char *const strangers[] = {"nothing", "", ":0", "metal:", "metal:-1", "metal:1.5", "cuda:4294967296"};
    uint8_t message[256] = "";
    char name[64];
    uint64_t device = 7, devices = 0, none = 7;
    for (size_t index = 0; index < sizeof strangers / sizeof *strangers; index++) {
        message[0] = 0;
        REQUIRE(elisa_learn_device_open(strangers[index], folder, &device, 1, message, sizeof message) == 21);
        REQUIRE(device == 0 && message[0] != 0);
    }
    REQUIRE(elisa_learn_device_count(backend, folder, &devices, 1, message, sizeof message) == 0 && devices > 0);
    REQUIRE(elisa_learn_device_count(backend, folder, &devices, 0, message, sizeof message) == 1);
    REQUIRE(elisa_learn_device_count(backend, "/nowhere", &none, 1, NULL, 0) == 21 && none == 0);
    for (uint64_t number = 0; number <= devices; number++) {
        snprintf(name, sizeof name, "%s:%llu", backend, (unsigned long long)number);
        REQUIRE(elisa_learn_device_open(name, folder, &device, 1, message, sizeof message) == (number < devices ? 0 : 21));
        REQUIRE((device != 0) == (number < devices));
        REQUIRE(elisa_learn_device_works(device, message, sizeof message) == (number < devices ? 0 : 1));
        elisa_learn_device_close(device);
    }
}

int main(int count, char **arguments) {
    static const float rows[BATCH][INPUTS] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}}, answers[BATCH] = {0, 1, 1, 0};
    double losses[PASSES], seconds[4], again[PASSES];
    REQUIRE(count == 2 || count == 4);
    for (size_t step = 0; step < STEPS; step++) {
        memcpy(inputs + step * BATCH * INPUTS, rows, sizeof rows);
        memcpy(targets + step * BATCH, answers, sizeof answers);
    }
    for (size_t pass = 0; pass < PASSES; pass++) rates[pass] = 1.0;

    stepped();
    chosen();
    takes_part();
    keeps_learning();

    /* Half the passes, a checkpoint, and the rest end where all of them in one call do. */
    Learner whole = begun(), half = begun(), resumed = begun();
    trained(&whole, PASSES, 0, losses, seconds);
    REQUIRE(losses[PASSES - 1] < 0.5 * losses[0] && whole.progress[2] + whole.progress[3] > 0);
    trained(&half, PASSES / 2, 0, again, seconds);
    REQUIRE(elisa_learn_blocks_save(half.counts, half.length, half.cells, half.size, half.progress, PROGRESS, half.values, half.kept,
                                    arguments[1]) == 0);
    uint64_t sizes[3];
    REQUIRE(elisa_learn_blocks_saved(arguments[1], sizes, 3) == 0);
    REQUIRE(sizes[0] == LAYERS && sizes[1] == whole.size && sizes[2] == whole.kept);
    REQUIRE(elisa_learn_blocks_load(resumed.counts, resumed.length, resumed.cells, resumed.size, resumed.progress, PROGRESS,
                                    resumed.values, resumed.kept, arguments[1]) == 0);
    trained(&resumed, PASSES - PASSES / 2, 0, again, seconds);
    REQUIRE(memcmp(whole.cells, resumed.cells, whole.size * sizeof *whole.cells) == 0);
    REQUIRE(memcmp(whole.values, resumed.values, whole.kept * sizeof *whole.values) == 0);
    REQUIRE(elisa_learn_network_predict(whole.counts, whole.length, whole.cells, whole.size, &rule, inputs, STEPS * BATCH * INPUTS,
                                        predicted, STEPS * BATCH) == 0);
    REQUIRE(isfinite(predicted[STEPS * BATCH - 1]));

    goes_as_alone(arguments[1], 0);

    /* Steps on a trainer that its caller keeps need one. */
    ElisaLearnLiveTrainer absent = {0};
    uint32_t settled = 0;
    REQUIRE(elisa_learn_blocks_follow(&absent, whole.counts, whole.length, whole.progress, PROGRESS, whole.values, 1, NULL, 0, &rule,
                                      &plan, inputs, STEPS * BATCH * INPUTS, targets, STEPS * BATCH, losses, 1, &settled, 1, NULL, 0,
                                      NULL) == 1);
    REQUIRE(elisa_learn_sequences_follow(&absent, whole.counts, whole.length, whole.progress, PROGRESS, whole.values, 1, NULL, 0, &rule,
                                         &plan, losses, 1, inputs, STEPS * BATCH * INPUTS, targets, STEPS * BATCH, losses, 1, &settled,
                                         1, NULL, 0, NULL) == 1);

    if (count == 4) {
        uint8_t message[256] = "";
        uint64_t device = 0;
        opened(arguments[2], arguments[3]);
        REQUIRE(elisa_learn_device_open(arguments[2], arguments[3], &device, 1, message, sizeof message) == 0 && device != 0);
        Learner other = begun();
        trained(&other, PASSES, device, again, seconds);
        REQUIRE(fabs(again[0] - losses[0]) < 1e-5 * losses[0] && again[PASSES - 1] < 0.5 * again[0]);
        REQUIRE(seconds[0] >= seconds[1] && seconds[1] >= seconds[2] && seconds[2] >= 0);
        printf("%s: %d passes in %.4f s, %.4f s in calls, %.4f s on the device, %.4f s of processor time\n", arguments[2], PASSES,
               seconds[0], seconds[1], seconds[2], seconds[3]);
        released(&other);
        goes_as_alone(arguments[1], device);
        elisa_learn_device_close(device);
    }
    released(&whole);
    released(&half);
    released(&resumed);
    return 0;
}
