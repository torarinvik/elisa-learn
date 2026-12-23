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

/* A choice without a meaning makes no learner, and samples outside their whole batch teach none. */
static void chosen(void) {
    const ElisaLearnBlockPlan sound = plan;
    Learner learner = begun();
    double loss, seconds[4];
    for (int choice = 0; choice < 4; choice++) {
        plan = sound;
        if (choice == 0) plan.device.passes = 4;
        if (choice == 1) plan.device.products = 3;
        if (choice == 2) plan.device.input_halves = 3;
        if (choice == 3) plan.device.half_rates = 1; /* without products that read halves */
        REQUIRE(elisa_learn_blocks_values(learner.counts, learner.length, 1, &plan) == 0);
    }
    const ElisaLearnSampleRange outside[] = {{1, 0}, {1, BATCH}, {0, BATCH - 1}, {0, UINT32_MAX}};
    for (size_t index = 0; index < sizeof outside / sizeof *outside; index++) {
        plan = sound;
        plan.samples = outside[index];
        REQUIRE(elisa_learn_blocks_train(learner.counts, learner.length, learner.cells, learner.size, learner.progress, PROGRESS,
                                         learner.values, learner.kept, &rule, &plan, rates, 1, inputs, STEPS * BATCH * INPUTS, targets,
                                         STEPS * BATCH, &loss, 1, seconds, 4, 0, NULL, 0, NULL) == 11);
    }
    /* The whole batch numbered as itself draws the probes of one that is not numbered. */
    Learner numbered = begun();
    double again;
    plan = sound;
    trained(&learner, 1, 0, &loss, seconds);
    plan.samples = (ElisaLearnSampleRange){0, BATCH};
    trained(&numbered, 1, 0, &again, seconds);
    REQUIRE(memcmp(learner.cells, numbered.cells, learner.size * sizeof *learner.cells) == 0);
    plan = sound;
    released(&learner);
    released(&numbered);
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
        elisa_learn_device_close(device);
    }
    released(&whole);
    released(&half);
    released(&resumed);
    return 0;
}
