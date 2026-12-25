/* Fits networks and a population on the processor and, where a backend's name and folder are given, on a GPU. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_networks.h"

enum { BATCH = 4, INPUTS = 2, HIDDEN = 16, OUTPUTS = 1, LAYERS = 2, FRAMES = 32, PASSES = 40, MOMENTS = 2, MOST = 2 };
enum { SHAPE = 1, CANCELLED = 5, SETTING = 11, LENGTH = 5 + 3 * LAYERS + 1 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

typedef struct {
    uint64_t counts[LENGTH], passes[2];
    float *cells;
    size_t size, count;
    double losses[MOST * PASSES], validation[MOST * PASSES], seconds[PASSES];
} Fit;

static float inputs[MOST * FRAMES * BATCH * INPUTS], targets[MOST * FRAMES * BATCH];
static double rates[PASSES];
static ElisaLearnNetworkRule rule = {.dt = 0.1, .tau_m = 0.1, .tau_r = 0.1, .momentum = 0.9, .second_decay = 0.999, .epsilon = 1e-8, .adam = 1};
static const ElisaLearnFitPlan plan = {.chunk = 7, .copies = 2, .hold = 2, .seed = 5, .shuffled = 1, .rested = 1, .patience = 30, .restored = 1};

static Fit begun(size_t count, uint64_t extra) {
    const uint64_t widths[LAYERS + 1] = {INPUTS, HIDDEN, OUTPUTS}, activations[LAYERS] = {1, 0}, extras[LAYERS] = {extra, extra};
    Fit fit = {.count = count};
    REQUIRE(elisa_learn_network_describe(fit.counts, LENGTH, BATCH, widths, LAYERS + 1, activations, LAYERS, extras, LAYERS, MOMENTS) == 0);
    fit.size = count * (size_t)elisa_learn_network_cells(fit.counts, LENGTH);
    REQUIRE((fit.cells = calloc(fit.size, sizeof *fit.cells)) != NULL);
    REQUIRE(elisa_learn_network_begin(fit.counts, LENGTH, fit.cells, fit.size, 1) == 0);
    return fit;
}

static int32_t fitted(Fit *fit, uint64_t device, ElisaLearnFitPlan asked, uint32_t *cancelled) {
    uint8_t message[256] = "";
    const size_t given = fit->count * FRAMES * BATCH;
    const int32_t status = elisa_learn_network_fit_on(
        fit->counts, LENGTH, fit->cells, fit->size, &rule, &asked, rates, PASSES, inputs, given * INPUTS, targets, given, inputs,
        given * INPUTS, targets, given, fit->losses, fit->count * PASSES, fit->validation, fit->count * PASSES, fit->seconds, PASSES,
        fit->passes, 2, device, message, sizeof message, cancelled);
    if (message[0] != 0) fprintf(stderr, "%s\n", (const char *)message);
    return status;
}

/* With no device the fit is `elisa_learn_network_fit`, bit for bit. */
static void on_the_processor(void) {
    Fit fit = begun(1, 0), other = begun(1, 0);
    ElisaLearnFitPlan asked = plan;
    REQUIRE(fitted(&fit, 0, plan, NULL) == 0);
    REQUIRE(elisa_learn_network_fit(other.counts, LENGTH, other.cells, other.size, &rule, &asked, rates, PASSES, inputs,
                                    FRAMES * BATCH * INPUTS, targets, FRAMES * BATCH, inputs, FRAMES * BATCH * INPUTS, targets,
                                    FRAMES * BATCH, other.losses, PASSES, other.validation, PASSES, other.seconds, PASSES, other.passes, 2,
                                    NULL) == 0);
    REQUIRE(memcmp(fit.losses, other.losses, sizeof fit.losses) == 0 && memcmp(fit.cells, other.cells, fit.size * sizeof *fit.cells) == 0);
    REQUIRE(fit.losses[PASSES - 1] < 0.2 * fit.losses[0]);
    free(fit.cells);
    free(other.cells);
}

/* A GPU takes the same passes, but for rounding, and picks its best one from its own losses. */
static void on_a_gpu(uint64_t device, size_t count) {
    Fit here = begun(count, 0), there = begun(count, 0);
    REQUIRE(fitted(&here, 0, plan, NULL) == 0 && fitted(&there, device, plan, NULL) == 0);
    REQUIRE(there.passes[0] == here.passes[0] && there.counts[2] == here.counts[2] && there.counts[3] == here.counts[3]);
    for (size_t index = 0; index < count * PASSES; index++) {
        REQUIRE(fabs(there.losses[index] - here.losses[index]) < 1e-3 + 0.05 * here.losses[index]);
        REQUIRE(fabs(there.validation[index] - here.validation[index]) < 1e-3 + 0.05 * here.validation[index]);
    }
    /* What came back is the network after its best pass, which the processor can go on with. */
    double *best = there.validation + (there.passes[1] - 1) * count, found[MOST];
    REQUIRE(there.passes[1] > 0);
    float *twice = malloc(2 * count * FRAMES * BATCH * (INPUTS + 1) * sizeof *twice), *wanted = twice + 2 * count * FRAMES * BATCH * INPUTS;
    REQUIRE(twice != NULL);
    for (size_t frame = 0; frame < count * FRAMES * 2; frame++) {
        memcpy(twice + frame * BATCH * INPUTS, inputs + frame / 2 * BATCH * INPUTS, BATCH * INPUTS * sizeof *twice);
        memcpy(wanted + frame * BATCH, targets + frame / 2 * BATCH, BATCH * sizeof *twice);
    }
    REQUIRE(elisa_learn_network_evaluate(there.counts, LENGTH, there.cells, there.size, &rule, twice, 2 * count * FRAMES * BATCH * INPUTS,
                                         wanted, 2 * count * FRAMES * BATCH, found, count) == 0);
    for (size_t index = 0; index < count; index++) REQUIRE(fabs(found[index] - best[index]) < 1e-4);
    free(twice);
    free(here.cells);
    free(there.cells);
}

/* What a caller hears of a fit, and the pass after which it stops one. */
typedef struct {
    int begun, finished;
    uint64_t stop_after;
} Heard;

static int32_t heard(void *context, uint64_t pass, uint32_t stage, double *values, uint64_t count) {
    Heard *seen = context;
    if (stage == 1) {
        REQUIRE(count == 1);
        values[0] = 0.01 / (double)(1 + pass / 20);
        seen->begun++;
        return 0;
    }
    REQUIRE(stage == 4);
    seen->finished++;
    return pass + 1 == seen->stop_after ? 1 : 0;
}

/* A fit that calls back, stops halfway and goes on from its file ends as one that never
   stopped, also with a seed below zero that takes 160 bits. */
static void observed_on(uint64_t device) {
    double losses[2][PASSES], validation[PASSES], seconds[PASSES];
    Fit whole = begun(1, 0), halves = begun(1, 0);
    float *best = calloc(whole.size, sizeof *best);
    uint64_t best_counts[LENGTH];
    const char *kept = "build/library_test/device_fit";
    REQUIRE(best != NULL);
    remove(kept);
    for (int part = 0; part < 3; part++) {
        Fit *fit = part == 0 ? &whole : &halves;
        const int index = part > 0;
        Heard seen = {.stop_after = part == 1 ? PASSES / 2 : 0};
        ElisaLearnFitObserver observer = {.context = &seen, .watch = heard, .stages = 5, .hold = 1, .resumed = part == 2,
                                          .fit_path = part > 0 ? (uint8_t *)kept : NULL};
        ElisaLearnFitPlan asked = plan;
        asked.patience = 0;
        asked.below = 1;
        uint32_t above[3] = {1, 0, 7};
        ElisaLearnFitPlace place = {.device = device, .seed_above = above, .seed_words = 3, .vectorized = 1};
        uint8_t message[256] = "";
        const int32_t status = elisa_learn_network_fit_observed_on(
            fit->counts, LENGTH, fit->cells, fit->size, &rule, &asked, &observer, rates, PASSES, inputs, FRAMES * BATCH * INPUTS,
            targets, FRAMES * BATCH, inputs, FRAMES * BATCH * INPUTS, targets, FRAMES * BATCH, NULL, 0, NULL, 0, NULL, 0,
            losses[index], PASSES, validation, PASSES, NULL, 0, seconds, PASSES, fit->passes, 2, best_counts, LENGTH, best,
            fit->size, &place, NULL, 0, message, sizeof message, NULL);
        if (message[0] != 0) fprintf(stderr, "%s\n", (const char *)message);
        REQUIRE(status == 0 && seen.begun == seen.finished && seen.finished == (part == 0 ? PASSES : PASSES / 2));
    }
    REQUIRE(memcmp(losses[0], losses[1], sizeof losses[0]) == 0 && memcmp(whole.passes, halves.passes, sizeof whole.passes) == 0);
    REQUIRE(memcmp(whole.cells, halves.cells, whole.size * sizeof *whole.cells) == 0);
    REQUIRE(memcmp(whole.counts, halves.counts, sizeof whole.counts) == 0 && whole.passes[0] == PASSES);
    REQUIRE(losses[0][PASSES - 1] < 0.2 * losses[0][0]);
    free(whole.cells);
    free(halves.cells);
    free(best);
}

static void refused(uint64_t device) {
    uint32_t cancelled = 1;
    Fit fit = begun(1, 0), learned = begun(1, 4);
    const float weight = fit.cells[0];
    REQUIRE(fitted(&fit, device, plan, &cancelled) == CANCELLED && fit.passes[0] == 0 && fit.cells[0] == weight);
    ElisaLearnFitPlan asked = plan;
    asked.hold = 5;
    REQUIRE(fitted(&fit, device, asked, NULL) == SHAPE && fit.cells[0] == weight);
    /* Backward weights learn on the processor alone. */
    REQUIRE(fitted(&learned, device, plan, NULL) == (device == 0 ? 0 : SETTING));
    free(fit.cells);
    free(learned.cells);
}

typedef struct {
    float *scale;
    int passes;
} Slowing;

static int32_t slows_one(void *context, uint64_t pass, uint32_t stage, double *values, uint64_t count) {
    Slowing *slowing = context;
    (void)values, (void)count;
    REQUIRE(stage == 4);
    if (pass == 1) *slowing->scale = 0.5f;
    slowing->passes++;
    return 0;
}

/* Networks of one fit may learn at scales of their own on the processor. A device, which has one scale for each layer, refuses
   them, also where they get other scales between two passes. */
static void minds_the_scales(uint64_t device) {
    Fit fit = begun(2, 0);
    uint64_t place[2];
    REQUIRE(elisa_learn_network_place(fit.counts, LENGTH, 0, 9, place, 2) == 0 && place[1] == 1);
    float *scale = fit.cells + fit.size / 2 + place[0], before = fit.cells[0];
    *scale = 0.5f;
    REQUIRE(fitted(&fit, device, plan, NULL) == (device == 0 ? 0 : SETTING) && (fit.cells[0] == before) == (device != 0));
    *scale = 1;
    Slowing slowing = {.scale = scale};
    ElisaLearnFitObserver observer = {.context = &slowing, .watch = slows_one, .stages = 4, .hold = 1};
    ElisaLearnFitPlan asked = {.copies = 2, .hold = 1, .rested = 1};
    ElisaLearnFitPlace there = {.device = device};
    uint8_t message[256] = "";
    const size_t given = 2 * FRAMES * BATCH;
    const int32_t status = elisa_learn_network_fit_observed_on(
        fit.counts, LENGTH, fit.cells, fit.size, &rule, &asked, &observer, rates, PASSES, inputs, given * INPUTS, targets, given, NULL, 0,
        NULL, 0, NULL, 0, NULL, 0, NULL, 0, fit.losses, 2 * PASSES, NULL, 0, NULL, 0, fit.seconds, PASSES, fit.passes, 2, NULL, 0, NULL, 0,
        &there, NULL, 0, message, sizeof message, NULL);
    REQUIRE(status == (device == 0 ? 0 : SETTING) && slowing.passes == (device == 0 ? PASSES : 2));
    REQUIRE(device == 0 || strstr((const char *)message, "learning-rate scale") != NULL);
    free(fit.cells);
}

int main(int count, char **words) {
    REQUIRE(elisa_learn_abi_version() == 1);
    uint32_t state = 3;
    for (size_t row = 0; row < MOST * FRAMES * BATCH; row++) {
        for (size_t input = 0; input < INPUTS; input++) {
            state = state * 1664525u + 1013904223u;
            inputs[row * INPUTS + input] = (float)(state >> 8) / 8388608.0f - 1.0f;
        }
        targets[row] = inputs[row * INPUTS] * inputs[row * INPUTS + 1];
    }
    for (size_t pass = 0; pass < PASSES; pass++) rates[pass] = 0.01;
    on_the_processor();
    observed_on(0);
    refused(0);
    minds_the_scales(0);
    if (count != 3) return 0;
    uint64_t device = 0;
    uint8_t message[256] = "";
    if (elisa_learn_device_open(words[1], words[2], &device, 1, message, sizeof message) != 0) {
        fprintf(stderr, "%s\n", (const char *)message);
        return 1;
    }
    on_a_gpu(device, 1);
    on_a_gpu(device, 2);
    observed_on(device);
    refused(device);
    minds_the_scales(device);
    elisa_learn_device_close(device);
    return 0;
}
