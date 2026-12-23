/* Trains one network twice on the processor, by whole blocks and by the phases of each block through the entry points
 * that a GPU backend has too, and requires the same bits of both. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_networks.h"

enum { BATCH = 3, INPUTS = 5, HIDDEN = 7, OUTPUTS = 3, LAYERS = 2, NEURONS = HIDDEN + OUTPUTS, STEPS = 23, LENGTH = 6, PASSES = 4,
       PARAMETERS = HIDDEN * (INPUTS + 1) + OUTPUTS * (HIDDEN + 1), PROGRESS = 8, WORDS = 32,
       FACTORS = HIDDEN * HIDDEN + (INPUTS + 1) * (INPUTS + 1) + OUTPUTS * OUTPUTS + (HIDDEN + 1) * (HIDDEN + 1),
       /* Where the curvature's doubles begin: behind what a GPU keeps of it. */
       DOUBLES = 2 * FACTORS + 1 + 2 * PARAMETERS + LAYERS * (2 + 64), KEPT = (BATCH + 3) * NEURONS };
enum { TAPES = 1, REVERSE = 2, CALIBRATE = 4, WHITEN = 8, GRADIENT = 16, STEP = 32 };
enum { HOLD, FOLD, DIVIDE };
/* Places of a layer's descent among its words. */
enum { MOMENTUM = 25, NESTEROV, STEPPING, FIRST_STEP, SECOND_DECAY, EPSILON };

static uint8_t message[256];

#define REQUIRE(condition)                                                                      \
    do {                                                                                        \
        if (!(condition)) {                                                                     \
            fprintf(stderr, "line %d: %s (%s)\n", __LINE__, #condition, (const char *)message); \
            exit(1);                                                                            \
        }                                                                                       \
    } while (0)

typedef struct {
    ElisaLearnNetworkRule rule;
    ElisaLearnBlockPlan plan;
    double eta;
    uint64_t moments;
} Case;

typedef struct {
    uint64_t *counts, progress[PROGRESS];
    float *cells;
    double *values;
    size_t length, size, kept;
} Learner;

/* What a training by phases carries, as `progress` and the damping do for whole blocks. */
typedef struct {
    uintptr_t device;
    uint32_t layers[LAYERS * WORDS];
    uint64_t blocks, folds, kept, refused, steps;
    int continues, inverted;
    double damping;
} Phases;

static float inputs[STEPS * BATCH * INPUTS], targets[STEPS * BATCH * OUTPUTS];

static Learner begun(Case *given, uint64_t seed) {
    const uint64_t widths[LAYERS + 1] = {INPUTS, HIDDEN, OUTPUTS}, activations[LAYERS] = {1, 2}, extras[LAYERS] = {0, 0};
    Learner learner = {.length = (size_t)elisa_learn_network_counts(LAYERS)};
    REQUIRE((learner.counts = calloc(learner.length, sizeof *learner.counts)) != NULL);
    REQUIRE(elisa_learn_network_describe(learner.counts, learner.length, BATCH, widths, LAYERS + 1, activations, LAYERS, extras,
                                         LAYERS, given->moments) == 0);
    learner.size = (size_t)elisa_learn_network_cells(learner.counts, learner.length);
    learner.kept = (size_t)elisa_learn_blocks_values(learner.counts, learner.length, 1, &given->plan);
    REQUIRE((learner.cells = calloc(learner.size, sizeof *learner.cells)) != NULL);
    REQUIRE((learner.values = calloc(learner.kept, sizeof *learner.values)) != NULL);
    REQUIRE(elisa_learn_network_begin(learner.counts, learner.length, learner.cells, learner.size, seed) == 0);
    REQUIRE(elisa_learn_blocks_begin(learner.counts, learner.length, learner.cells, learner.size, learner.progress, PROGRESS,
                                     learner.values, learner.kept, &given->plan) == 0);
    return learner;
}

static void released(Learner *learner) {
    free(learner->counts);
    free(learner->cells);
    free(learner->values);
}

static uint32_t bits(float value) {
    uint32_t found;
    memcpy(&found, &value, sizeof found);
    return found;
}

static ElisaLearnPhasePlan asked(Case *given, const Phases *phases, uint32_t kinds) {
    return (ElisaLearnPhasePlan){.length = LENGTH, .phases = kinds, .calibrated = given->plan.calibrated,
                                 .continues = (uint32_t)phases->continues, .feeds_back = given->plan.calibrated, .supervised = 1,
                                 .record_layer = LAYERS, .forgetting = (float)given->plan.forgetting,
                                 .whiten = (float)given->plan.whiten, .whiten_cut = (float)given->plan.whiten_cut,
                                 .whiten_band = (float)given->plan.whiten_band};
}

static float run(Case *given, Phases *phases, ElisaLearnPhasePlan plan, size_t first, size_t steps) {
    const double decay = (double)(float)given->eta * (double)(float)given->rule.weight_decay;
    float loss = NAN;
    uint32_t passes = 9;
    REQUIRE(elisa_learn_processor_run_blocks(phases->device, phases->layers, LAYERS, 1, (uintptr_t)(inputs + first * BATCH * INPUTS),
                                             (uintptr_t)(targets + first * BATCH * OUTPUTS), BATCH, (uint32_t)steps,
                                             (float)given->rule.dt, (float)given->rule.tau_m, (float)given->rule.tau_r,
                                             (float)given->eta, (float)(1.0 - (double)(float)decay), &plan, &loss, 0, &passes,
                                             message, sizeof message) == 1);
    REQUIRE(passes == 1);
    return loss;
}

static void moved(Phases *phases, uint32_t action, double amount, uint32_t rows) {
    REQUIRE(elisa_learn_processor_newton(phases->device, action, LAYERS, 1, (float)amount, rows, message, sizeof message) == 1);
}

static void stepping(Case *given, Phases *phases) {
    for (size_t layer = 0; layer < LAYERS; layer++) {
        uint32_t *words = phases->layers + layer * WORDS;
        words[MOMENTUM] = bits((float)given->rule.momentum);
        words[NESTEROV] = given->rule.nesterov;
        words[STEPPING] = given->rule.adam;
        words[FIRST_STEP] = (uint32_t)phases->steps;
        words[SECOND_DECAY] = bits((float)given->rule.second_decay);
        words[EPSILON] = bits((float)given->rule.epsilon);
    }
}

/* The state of a device, whose cells between a layer's biases and its scale are those of its trajectory. */
static void state_of(const Phases *phases, float *cells, size_t size) {
    REQUIRE(elisa_learn_processor_read(phases->device, cells, size, message, sizeof message) == 1);
}

static void with_trajectory(const Learner *learner, const float *source, float *cells) {
    for (uint64_t layer = 0; layer < LAYERS; layer++)
        for (uint64_t part = 2; part <= 8; part++) {
            uint64_t found[2];
            REQUIRE(elisa_learn_network_place(learner->counts, learner->length, layer, part, found, 2) == 0);
            memcpy(cells + found[0], source + found[0], found[1] * sizeof *cells);
        }
}

/* One block with a step that a curvature divides, as a caller that adds something between the phases takes it. */
static float divided(Case *given, const Learner *learner, Phases *phases, uint32_t credit, size_t first, size_t steps) {
    ElisaLearnBlockPlan *plan = &given->plan;
    float *start = calloc(3 * learner->size, sizeof *start), *before = start + learner->size, *after = before + learner->size;
    REQUIRE(start != NULL);
    state_of(phases, start, learner->size);
    const float loss = run(given, phases, asked(given, phases, credit), first, steps);
    phases->continues = 1;
    moved(phases, HOLD, 0, 0);
    if (phases->blocks % plan->probe_every == 0) {
        if (phases->folds % plan->invert_every == 0) phases->inverted = 0;
        phases->folds++;
        if (plan->curvature == 1) {
            ElisaLearnPhasePlan probe = asked(given, phases, REVERSE | GRADIENT);
            probe.probing = 1;
            probe.seed = plan->probe_seed + (uint32_t)phases->folds;
            run(given, phases, probe, first, steps);
        }
        moved(phases, FOLD, plan->curvature_decay, plan->curvature_block);
    }
    phases->blocks++;
    state_of(phases, before, learner->size);
    if (!phases->inverted) {
        REQUIRE(elisa_learn_processor_invert_curvature(phases->device, LAYERS, 1, 0, (float)phases->damping,
                                                       (float)(1.0 - pow(plan->curvature_decay, (double)phases->folds)),
                                                       plan->curvature_block, message, sizeof message) == 1);
        phases->inverted = 1;
    }
    moved(phases, DIVIDE, plan->step_bound, plan->curvature_block);
    run(given, phases, asked(given, phases, STEP), first, steps);
    if (plan->trust) {
        state_of(phases, after, learner->size);
        with_trajectory(learner, start, after);
        REQUIRE(elisa_learn_processor_write(phases->device, after, learner->size, 0, message, sizeof message) == 1);
        const int lowered = run(given, phases, asked(given, phases, TAPES), first, steps) < loss;
        const double least = plan->damping_floor > 1e-8 ? plan->damping_floor : 1e-8, earlier = phases->damping;
        phases->damping = lowered ? fmax(earlier / 2, least) : fmin(earlier * 4, 1e4);
        if (phases->damping != earlier) phases->inverted = 0;
        phases->kept += (uint64_t)lowered;
        phases->refused += (uint64_t)!lowered;
        with_trajectory(learner, before, after);
        REQUIRE(elisa_learn_processor_write(phases->device, lowered ? after : before, learner->size, 0, message, sizeof message) == 1);
    }
    free(start);
    return loss;
}

static Phases placed(Case *given, Learner *learner, uint32_t threads) {
    Phases phases = {.damping = fmax(given->plan.damping, given->plan.damping_floor)};
    REQUIRE(elisa_learn_processor_layers(learner->counts, learner->length, learner->cells, learner->size, phases.layers,
                                         LAYERS * WORDS) == 0);
    phases.device = elisa_learn_processor_create(learner->cells, learner->size, threads, message, sizeof message);
    REQUIRE(phases.device != 0);
    return phases;
}

static void agree(Case *given, uint64_t seed) {
    Learner whole = begun(given, seed), apart = begun(given, seed);
    Phases phases = placed(given, &apart, 1 + (uint32_t)seed % 3);
    double losses[PASSES], rates[PASSES], seconds[4];
    for (size_t pass = 0; pass < PASSES; pass++) rates[pass] = given->eta;
    REQUIRE(elisa_learn_blocks_train(whole.counts, whole.length, whole.cells, whole.size, whole.progress, PROGRESS, whole.values,
                                     whole.kept, &given->rule, &given->plan, rates, PASSES, inputs, STEPS * BATCH * INPUTS, targets,
                                     STEPS * BATCH * OUTPUTS, losses, PASSES, seconds, 4, 0, message, sizeof message, NULL) == 0);
    const uint32_t credit = TAPES | REVERSE | GRADIENT | (given->plan.calibrated ? CALIBRATE : 0) |
                            (given->plan.whiten != 0 || given->plan.whiten_band != 0 ? WHITEN : 0);
    for (size_t pass = 0; pass < PASSES; pass++) {
        double total = 0;
        for (size_t first = 0; first < STEPS; first += LENGTH) {
            const size_t steps = STEPS - first < LENGTH ? STEPS - first : LENGTH;
            if (given->plan.curvature != 0) {
                total += (double)steps * divided(given, &apart, &phases, credit, first, steps);
                continue;
            }
            stepping(given, &phases);
            /* The phases of one block in as many calls as there are, or in one, or a whole pass at once. */
            if (pass == 0) {
                total += (double)steps * run(given, &phases, asked(given, &phases, TAPES), first, steps);
                for (uint32_t kind = REVERSE; kind <= STEP; kind *= 2)
                    if ((credit | STEP) & kind) run(given, &phases, asked(given, &phases, kind), first, steps);
            } else if (pass == 1) {
                total += (double)steps * run(given, &phases, asked(given, &phases, credit | STEP), first, steps);
            } else {
                total = STEPS * (double)run(given, &phases, asked(given, &phases, credit | STEP), 0, STEPS);
                phases.steps += (STEPS - 1) / LENGTH + 1;
                break;
            }
            phases.continues = 1;
            phases.steps++;
        }
        REQUIRE(fabs(total / STEPS - losses[pass]) <= 1e-6 * losses[pass]);
    }
    state_of(&phases, apart.cells, apart.size);
    REQUIRE(memcmp(whole.cells, apart.cells, whole.size * sizeof *whole.cells) == 0);
    /* What the blocks left: the earlier features, then the sums and the gains. */
    float left[PARAMETERS + 3 * NEURONS + 3 * BATCH * NEURONS];
    REQUIRE(elisa_learn_processor_read_blocks(phases.device, left, sizeof left / sizeof *left, 0, message, sizeof message) == 1);
    for (size_t place = 0; given->plan.calibrated && place < KEPT; place++) {
        const size_t at = place < BATCH * NEURONS ? PARAMETERS + (3 + BATCH) * NEURONS + place : PARAMETERS + place - BATCH * NEURONS;
        REQUIRE(whole.values[1 + place] == (double)left[at]);
    }
    if (given->plan.curvature != 0) {
        double factors[2 * FACTORS];
        float singles[2 * FACTORS], between[DOUBLES - 2 * FACTORS];
        REQUIRE(elisa_learn_processor_read_curvature(phases.device, (float *)factors, 4 * FACTORS, DOUBLES, message, sizeof message) == 1);
        REQUIRE(memcmp(factors, whole.values + 1 + KEPT, sizeof factors) == 0);
        REQUIRE(elisa_learn_processor_read_curvature(phases.device, singles, 2 * FACTORS, 0, message, sizeof message) == 1);
        for (size_t place = 0; place < 2 * FACTORS; place++) REQUIRE(singles[place] == (float)factors[place]);
        REQUIRE(elisa_learn_processor_read_curvature(phases.device, between, DOUBLES - 2 * FACTORS, 2 * FACTORS, message, sizeof message) == 1);
        for (size_t place = 0; place < DOUBLES - 2 * FACTORS; place++) REQUIRE(between[place] == 0);
        /* Written in single precision and then bit for bit, they are what they were. */
        REQUIRE(elisa_learn_processor_write_curvature(phases.device, singles, 2 * FACTORS, 0, message, sizeof message) == 1);
        REQUIRE(elisa_learn_processor_write_curvature(phases.device, (float *)factors, 4 * FACTORS, DOUBLES, message, sizeof message) == 1);
        double again[2 * FACTORS];
        REQUIRE(elisa_learn_processor_read_curvature(phases.device, (float *)again, 4 * FACTORS, DOUBLES, message, sizeof message) == 1);
        REQUIRE(memcmp(factors, again, sizeof factors) == 0);
        REQUIRE(whole.progress[0] == phases.blocks && whole.progress[1] == phases.folds && whole.progress[2] == phases.kept &&
                whole.progress[3] == phases.refused && whole.values[0] == phases.damping);
    }
    elisa_learn_processor_destroy(phases.device);
    released(&whole);
    released(&apart);
}

/* The text of the refusal when PLAN is run, which leaves the device's state as it was. */
static const char *refusal(Phases *phases, ElisaLearnPhasePlan plan, uint32_t networks, uint32_t steps, uintptr_t frames, uintptr_t recorded) {
    float loss;
    uint32_t passes;
    message[0] = 0;
    REQUIRE(elisa_learn_processor_run_blocks(phases->device, phases->layers, LAYERS, networks, frames, (uintptr_t)targets, BATCH, steps, 0.1f,
                                             0.4f, 0.3f, 0.01f, 1, &plan, &loss, recorded, &passes, message, sizeof message) == 0);
    REQUIRE(message[0] != 0);
    return (const char *)message;
}

static void refusals(Case *given) {
    Learner learner = begun(given, 1);
    Phases phases = placed(given, &learner, 0);
    const ElisaLearnPhasePlan plain = asked(given, &phases, TAPES | REVERSE | GRADIENT);
    ElisaLearnPhasePlan plan;
    const uintptr_t frames = (uintptr_t)inputs;
    float value = 0;
#define REFUSED(field, number, text)                                       \
    plan = plain;                                                          \
    plan.field = number;                                                   \
    REQUIRE(strstr(refusal(&phases, plan, 1, LENGTH, frames, 0), text) != NULL)
    REFUSED(products, 1, "single precision");
    REFUSED(half_rates, 1, "single precision");
    REFUSED(supervised, 2, "every output");
    REFUSED(record_layer, 1, "record");
    REFUSED(feeds_back, 0, "hear");
    REFUSED(length, 0, "at least one step");
    REFUSED(whole_batch, BATCH - 1, "whole batch");
    REFUSED(phases, REVERSE, "gradient of a block");
    REFUSED(phases, STEP, "gradient of a block");
    REQUIRE(strstr(refusal(&phases, plain, 2, LENGTH, frames, 0), "one network") != NULL);
    REQUIRE(strstr(refusal(&phases, plain, 1, LENGTH, frames, frames), "records no rates") != NULL);
    REQUIRE(strstr(refusal(&phases, plain, 1, LENGTH, 0, 0), "none were given") != NULL);
    REQUIRE(strstr(refusal(&phases, plain, 1, 0, frames, 0), "a step") != NULL);
    REQUIRE(elisa_learn_processor_read_blocks(phases.device, &value, 1, 0, message, sizeof message) == 0);
    REQUIRE(elisa_learn_processor_newton(phases.device, HOLD, LAYERS, 1, 0, 0, message, sizeof message) == 0);
    run(given, &phases, plain, 0, LENGTH);
    REQUIRE(strstr(refusal(&phases, asked(given, &phases, REVERSE), 1, LENGTH - 1, frames, 0), "tape") != NULL);
    REQUIRE(elisa_learn_processor_read_blocks(phases.device, &value, 1, PARAMETERS + 3 * NEURONS + 3 * BATCH * NEURONS, message, sizeof message) == 0);
    REQUIRE(elisa_learn_processor_read_curvature(phases.device, &value, 1, 0, message, sizeof message) == 0);
    REQUIRE(elisa_learn_processor_newton(phases.device, FOLD, LAYERS, 1, 0.9f, 0, message, sizeof message) == 0);
    REQUIRE(elisa_learn_processor_newton(phases.device, HOLD, LAYERS, 1, 0, 0, message, sizeof message) == 1);
    REQUIRE(elisa_learn_processor_newton(phases.device, 3, LAYERS, 1, 0, 0, message, sizeof message) == 0);
    REQUIRE(elisa_learn_processor_newton(phases.device, 4, LAYERS, 1, 0, 0, message, sizeof message) == 0);
    /* Factors of nothing have no inverse without damping. */
    REQUIRE(elisa_learn_processor_invert_curvature(phases.device, LAYERS, 1, 0, 0, 1, 0, message, sizeof message) == 2);
    REQUIRE(elisa_learn_processor_read(phases.device, learner.cells, learner.size - 1, message, sizeof message) == 0);
    REQUIRE(elisa_learn_processor_write(phases.device, learner.cells, learner.size, 1, message, sizeof message) == 0);
    phases.layers[2] = (uint32_t)learner.size;
    REQUIRE(strstr(refusal(&phases, plain, 1, LENGTH, frames, 0), "model state") != NULL);
    REQUIRE(elisa_learn_processor_create(NULL, 0, 1, message, sizeof message) == 0);
    elisa_learn_processor_destroy(0);
    elisa_learn_processor_destroy(phases.device);
    released(&learner);
#undef REFUSED
}

int main(void) {
    const ElisaLearnNetworkRule plain = {.dt = 0.1, .tau_m = 0.4, .tau_r = 0.3};
    ElisaLearnNetworkRule decaying = plain, momentum = plain, adam = plain;
    const ElisaLearnBlockPlan open = {.length = LENGTH, .forgetting = 0.99, .whiten_cut = 0.1}, curved = {
        .length = LENGTH, .forgetting = 0.99, .whiten_cut = 0.1, .damping = 0.3, .damping_floor = 0.01, .curvature_decay = 0.9,
        .step_bound = 0.005, .curvature = 1, .probe_every = 2, .invert_every = 1, .probe_seed = 5};
    ElisaLearnBlockPlan calibrated = open, whitened = open, smoothed = open, gauss = curved, trusted = curved, fisher = curved, small = curved;
    decaying.weight_decay = 0.01;
    momentum.momentum = 0.8;
    momentum.nesterov = 1;
    adam.adam = 1;
    adam.momentum = 0.8;
    adam.second_decay = 0.99;
    adam.epsilon = 1e-8;
    calibrated.calibrated = smoothed.calibrated = gauss.calibrated = trusted.calibrated = 1;
    whitened.whiten = 1.0;
    smoothed.whiten = 0.5;
    smoothed.whiten_cut = 0.25;
    smoothed.whiten_band = 0.15;
    trusted.trust = small.trust = 1;
    trusted.curvature_block = 3;
    fisher.curvature = 2;
    fisher.invert_every = 2;
    fisher.step_bound = 0.02;
    small.damping_floor = 1e-4;
    small.step_bound = 0;
    small.whiten = 0.5;
    Case cases[] = {{plain, open, 0.02, 0}, {decaying, calibrated, 0.02, 0}, {momentum, smoothed, 0.002, 1}, {adam, whitened, 0.003, 2},
                          {plain, gauss, 1.0, 0}, {plain, trusted, 1.0, 0}, {plain, fisher, 1.0, 0}, {plain, small, 1.0, 0}};
    REQUIRE(elisa_learn_abi_version() == 1 && sizeof(ElisaLearnPhasePlan) == 19 * sizeof(uint32_t));
    for (size_t index = 0; index < sizeof inputs / sizeof *inputs; index++) inputs[index] = (float)sin(0.7 * (double)index);
    for (size_t index = 0; index < sizeof targets / sizeof *targets; index++) targets[index] = (float)(0.5 + 0.4 * sin(0.3 * (double)index));
    for (size_t number = 0; number < sizeof cases / sizeof *cases; number++)
        for (uint64_t seed = 0; seed < 25; seed++) agree(&cases[number], seed);
    refusals(&cases[1]);
    return 0;
}
