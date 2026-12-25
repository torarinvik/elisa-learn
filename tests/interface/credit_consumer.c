/* Teaches networks from signals at their outputs, and compares the gradients with what small changes do, through the headers alone. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_credit.h"
#include "elisa_learn_networks.h"
#include "growth.h"

enum { INPUTS = 2, HIDDEN = 6, OUTPUTS = 2, LAYERS = 2, STEPS = 5, ROWS = 3, LENGTH = 5 + 3 * LAYERS + 1 };
enum { NEURONS = HIDDEN + OUTPUTS, WEIGHTS = (INPUTS + 1) * HIDDEN + (HIDDEN + 1) * OUTPUTS, GATES = INPUTS + HIDDEN };
enum { FRAMES = STEPS * ROWS, EXAMPLES = 64, ROUNDS = 200 };
enum { SHAPE = 1, CANCELLED = 5, SETTING = 11 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

typedef struct {
    uint64_t counts[LENGTH];
    float *cells;
    size_t size;
} Network;

#define WHOLE(network) (network).counts, LENGTH, (network).cells, (network).size

static uint32_t state = 11;

/* Evenly from -1 to 1. */
static float drawn(void) {
    state = state * 1664525u + 1013904223u;
    return (float)(state >> 8) / 8388608.0f - 1.0f;
}

static void fill(float *values, size_t count) {
    for (size_t index = 0; index < count; index++) values[index] = drawn();
}

/* EXTRA is what the hidden layer has besides its weights. */
static Network begun_with(uint64_t batch, uint64_t seed, uint64_t extra) {
    const uint64_t widths[LAYERS + 1] = {INPUTS, HIDDEN, OUTPUTS}, activations[LAYERS] = {1, 0}, extras[LAYERS] = {extra, 0};
    Network network;
    REQUIRE(elisa_learn_network_describe(network.counts, LENGTH, batch, widths, LAYERS + 1, activations, LAYERS, extras, LAYERS, 0) == 0);
    network.size = (size_t)elisa_learn_network_cells(network.counts, LENGTH);
    network.cells = calloc(network.size, sizeof *network.cells);
    REQUIRE(network.cells != NULL && elisa_learn_network_begin(WHOLE(network), seed) == 0);
    return network;
}

static Network begun(uint64_t batch, uint64_t seed) { return begun_with(batch, seed, 0); }

/* One whose hidden neurons have time constants of their own, a little above the steps' length. */
static Network begun_apart(uint64_t batch, uint64_t seed) {
    enum { MEMBRANES = 1, PROSPECTS = 2, FIRST_TIMES = 10 };
    Network network = begun_with(batch, seed, MEMBRANES + PROSPECTS);
    for (uint64_t part = 0; part < 2; part++) {
        uint64_t place[2];
        REQUIRE(elisa_learn_network_place(network.counts, LENGTH, 0, FIRST_TIMES + part, place, 2) == 0 && place[1] == HIDDEN);
        for (int neuron = 0; neuron < HIDDEN; neuron++) network.cells[place[0] + neuron] = 0.12f + 0.05f * (float)neuron;
    }
    return network;
}

/* Where a weight or bias is that a gradient belongs to: every layer's weights and then its biases. */
static float *parameter(Network *network, int number) {
    for (uint64_t layer = 0; layer < LAYERS; layer++)
        for (uint64_t part = 0; part < 2; part++) {
            uint64_t place[2];
            REQUIRE(elisa_learn_network_place(network->counts, LENGTH, layer, part, place, 2) == 0);
            if (number < (int)place[1]) return network->cells + place[0] + number;
            number -= (int)place[1];
        }
    return NULL;
}

static ElisaLearnCreditBlock block = {.dt = 0.1, .tau_m = 0.4, .tau_r = 0.2, .steps = STEPS, .fresh = 1};
static float inputs[FRAMES * INPUTS], gates[FRAMES * GATES], spans[STEPS] = {0.1f, 0.2f, 0.1f, 0.15f, 0.1f};
static float wanted[FRAMES * OUTPUTS], rates[FRAMES * NEURONS];

/* The last layer's rates weighted by what is wanted of them. */
static double worth(Network *network) {
    double sum = 0;
    REQUIRE(elisa_learn_credit_run(WHOLE(*network), &block, inputs, FRAMES * INPUTS, spans, STEPS, gates, FRAMES * GATES, rates,
                                   FRAMES * NEURONS) == 0);
    for (int index = 0; index < FRAMES * OUTPUTS; index++) sum += (double)wanted[index] * rates[FRAMES * HIDDEN + index];
    return sum;
}

/* How fast the worth rises with one value. */
static double slope(Network *network, float *value) {
    const float kept = *value;
    *value = kept + 0.01f;
    double above = worth(network);
    *value = kept - 0.01f;
    double below = worth(network);
    *value = kept;
    return (above - below) / 0.02;
}

static int near(double found, double expected) { return fabs(found - expected) < 0.01 + 0.02 * fabs(expected); }

static void exact(void) {
    Network network = begun(ROWS, 3);
    uint64_t lengths[3];
    REQUIRE(elisa_learn_credit_sizes(network.counts, LENGTH, lengths, 3) == 0);
    REQUIRE(lengths[0] == NEURONS && lengths[1] == WEIGHTS && lengths[2] == GATES);
    fill(inputs, FRAMES * INPUTS);
    fill(gates, FRAMES * GATES);
    fill(wanted, FRAMES * OUTPUTS);
    float gradients[WEIGHTS] = {0}, signals[FRAMES * OUTPUTS], below[FRAMES * INPUTS], opened[FRAMES * GATES];
    const double before = worth(&network);
    memcpy(signals, wanted, sizeof signals);
    REQUIRE(elisa_learn_credit_reverse(WHOLE(network), &block, inputs, FRAMES * INPUTS, spans, STEPS, gates, FRAMES * GATES, rates,
                                       FRAMES * NEURONS, signals, FRAMES * OUTPUTS, gradients, WEIGHTS, below, FRAMES * INPUTS, opened,
                                       FRAMES * GATES) == 0);
    for (int number = 0; number < WEIGHTS; number++)
        REQUIRE(near(gradients[number], slope(&network, parameter(&network, number))));
    for (int number = 0; number < FRAMES * INPUTS; number += 7) REQUIRE(near(below[number], slope(&network, inputs + number)));
    for (int number = 0; number < FRAMES * GATES; number += 11) REQUIRE(near(opened[number], slope(&network, gates + number)));

    /* A step along the gradients makes things better, and clears them. */
    ElisaLearnCreditRule rule = {.eta = 0.01};
    REQUIRE(elisa_learn_credit_step(WHOLE(network), &rule, gradients, WEIGHTS, 0) == SHAPE);
    REQUIRE(elisa_learn_credit_step(WHOLE(network), &rule, gradients, WEIGHTS, ROWS) == 0 && gradients[0] == 0);
    REQUIRE(worth(&network) > before);

    /* What is refused changes nothing. */
    const float weight = *parameter(&network, 0);
    spans[1] = -1;
    REQUIRE(elisa_learn_credit_run(WHOLE(network), &block, inputs, FRAMES * INPUTS, spans, STEPS, NULL, 0, rates, FRAMES * NEURONS) ==
            SETTING);
    spans[1] = 0.2f;
    REQUIRE(elisa_learn_credit_run(WHOLE(network), &block, inputs, FRAMES * INPUTS, spans, STEPS, NULL, 0, rates, FRAMES * HIDDEN) ==
            SHAPE);
    block.tau_m = 0.05;
    REQUIRE(elisa_learn_credit_run(WHOLE(network), &block, inputs, FRAMES * INPUTS, NULL, 0, NULL, 0, rates, FRAMES * NEURONS) == SETTING);
    block.tau_m = 0.4;
    REQUIRE(*parameter(&network, 0) == weight);
    free(network.cells);
}

/* Traces that keep nothing give a network without memory the same credit as reversing it does. */
static void traced(void) {
    Network network = begun(ROWS, 4);
    ElisaLearnCreditBlock instant = {.dt = 0.1, .tau_m = 0.1, .tau_r = 0.1, .steps = STEPS, .fresh = 1};
    float reversed[WEIGHTS] = {0}, found[WEIGHTS] = {0}, asked[FRAMES * NEURONS], signals[FRAMES * OUTPUTS], decay = 0;
    REQUIRE(elisa_learn_credit_run(WHOLE(network), &instant, inputs, FRAMES * INPUTS, NULL, 0, NULL, 0, rates, FRAMES * NEURONS) == 0);
    memcpy(signals, wanted, sizeof signals);
    REQUIRE(elisa_learn_credit_reverse(WHOLE(network), &instant, inputs, FRAMES * INPUTS, NULL, 0, NULL, 0, rates, FRAMES * NEURONS,
                                       signals, FRAMES * OUTPUTS, reversed, WEIGHTS, NULL, 0, NULL, 0) == 0);
#define TRACE()                                                                                                                       \
    (memcpy(signals, wanted, sizeof signals),                                                                                         \
     elisa_learn_credit_trace(WHOLE(network), &instant, inputs, FRAMES * INPUTS, NULL, 0, rates, FRAMES * NEURONS, signals,           \
                              FRAMES * OUTPUTS, &decay, 1, found, WEIGHTS, asked, FRAMES * NEURONS))
    REQUIRE(TRACE() == 0);
    for (int number = 0; number < WEIGHTS; number++) REQUIRE(near(found[number], reversed[number]));
    decay = 1.5f;
    REQUIRE(TRACE() == SETTING);
    free(network.cells);
}

/* A network that reads its first output back where its second input is missing. */
static void looped(void) {
    Network network = begun(ROWS, 5);
    const uint32_t partners[INPUTS] = {0, 1};
    uint32_t filled[FRAMES * INPUTS];
    float gradients[WEIGHTS] = {0}, signals[FRAMES * OUTPUTS];
    fill(inputs, FRAMES * INPUTS);
    for (int row = ROWS; row < FRAMES; row++) inputs[row * INPUTS + 1] = NAN;
    float shown[FRAMES * INPUTS];
    memcpy(shown, inputs, sizeof shown);
#define LOOP()                                                                                                                  \
    (memcpy(inputs, shown, sizeof shown),                                                                                       \
     elisa_learn_credit_run_loop(WHOLE(network), &block, inputs, FRAMES * INPUTS, NULL, 0, partners, INPUTS, filled,            \
                                 FRAMES * INPUTS, rates, FRAMES * NEURONS))
    REQUIRE(LOOP() == 0);
    REQUIRE(filled[1] == 0 && filled[ROWS * INPUTS + 1] == 1 && inputs[ROWS * INPUTS + 1] == rates[FRAMES * HIDDEN]);
    memcpy(signals, wanted, sizeof signals);
    REQUIRE(elisa_learn_credit_reverse_loop(WHOLE(network), &block, inputs, FRAMES * INPUTS, NULL, 0, partners, INPUTS, filled,
                                            FRAMES * INPUTS, rates, FRAMES * NEURONS, signals, FRAMES * OUTPUTS, gradients, WEIGHTS) == 0);
    for (int number = 0; number < WEIGHTS; number += 3) {
        float *value = parameter(&network, number), kept = *value;
        double ends[2];
        for (int end = 0; end < 2; end++) {
            *value = kept + (end ? 0.01f : -0.01f);
            REQUIRE(LOOP() == 0);
            ends[end] = 0;
            for (int index = 0; index < FRAMES * OUTPUTS; index++) ends[end] += (double)wanted[index] * rates[FRAMES * HIDDEN + index];
        }
        *value = kept;
        REQUIRE(near(gradients[number], (ends[1] - ends[0]) / 0.02));
    }
    free(network.cells);
}

/* Goes on as often as CONTEXT says, and gives up from then on. */
static int32_t given_up(void *context) {
    int *left = context;
    return *left > 0 ? ((*left)--, 0) : 1;
}

/* Many examples in one call, and a second network that follows the first. */
static void practised(void) {
    Network network = begun(8, 6), other = begun(1, 7);
    const ElisaLearnCreditRule rule = {.eta = 0.05};
    ElisaLearnPractice practice = {.rows = 8, .weight = 1, .shuffled = 1, .seed = 3};
    float seen[EXAMPLES * INPUTS], targets[EXAMPLES * OUTPUTS];
    double losses[ROUNDS];
    uint64_t completed = 0;
    fill(seen, EXAMPLES * INPUTS);
    for (int row = 0; row < EXAMPLES; row++) {
        targets[row * OUTPUTS] = seen[row * INPUTS] * seen[row * INPUTS + 1];
        targets[row * OUTPUTS + 1] = seen[row * INPUTS] - seen[row * INPUTS + 1];
    }
#define PRACTISE(count)                                                                                                         \
    elisa_learn_credit_practise(WHOLE(network), (ElisaLearnCreditRule *)&rule, &practice, NULL, 0, seen, EXAMPLES * INPUTS, targets, \
                                EXAMPLES * OUTPUTS, losses, count, &completed, 1)
    REQUIRE(PRACTISE(ROUNDS) == 0 && completed == ROUNDS && network.counts[2] == ROUNDS * EXAMPLES / 8);
    REQUIRE(losses[ROUNDS - 1] < 0.1 * losses[0]);
    /* No round can better the best by this much. */
    practice.patience = 2;
    practice.margin = 1000;
    REQUIRE(PRACTISE(ROUNDS) == 0 && completed == 3);
    practice.aim = 5;
    REQUIRE(PRACTISE(ROUNDS) == SETTING);

    /* The same rounds for one who listens, until the second is over. The steps of both count. */
    Network third = begun(ROWS, 7), fourth = begun(ROWS, 7);
    practice.aim = 0;
    practice.patience = 0;
    practice.margin = 0;
#define FIT(taught, count, listener)                                                                                                   \
    elisa_learn_credit_fit_rows(WHOLE(taught), (ElisaLearnCreditRule *)&rule, &practice, NULL, 0, seen, EXAMPLES * INPUTS, targets,    \
                                EXAMPLES * OUTPUTS, losses, count, &completed, 1, listener)
    int left = 1;
    ElisaLearnPracticeListener listener = {.context = &left, .cancelled = given_up};
    REQUIRE(FIT(third, ROUNDS, &listener) == CANCELLED && completed == 2 && third.counts[2] == 2 * EXAMPLES / 8);
    REQUIRE(FIT(fourth, 2, NULL) == 0 && completed == 2);
    REQUIRE(memcmp(third.cells, fourth.cells, third.size * sizeof *third.cells) == 0);
    free(third.cells);
    free(fourth.cells);

    const float start = *parameter(&other, 0), goal = *parameter(&network, 0);
    REQUIRE(elisa_learn_credit_follow(WHOLE(other), WHOLE(network), 0.25) == 0);
    REQUIRE(fabsf(*parameter(&other, 0) - (start + 0.25f * (goal - start))) < 1e-6f);
    REQUIRE(elisa_learn_credit_follow(WHOLE(other), WHOLE(network), 1.5) == SETTING);
    free(network.cells);
    free(other.cells);
}

/* Many blocks in one call end where the same blocks do that are run, compared with their targets, reversed and stepped one by one. */
static void practised_blocks(int apart) {
    Network (*const made)(uint64_t batch, uint64_t seed) = apart ? begun_apart : begun;
    enum { BLOCKS = 4, PASSES = 30, TAKEN = BLOCKS * STEPS - 2 };
    Network network = made(ROWS, 8), other = made(ROWS, 8);
    const ElisaLearnCreditRule rule = {.eta = 0.05};
    ElisaLearnPractice practice = {.weight = 1};
    float seen[TAKEN * ROWS * INPUTS], targets[TAKEN * ROWS * OUTPUTS], gradients[WEIGHTS] = {0}, signals[FRAMES * OUTPUTS];
    double losses[PASSES];
    uint64_t completed = 0;
    fill(seen, TAKEN * ROWS * INPUTS);
    for (int row = 0; row < TAKEN * ROWS; row++) {
        targets[row * OUTPUTS] = 0.5f * seen[row * INPUTS];
        targets[row * OUTPUTS + 1] = seen[row * INPUTS] - seen[row * INPUTS + 1];
    }
#define PRACTISE_BLOCKS(decays, count)                                                                                                    \
    elisa_learn_credit_practise_blocks(WHOLE(network), (ElisaLearnCreditRule *)&rule, &block, &practice, NULL, 0, decays, count,   \
                                       seen, TAKEN * ROWS * INPUTS, targets, TAKEN * ROWS * OUTPUTS, losses, PASSES, &completed, 1)
    REQUIRE(PRACTISE_BLOCKS(NULL, 0) == 0 && completed == PASSES && losses[PASSES - 1] < 0.5 * losses[0]);
    for (int number = 0; number < PASSES * BLOCKS; number++) {
        const int first = number % BLOCKS * STEPS;
        ElisaLearnCreditBlock part = block;
        part.steps = number % BLOCKS == BLOCKS - 1 ? STEPS - 2 : STEPS;
        const size_t rows = (size_t)part.steps * ROWS;
        const float *shown = seen + first * ROWS * INPUTS, *answers = targets + first * ROWS * OUTPUTS;
        REQUIRE(elisa_learn_credit_run(WHOLE(other), &part, shown, rows * INPUTS, NULL, 0, NULL, 0, rates, rows * NEURONS) == 0);
        for (size_t place = 0; place < rows * OUTPUTS; place++) signals[place] = answers[place] - rates[rows * HIDDEN + place];
        REQUIRE(elisa_learn_credit_reverse(WHOLE(other), &part, shown, rows * INPUTS, NULL, 0, NULL, 0, rates, rows * NEURONS, signals,
                                           rows * OUTPUTS, gradients, WEIGHTS, NULL, 0, NULL, 0) == 0);
        REQUIRE(elisa_learn_credit_step(WHOLE(other), (ElisaLearnCreditRule *)&rule, gradients, WEIGHTS, ROWS) == 0);
    }
    REQUIRE(memcmp(network.cells, other.cells, network.size * sizeof *network.cells) == 0);
    REQUIRE(network.counts[2] == PASSES * TAKEN && other.counts[2] == PASSES * TAKEN);

    /* The same through a network that reads none of its outputs, and one that gives up before its first block. */
    Network third = made(ROWS, 8);
    uint32_t cancelled = 0;
#define PRACTISE_LOOP(partners, count)                                                                                                    \
    elisa_learn_credit_practise_loop(WHOLE(third), (ElisaLearnCreditRule *)&rule, &block, &practice, NULL, 0, partners, count, seen,      \
                                     TAKEN * ROWS * INPUTS, targets, TAKEN * ROWS * OUTPUTS, losses, PASSES, &completed, 1, &cancelled)
    REQUIRE(PRACTISE_LOOP(NULL, 0) == 0 && completed == PASSES);
    REQUIRE(memcmp(network.cells, third.cells, network.size * sizeof *network.cells) == 0);
    cancelled = 1;
    REQUIRE(PRACTISE_LOOP(NULL, 0) == 5 && third.counts[2] == PASSES * TAKEN);
    cancelled = 0;
    /* One who listens may give up in the middle of a round, and takes credit by traces or through a loop but not both. */
    Network fourth = made(ROWS, 8);
    const uint32_t nobody[INPUTS] = {0};
    const float fading = 0.9f;
#define FIT_BLOCKS(taught, decays, traces, partners, count, listener)                                                                  \
    elisa_learn_credit_fit_blocks(WHOLE(taught), (ElisaLearnCreditRule *)&rule, &block, &practice, NULL, 0, decays, traces, partners,  \
                                  count, seen, TAKEN * ROWS * INPUTS, targets, TAKEN * ROWS * OUTPUTS, losses, PASSES, &completed, 1, listener)
    REQUIRE(FIT_BLOCKS(fourth, NULL, 0, NULL, 0, NULL) == 0 && completed == PASSES);
    REQUIRE(memcmp(network.cells, fourth.cells, network.size * sizeof *network.cells) == 0);
    int left = BLOCKS + 1;
    ElisaLearnPracticeListener listener = {.context = &left, .cancelled = given_up};
    REQUIRE(FIT_BLOCKS(fourth, NULL, 0, NULL, 0, &listener) == CANCELLED && fourth.counts[2] == PASSES * TAKEN + TAKEN + STEPS);
    REQUIRE(FIT_BLOCKS(fourth, &fading, 1, NULL, 0, NULL) == (apart ? SHAPE : 0));
    REQUIRE(FIT_BLOCKS(fourth, &fading, 1, nobody, INPUTS, NULL) == SETTING);
    free(fourth.cells);
    /* An input that never comes is read from the first output. */
    const uint32_t reads[INPUTS] = {0, 1}, beyond[INPUTS] = {0, OUTPUTS + 1};
    for (int row = 0; row < TAKEN * ROWS; row++) seen[row * INPUTS + 1] = NAN;
    REQUIRE(PRACTISE_LOOP(beyond, INPUTS) == SHAPE);
    REQUIRE(PRACTISE_LOOP(reads, INPUTS) == 0 && completed == PASSES && isfinite(losses[PASSES - 1]) && isnan(seen[1]));
    fill(seen, TAKEN * ROWS * INPUTS);

    /* Credit by traces, a round that betters nothing by so much, and examples that would have to be shuffled. */
    const float keeps = 0.5f, wrong = 1.5f;
    REQUIRE(PRACTISE_BLOCKS(&wrong, 1) == SETTING);
    practice.patience = 1;
    practice.margin = 1000;
    /* Credit by traces takes no layers with time constants of their own. */
    REQUIRE(PRACTISE_BLOCKS(&keeps, 1) == (apart ? SHAPE : 0) && (apart || completed == 2));
    practice.shuffled = 1;
    REQUIRE(PRACTISE_BLOCKS(NULL, 0) == SETTING);
    free(network.cells);
    free(other.cells);
    free(third.cells);
}

/* On a GPU of the backend `kind` in `folder`: blocks learned from as on the processor, up to the device's rounding. */
static void practised_on_a_device(const char *kind, const char *folder) {
    enum { TAKEN = 3 * STEPS - 2, PASSES = 4 };
    const ElisaLearnCreditRule rule = {.eta = 0.05};
    const ElisaLearnPractice practice = {.weight = 1};
    ElisaLearnCreditBlock block = {.dt = 0.1, .tau_m = 0.4, .tau_r = 0.2, .steps = STEPS, .fresh = 1};
    Network network = begun(ROWS, 8), other = begun(ROWS, 8);
    float seen[TAKEN * ROWS * INPUTS], targets[TAKEN * ROWS * OUTPUTS];
    double losses[PASSES], expected[PASSES];
    uint64_t completed = 0, device = 0;
    uint32_t cancelled = 0;
    uint8_t message[256] = "";
    fill(seen, TAKEN * ROWS * INPUTS);
    for (int place = 0; place < TAKEN * ROWS * OUTPUTS; place++) targets[place] = 0.5f * seen[place];
#define PRACTISE_ON(device)                                                                                                       \
    elisa_learn_credit_practise_device(WHOLE(network), (ElisaLearnCreditRule *)&rule, &block, (ElisaLearnPractice *)&practice,    \
                                       NULL, 0, seen, TAKEN * ROWS * INPUTS, targets, TAKEN * ROWS * OUTPUTS, losses, PASSES,     \
                                       &completed, 1, device, message, sizeof message, &cancelled)
    REQUIRE(PRACTISE_ON(0) == SHAPE);
    if (kind != NULL) {
        REQUIRE(elisa_learn_device_open(kind, folder, &device, 1, message, sizeof message) == 0);
        REQUIRE(elisa_learn_credit_practise_blocks(WHOLE(other), (ElisaLearnCreditRule *)&rule, &block, (ElisaLearnPractice *)&practice,
                                                   NULL, 0, NULL, 0, seen, TAKEN * ROWS * INPUTS, targets, TAKEN * ROWS * OUTPUTS,
                                                   expected, PASSES, &completed, 1) == 0);
        REQUIRE(PRACTISE_ON(device) == 0 && completed == PASSES && message[0] == 0);
        for (int pass = 0; pass < PASSES; pass++) REQUIRE(fabs(losses[pass] - expected[pass]) < 1e-5 * expected[pass]);
        REQUIRE(network.counts[2] == PASSES * TAKEN);
        cancelled = 1;
        REQUIRE(PRACTISE_ON(device) == 5 && network.counts[2] == PASSES * TAKEN);
        cancelled = 0;
        block.fresh = 0;
        REQUIRE(PRACTISE_ON(device) == SETTING);
        elisa_learn_device_close(device);
    }
    free(network.cells);
    free(other.cells);
}

/* What `judged` asks: that each rate come nearer to its target. */
typedef struct {
    const float *targets;
    int calls, gives_up;
} Wishes;

static double judged(void *context, const float *rates, float *signals, uint64_t count) {
    Wishes *wishes = context;
    double loss = 0;
    wishes->calls++;
    for (uint64_t index = 0; index < count; index++) {
        signals[index] = wishes->targets[index] - rates[index];
        loss += (double)signals[index] * signals[index];
    }
    return wishes->gives_up ? NAN : loss;
}

static void taught(void) {
    float inputs[FRAMES * INPUTS], targets[FRAMES * OUTPUTS], rates[FRAMES * NEURONS];
    const float decays[] = {0.5f};
    fill(inputs, FRAMES * INPUTS);
    fill(targets, FRAMES * OUTPUTS);
    ElisaLearnCreditRule rule = {.eta = 0.02};
    ElisaLearnCreditBlock slow = {.dt = 0.1, .tau_m = 0.5, .tau_r = 0.3, .steps = STEPS}, quick = {.dt = 1, .tau_m = 1, .tau_r = 1, .steps = STEPS};
    Wishes wishes = {targets, 0, 0};
    ElisaLearnJudge judge = {&wishes, judged};
    for (uint32_t way = 0; way < 4; way++) {
        ElisaLearnCreditBlock *block = way == 2 ? &quick : &slow;
        const uint64_t traces = way == 1;
        double loss, first = 0;
        Network network = begun(ROWS, 5);
        for (int round = 0; round < 60; round++) {
            REQUIRE(elisa_learn_credit_teach(WHOLE(network), &rule, block, way, decays, traces, &judge, inputs, FRAMES * INPUTS, rates, FRAMES * NEURONS, &loss, 1) == 0);
            if (round == 0) first = loss;
        }
        /* Going on from the end of a block, a network answers the next one differently, so its losses do not compare. */
        REQUIRE((way == 3 || loss < first) && network.counts[2] == 60 * STEPS);
        Network fresh = begun(ROWS, 5);
        REQUIRE(*parameter(&network, 0) != *parameter(&fresh, 0) && isfinite(*parameter(&network, 0)));
        free(fresh.cells);

        /* A block that is given up leaves everything as it was. */
        Network before = network;
        before.cells = malloc(network.size * sizeof *network.cells);
        memcpy(before.cells, network.cells, network.size * sizeof *network.cells);
        wishes.gives_up = 1;
        REQUIRE(elisa_learn_credit_teach(WHOLE(network), &rule, block, way, decays, traces, &judge, inputs, FRAMES * INPUTS, rates, FRAMES * NEURONS, &loss, 1) == 2);
        wishes.gives_up = 0;
        wishes.calls = 0;
        REQUIRE(elisa_learn_credit_teach(WHOLE(network), &rule, block, way, decays, traces, &judge, inputs, FRAMES * INPUTS - 1, rates, FRAMES * NEURONS, &loss, 1) == SHAPE);
        REQUIRE(elisa_learn_credit_teach(WHOLE(network), &rule, block, 4, decays, traces, &judge, inputs, FRAMES * INPUTS, rates, FRAMES * NEURONS, &loss, 1) == SETTING);
        REQUIRE(wishes.calls == 0 && memcmp(before.counts, network.counts, sizeof before.counts) == 0);
        REQUIRE(memcmp(before.cells, network.cells, network.size * sizeof *network.cells) == 0);
        free(before.cells);
        free(network.cells);
    }

    /* By reversal it is what the calls for each part do. */
    Network whole = begun(ROWS, 6), parts = begun(ROWS, 6);
    float signals[FRAMES * OUTPUTS] = {0}, gradients[WEIGHTS] = {0};
    double loss;
    slow.fresh = 1;
    REQUIRE(elisa_learn_credit_teach(WHOLE(whole), &rule, &slow, 0, NULL, 0, &judge, inputs, FRAMES * INPUTS, rates, FRAMES * NEURONS, &loss, 1) == 0);
    REQUIRE(elisa_learn_credit_run(WHOLE(parts), &slow, inputs, FRAMES * INPUTS, NULL, 0, NULL, 0, rates, FRAMES * NEURONS) == 0);
    REQUIRE(judged(&wishes, rates + FRAMES * HIDDEN, signals, FRAMES * OUTPUTS) == loss);
    REQUIRE(elisa_learn_credit_reverse(WHOLE(parts), &slow, inputs, FRAMES * INPUTS, NULL, 0, NULL, 0, rates, FRAMES * NEURONS, signals, FRAMES * OUTPUTS, gradients, WEIGHTS, NULL, 0, NULL, 0) == 0);
    REQUIRE(elisa_learn_credit_step(WHOLE(parts), &rule, gradients, WEIGHTS, ROWS) == 0);
    REQUIRE(memcmp(whole.cells, parts.cells, whole.size * sizeof *whole.cells) == 0);
    free(whole.cells);
    free(parts.cells);
}

static float *lent(int32_t (*lend)(uint64_t, uint64_t *, size_t), uint64_t handle, size_t arrays, int number, uint64_t length) {
    uint64_t found[8];
    REQUIRE(lend(handle, found, 2 * arrays) == 0 && found[2 * number + 1] == length);
    return (float *)(uintptr_t)found[2 * number];
}

/* A trainer and a run that the library owns find what `run` and `reverse` do, and another run may wait beside the first. */
static void owned(void) {
    enum { SETTINGS = 40, UNSEEN = 0, RAN = 1, CREDITED = 2 };
    Network network = begun(ROWS, 3), twin = begun(ROWS, 3);
    uint64_t trainer = 0, run = 0, other = 0;
    float gradients[WEIGHTS] = {0}, signals[FRAMES * OUTPUTS], below[FRAMES * INPUTS], opened[FRAMES * GATES], asked[FRAMES * INPUTS];
    const float decays[2] = {0.5f, 0.5f};
    REQUIRE(elisa_learn_signal_trainer_open(&block, WHOLE(network), decays, 2, NULL, 0, &trainer, 1) == SHAPE && trainer == 0);
    REQUIRE(elisa_learn_signal_trainer_open(&block, WHOLE(network), NULL, 0, NULL, 0, &trainer, 1) == 0);
    REQUIRE(elisa_learn_signal_run_open(trainer, WHOLE(network), 0, ROWS, 0, 0, &run, 1) == SHAPE);
    REQUIRE(elisa_learn_signal_run_open(trainer, WHOLE(network), STEPS, ROWS, FRAMES * GATES, 0, &run, 1) == 0);
    REQUIRE(elisa_learn_signal_run_open(trainer, WHOLE(network), 1, ROWS, 0, 0, &other, 1) == 0 && other != run);
#define SHOWN inputs, FRAMES * INPUTS, spans, STEPS, gates, FRAMES * GATES
    REQUIRE(elisa_learn_signal_trainer_backward(trainer, run, WHOLE(network), SHOWN, wanted, FRAMES * OUTPUTS, ROWS, NULL, 0) == SHAPE);
    REQUIRE(elisa_learn_signal_run_stage(run) == UNSEEN && elisa_learn_signal_trainer_added(trainer) == 0);
    REQUIRE(elisa_learn_signal_trainer_forward(trainer, run, WHOLE(network), SHOWN, 1) == 0);
    REQUIRE(elisa_learn_signal_trainer_forward(trainer, other, WHOLE(network), SHOWN, 1) == SHAPE);
    REQUIRE(elisa_learn_signal_trainer_forward(trainer, other, WHOLE(network), inputs, ROWS * INPUTS, NULL, 0, NULL, 0, 1) == 0);
    REQUIRE(elisa_learn_signal_run_stage(run) == RAN);
    worth(&twin);
    REQUIRE(memcmp(lent(elisa_learn_signal_run_lend, run, 4, 0, FRAMES * NEURONS), rates, sizeof rates) == 0);
    REQUIRE(elisa_learn_signal_trainer_backward(trainer, run, WHOLE(network), SHOWN, wanted, FRAMES * OUTPUTS, 0, NULL, 0) == SETTINGS);
    REQUIRE(elisa_learn_signal_trainer_backward(trainer, run, WHOLE(network), SHOWN, wanted, FRAMES * OUTPUTS, ROWS, asked, FRAMES * INPUTS) == 0);
    memcpy(signals, wanted, sizeof signals);
    REQUIRE(elisa_learn_credit_reverse(WHOLE(twin), &block, SHOWN, rates, FRAMES * NEURONS, signals, FRAMES * OUTPUTS, gradients, WEIGHTS, below,
                                       FRAMES * INPUTS, opened, FRAMES * GATES) == 0);
    REQUIRE(memcmp(lent(elisa_learn_signal_trainer_lend, trainer, 2, 0, WEIGHTS), gradients, sizeof gradients) == 0);
    REQUIRE(memcmp(lent(elisa_learn_signal_run_lend, run, 4, 1, FRAMES * GATES), opened, sizeof opened) == 0);
    REQUIRE(memcmp(asked, below, sizeof below) == 0);
    REQUIRE(elisa_learn_signal_run_stage(run) == CREDITED && elisa_learn_signal_trainer_added(trainer) == 1);

    ElisaLearnCreditRule rule = {.eta = 0.01};
    REQUIRE(elisa_learn_signal_trainer_step(trainer, WHOLE(network), &rule) == 0);
    REQUIRE(elisa_learn_credit_step(WHOLE(twin), &rule, gradients, WEIGHTS, ROWS) == 0);
    REQUIRE(*parameter(&network, 0) == *parameter(&twin, 0) && elisa_learn_signal_trainer_step(trainer, WHOLE(network), &rule) == SHAPE);
    REQUIRE(elisa_learn_signal_trainer_fade(trainer, WHOLE(network), decays, 1) == SETTINGS);
    REQUIRE(elisa_learn_signal_run_close(other) == 0 && elisa_learn_signal_run_close(run) == 0 && elisa_learn_signal_trainer_close(trainer) == 0);

    /* What is missing is filled in with the output before it, and with zero in the first step. */
    const uint32_t partners[INPUTS] = {0, 1};
    float missing[FRAMES * INPUTS];
    for (int place = 0; place < FRAMES * INPUTS; place++) missing[place] = place % INPUTS == 1 ? NAN : inputs[place];
    REQUIRE(elisa_learn_signal_trainer_open(&block, WHOLE(network), NULL, 0, partners, INPUTS, &trainer, 1) == 0);
    REQUIRE(elisa_learn_signal_run_open(trainer, WHOLE(network), STEPS, ROWS, 0, 0, &run, 1) == 0);
    REQUIRE(elisa_learn_signal_trainer_forward(trainer, run, WHOLE(network), missing, FRAMES * INPUTS, NULL, 0, NULL, 0, 1) == 0);
    const float *filled = lent(elisa_learn_signal_run_lend, run, 4, 2, FRAMES * INPUTS);
    const float *answers = lent(elisa_learn_signal_run_lend, run, 4, 0, FRAMES * NEURONS) + FRAMES * HIDDEN;
    REQUIRE(filled[1] == 0 && filled[ROWS * INPUTS + 1] == answers[0] && filled[0] == inputs[0]);
    REQUIRE(elisa_learn_signal_run_close(run) == 0 && elisa_learn_signal_trainer_close(trainer) == 0);
    free(network.cells);
    free(twin.cells);
}

typedef struct {
    Network network;
    uint64_t trainer, runs[2];
} Taught;

/* Rows of two sizes in turn, as a program has them that keeps a run for each. */
static void teaches_once(void *context, int number) {
    Taught *own = context;
    const uint64_t run = own->runs[number % 2], rows = number % 2 ? ROWS : 1;
    const ElisaLearnCreditRule rule = {.eta = 0.001};
    REQUIRE(elisa_learn_signal_trainer_forward(own->trainer, run, WHOLE(own->network), inputs, rows * INPUTS, NULL, 0, NULL, 0, 1) == 0);
    REQUIRE(elisa_learn_signal_trainer_backward(own->trainer, run, WHOLE(own->network), inputs, rows * INPUTS, NULL, 0, NULL, 0, wanted, rows * OUTPUTS,
                                                rows, NULL, 0) == 0);
    REQUIRE(elisa_learn_signal_trainer_step(own->trainer, WHOLE(own->network), &rule) == 0);
}

static void learns_for_long(void) {
    /* Rows on their own, whose membranes settle at once, need not be as many as the network's batch. */
    ElisaLearnCreditBlock settled = {.dt = 1, .tau_m = 1, .tau_r = 1, .steps = 1, .fresh = 1};
    Taught own = {.network = begun(ROWS, 9)};
    REQUIRE(elisa_learn_signal_trainer_open(&settled, WHOLE(own.network), NULL, 0, NULL, 0, &own.trainer, 1) == 0);
    REQUIRE(elisa_learn_signal_run_open(own.trainer, WHOLE(own.network), 1, 1, 0, 0, &own.runs[0], 1) == 0);
    REQUIRE(elisa_learn_signal_run_open(own.trainer, WHOLE(own.network), 1, ROWS, 0, 0, &own.runs[1], 1) == 0);
    REQUIRE(stays_small("rows", teaches_once, &own));
    REQUIRE(elisa_learn_signal_run_close(own.runs[0]) == 0 && elisa_learn_signal_run_close(own.runs[1]) == 0);
    REQUIRE(elisa_learn_signal_trainer_close(own.trainer) == 0);
    free(own.network.cells);
}

int main(int count, char **arguments) {
    REQUIRE(elisa_learn_abi_version() == 1);
    exact();
    owned();
    traced();
    looped();
    practised();
    practised_blocks(0);
    practised_blocks(1);
    taught();
    learns_for_long();
    practised_on_a_device(count == 3 ? arguments[1] : NULL, count == 3 ? arguments[2] : NULL);
    return 0;
}
