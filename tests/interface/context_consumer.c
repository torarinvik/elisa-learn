/* Recognizes which of two contexts holds from what actions lead to, through the headers alone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_predictions.h"

enum { CONTEXTS = 2, FEATURES = 2, CANDIDATES = CONTEXTS + 1, PAIRS = CANDIDATES * (CANDIDATES - 1) / 2, LENGTH = 10 };
enum { SHAPE = 1, NONFINITE = 2, SETTING = 11 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

static const double weights[CONTEXTS] = {3, 1}, variances[CONTEXTS] = {0.02, 0.05}, baseline[FEATURES] = {0, 0};
static const double means[CONTEXTS * FEATURES] = {-1, 0.5, 1, 0.5};

#define FORECASTS means, CONTEXTS *FEATURES, variances, CONTEXTS, baseline, FEATURES

#define NOTHING NULL, 0

static int near(double value, double expected) {
    return fabs(value - expected) < 1e-12;
}

/* A round Gaussian's density, less the constant that all of them share. */
static double density(const double *mean, double variance, const double *actual) {
    const double first = actual[0] - mean[0], second = actual[1] - mean[1];
    return exp(-0.5 * (first * first + second * second) / variance) / variance;
}

static void belief_follows_bayes(void) {
    const double actual[FEATURES] = {0.2, 0.4};
    double belief[LENGTH], chances[CANDIDATES], masses[CANDIDATES], total = 0;
    REQUIRE(elisa_learn_context_length(CONTEXTS) == LENGTH);
    REQUIRE(elisa_learn_context_begin(belief, LENGTH, 0.1, 0.2, 0.04, 4.0, weights, CONTEXTS) == 0);
    REQUIRE(elisa_learn_context_read(belief, LENGTH, chances, CANDIDATES) == 0);
    REQUIRE(near(chances[0], 0.6) && near(chances[1], 0.2) && near(chances[2], 0.2));
    masses[0] = 0.6 * density(means, 0.06, actual);
    masses[1] = 0.2 * density(means + FEATURES, 0.09, actual);
    masses[2] = 0.2 * density(baseline, 4.04, actual);
    for (int candidate = 0; candidate < CANDIDATES; ++candidate)
        total += masses[candidate];
    REQUIRE(elisa_learn_context_observe(belief, LENGTH, FORECASTS, actual, FEATURES) == 0);
    REQUIRE(elisa_learn_context_read(belief, LENGTH, chances, CANDIDATES) == 0);
    for (int candidate = 0; candidate < CANDIDATES; ++candidate)
        REQUIRE(near(chances[candidate], masses[candidate] / total));
    /* A context may have changed before the next outcome comes. */
    REQUIRE(elisa_learn_context_expect(belief, LENGTH, chances, CANDIDATES) == 0);
    REQUIRE(near(chances[0], 0.9 * masses[0] / total + 0.1 * 0.6));
    REQUIRE(elisa_learn_context_restart(belief, LENGTH, weights, CONTEXTS) == 0);
    REQUIRE(elisa_learn_context_read(belief, LENGTH, chances, CANDIDATES) == 0 && near(chances[0], 0.6));
}

static void probes_that_differ_tell_more(void) {
    static const double same[CONTEXTS * FEATURES] = {1, 0.5, 1, 0.5}, equal[CONTEXTS] = {0.02, 0.02};
    double belief[LENGTH], distances[PAIRS], spread, weighed, none;
    REQUIRE(elisa_learn_context_begin(belief, LENGTH, 0, 0.2, 0.04, 4.0, weights, CONTEXTS) == 0);
    REQUIRE(elisa_learn_context_spread(belief, LENGTH, FORECASTS, &spread, 1) == 0 && spread > 0 && spread < 1);
    REQUIRE(elisa_learn_context_distances(belief, LENGTH, FORECASTS, distances, PAIRS) == 0);
    REQUIRE(elisa_learn_context_weigh(belief, LENGTH, distances, PAIRS, &weighed, 1) == 0 && near(spread, weighed));
    REQUIRE(elisa_learn_context_begin(belief, LENGTH, 0, 0, 0.04, 4.0, weights, CONTEXTS) == 0);
    REQUIRE(elisa_learn_context_spread(belief, LENGTH, same, CONTEXTS * FEATURES, equal, CONTEXTS, baseline, FEATURES, &none, 1) == 0);
    REQUIRE(none == 0);
}

/* A belief that the library owns is the same array, and goes on from a file. */
static void belief_is_kept(void) {
    const char *file = "build/library_test/owned_context";
    const double actual[FEATURES] = {0.2, 0.4};
    double belief[LENGTH];
    uint64_t own = 0, other = 0, place[2];
    REQUIRE(elisa_learn_context_begin(belief, LENGTH, 0.1, 0.2, 0.04, 4.0, weights, CONTEXTS) == 0);
    REQUIRE(elisa_learn_owned_context_open(0.1, 0.2, 0.04, -1, weights, CONTEXTS, &own, 1) != 0 && own == 0);
    REQUIRE(elisa_learn_owned_context_open(0.1, 0.2, 0.04, 4.0, weights, CONTEXTS, &own, 1) == 0);
    REQUIRE(elisa_learn_owned_context_lend(own, place, 2) == 0 && place[1] == LENGTH);
    REQUIRE(elisa_learn_context_observe((double *)(uintptr_t)place[0], LENGTH, FORECASTS, actual, FEATURES) == 0);
    REQUIRE(elisa_learn_context_observe(belief, LENGTH, FORECASTS, actual, FEATURES) == 0);
    REQUIRE(elisa_learn_owned_context_save(own, file) == 0 && elisa_learn_owned_context_load(file, &other, 1) == 0);
    REQUIRE(elisa_learn_owned_context_lend(other, place, 2) == 0 && memcmp((const double *)(uintptr_t)place[0], belief, sizeof belief) == 0);
    REQUIRE(elisa_learn_owned_context_close(own) == 0 && elisa_learn_owned_context_close(other) == 0 && elisa_learn_owned_context_lend(0, place, 2) != 0);
}

static void refusals(void) {
    const double nothing[CONTEXTS] = {0, 0}, negative[CONTEXTS] = {1, -1}, endless[FEATURES] = {INFINITY, 0}, far[FEATURES] = {1e200, 0};
    double belief[LENGTH], chances[CANDIDATES], score;
#define BEGIN(change, unknown, noise, given) elisa_learn_context_begin(belief, LENGTH, change, unknown, noise, 4.0, given, CONTEXTS)
    REQUIRE(elisa_learn_context_length(0) == 0);
    REQUIRE(BEGIN(1.5, 0, 1, weights) == SETTING && BEGIN(0, 1, 1, weights) == SETTING && BEGIN(0, 0, 0, weights) == SETTING);
    REQUIRE(BEGIN(0, 0, NAN, weights) == SETTING && BEGIN(0, 0, 1, nothing) == SETTING && BEGIN(0, 0, 1, negative) == SETTING);
    REQUIRE(elisa_learn_context_begin(belief, LENGTH, 0, 0, 1, 4, weights, 1) == SHAPE);
    REQUIRE(BEGIN(0, 0, 1, weights) == 0);
    REQUIRE(elisa_learn_context_observe(belief, LENGTH, FORECASTS, endless, FEATURES) == NONFINITE);
    REQUIRE(elisa_learn_context_observe(belief, LENGTH, FORECASTS, far, FEATURES) == NONFINITE);
    REQUIRE(elisa_learn_context_observe(belief, LENGTH, FORECASTS, baseline, 1) == SHAPE);
    REQUIRE(elisa_learn_context_spread(belief, LENGTH, means, 3, variances, CONTEXTS, baseline, FEATURES, &score, 1) == SHAPE);
    REQUIRE(elisa_learn_context_weigh(belief, LENGTH, means, 3, &score, 1) == SHAPE);
    /* What was refused has not changed the belief. */
    REQUIRE(elisa_learn_context_read(belief, LENGTH, chances, CANDIDATES) == 0 && near(chances[0], 0.75));
}

enum { ACTIONS = 2, HIDDEN = 3, COUNTS = 32, VALUES = 256, STEPS = 3 };

/* Two contexts that have learned opposite outcomes of the first action, which the corrections themselves tell of. */
static void corrections_say_what_to_expect(void) {
    static const double hidden[STEPS * HIDDEN] = {0}, rates[STEPS * ACTIONS] = {0}, one[1] = {0};
    static const double came[STEPS] = {0.8, 0.1, 0.9}, even[CONTEXTS] = {1, 1};
    static const uint64_t taken[STEPS] = {0, 1, 0}, both[ACTIONS] = {0, 1}, wrong[1] = {ACTIONS}, beyond[2] = {0, ACTIONS};
    static const double halves[STEPS] = {0.75, 0.125, 0.5};
    static const float narrow[STEPS * HIDDEN] = {0}, narrow_halves[STEPS] = {0.75f, 0.125f, 0.5f};
    static uint64_t counts[CONTEXTS][COUNTS];
    static double values[CONTEXTS][VALUES];
    ElisaLearnCorrection corrections[CONTEXTS];
    double belief[LENGTH], single[LENGTH], chances[STEPS * CANDIDATES], step_chances[2 * CANDIDATES], kept[ACTIONS * PAIRS], fresh[ACTIONS], again[ACTIONS];
    for (int context = 0; context < CONTEXTS; ++context) {
        const double outcome = context ? 1 : -1;
        const uint64_t length = elisa_learn_correction_counts(0, ACTIONS, ACTIONS);
        uint64_t size;
        REQUIRE(length > 0 && length <= COUNTS);
        REQUIRE(elisa_learn_correction_describe(counts[context], length, HIDDEN, NULL, 0, 0, ACTIONS, 1, ACTIONS) == 0);
        size = elisa_learn_correction_values(counts[context], length);
        REQUIRE(size > 0 && size <= VALUES);
        corrections[context] = (ElisaLearnCorrection){(void *)counts[context], length, values[context], size};
        REQUIRE(elisa_learn_correction_begin(counts[context], length, values[context], size, 0.01, 0.04, NULL, 0) == 0);
        REQUIRE(elisa_learn_correction_update_wide(counts[context], length, values[context], size, hidden, HIDDEN, rates, ACTIONS, 0, &outcome, 1) == 0);
        REQUIRE(elisa_learn_correction_update_wide(counts[context], length, values[context], size, hidden, HIDDEN, rates, ACTIONS, 1, one, 1) == 0);
    }
#define CORRECTIONS corrections, CONTEXTS
    REQUIRE(elisa_learn_context_begin(belief, LENGTH, 0.05, 0.1, 0.04, 4.0, even, CONTEXTS) == 0);
    REQUIRE(elisa_learn_context_begin(single, LENGTH, 0.05, 0.1, 0.04, 4.0, even, CONTEXTS) == 0);
    REQUIRE(elisa_learn_context_pairs(belief, LENGTH) == PAIRS);
    REQUIRE(elisa_learn_context_follow(belief, LENGTH, CORRECTIONS, NOTHING, hidden, STEPS * HIDDEN, NOTHING, rates, STEPS * ACTIONS, taken, STEPS, NOTHING, came, STEPS,
                                       chances, STEPS * CANDIDATES) == 0);
    for (int step = 0; step < STEPS; ++step) {
        REQUIRE(elisa_learn_context_follow(single, LENGTH, CORRECTIONS, NOTHING, hidden, HIDDEN, NOTHING, rates, ACTIONS, taken + step, 1, NOTHING, came + step, 1,
                                           step_chances, CANDIDATES) == 0);
        for (int candidate = 0; candidate < CANDIDATES; ++candidate)
            REQUIRE(step_chances[candidate] == chances[step * CANDIDATES + candidate]);
    }
    REQUIRE(step_chances[1] > 0.95);

    /* Single precision holds the same rows, and a step without such an action takes none of the others in. */
    REQUIRE(elisa_learn_context_restart(single, LENGTH, even, CONTEXTS) == 0 && elisa_learn_context_restart(belief, LENGTH, even, CONTEXTS) == 0);
    REQUIRE(elisa_learn_context_follow(belief, LENGTH, CORRECTIONS, NOTHING, hidden, 2 * HIDDEN, NOTHING, rates, 2 * ACTIONS, beyond, 2, NOTHING, came,
                                       2, step_chances, 2 * CANDIDATES) == SETTING);
    REQUIRE(memcmp(belief, single, sizeof belief) == 0);
    REQUIRE(elisa_learn_context_follow(belief, LENGTH, CORRECTIONS, NOTHING, hidden, STEPS * HIDDEN, NOTHING, rates, STEPS * ACTIONS, taken, STEPS,
                                       NOTHING, halves, STEPS, chances, STEPS * CANDIDATES) == 0);
    REQUIRE(elisa_learn_context_follow(single, LENGTH, CORRECTIONS, narrow, STEPS * HIDDEN, NOTHING, narrow, STEPS * ACTIONS, NOTHING, taken, STEPS,
                                       narrow_halves, STEPS, NOTHING, chances, STEPS * CANDIDATES) == 0);
    REQUIRE(memcmp(belief, single, sizeof belief) == 0);
    REQUIRE(elisa_learn_context_follow(single, LENGTH, CORRECTIONS, narrow, HIDDEN, hidden, HIDDEN, narrow, ACTIONS, NOTHING, taken, 1, narrow_halves, 1,
                                       NOTHING, chances, CANDIDATES) == SHAPE);

    /* Only the first action tells the contexts apart, and what is kept answers as well as new forecasts. */
    REQUIRE(elisa_learn_context_restart(belief, LENGTH, even, CONTEXTS) == 0);
    for (int place = 0; place < ACTIONS * PAIRS; ++place) kept[place] = NAN;
    REQUIRE(elisa_learn_context_probe(belief, LENGTH, CORRECTIONS, NOTHING, hidden, HIDDEN, both, ACTIONS, NOTHING, fresh, ACTIONS) == 0);
    for (int round = 0; round < 2; ++round) {
        REQUIRE(elisa_learn_context_probe(belief, LENGTH, CORRECTIONS, NOTHING, hidden, HIDDEN, both, ACTIONS, kept, ACTIONS * PAIRS, again, ACTIONS) == 0);
        REQUIRE(fresh[0] > fresh[1] && near(again[0], fresh[0]) && near(again[1], fresh[1]) && !isnan(kept[0]));
    }
    REQUIRE(elisa_learn_context_probe(belief, LENGTH, CORRECTIONS, NOTHING, hidden, HIDDEN, wrong, 1, NOTHING, fresh, 1) == SETTING);
    REQUIRE(elisa_learn_context_probe(belief, LENGTH, corrections, 1, NOTHING, hidden, HIDDEN, both, ACTIONS, NOTHING, fresh, ACTIONS) == SHAPE);
    REQUIRE(elisa_learn_context_follow(belief, LENGTH, CORRECTIONS, NOTHING, hidden, HIDDEN, NOTHING, rates, ACTIONS, taken, 1, NOTHING, came, 2, chances, CANDIDATES) == SHAPE);
}

int main(void) {
    belief_follows_bayes();
    corrections_say_what_to_expect();
    belief_is_kept();
    probes_that_differ_tell_more();
    refusals();
    puts("contexts: success");
    return 0;
}
