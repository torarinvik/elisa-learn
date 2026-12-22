/* Recognizes which of two contexts holds from what actions lead to, through the headers alone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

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

int main(void) {
    belief_follows_bayes();
    probes_that_differ_tell_more();
    refusals();
    puts("contexts: success");
    return 0;
}
