/* Corrects a successor predictor from what actions really lead to, through the headers alone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_predictions.h"

enum { HIDDEN = 3, READ = 2, ACTIONS = 4, FEATURES = 2, COEFFICIENTS = 2, STEPS = 200 };
enum { SHAPE = 1, NONFINITE = 2, FORMAT = 7, SETTING = 11, FULL = 23, NO_ACTION = 24 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

typedef struct {
    uint64_t *counts;
    double *values;
    size_t length, size;
} Correction;

/* What the library's functions take for a correction. */
#define WHOLE(correction) (correction).counts, (correction).length, (correction).values, (correction).size

static const uint64_t every_action[ACTIONS] = {0, 1, 2, 3};
static const double slopes[COEFFICIENTS * ACTIONS] = {1, -1, 1, 0, 1, 1, 1, 2};

static Correction lent(size_t length, size_t size) {
    Correction correction = {calloc(length, sizeof(uint64_t)), calloc(size, sizeof(double)), length, size};
    REQUIRE(correction.counts != NULL && correction.values != NULL);
    return correction;
}

static Correction begun(uint64_t coefficients, uint64_t room) {
    const uint64_t selected[READ] = {2, 0};
    Correction correction = lent((size_t)elisa_learn_correction_counts(READ, coefficients ? 1 : ACTIONS, room), 1);
    REQUIRE(elisa_learn_correction_describe(correction.counts, correction.length, HIDDEN, selected, READ, coefficients, ACTIONS,
                                            FEATURES, room) == 0);
    correction.size = (size_t)elisa_learn_correction_values(correction.counts, correction.length);
    free(correction.values);
    correction.values = calloc(correction.size, sizeof *correction.values);
    REQUIRE(correction.values != NULL);
    REQUIRE(elisa_learn_correction_begin(WHOLE(correction), 1.0, 0.01, coefficients ? slopes : NULL,
                                         coefficients * ACTIONS) == 0);
    return correction;
}

static void ended(Correction correction) {
    free(correction.counts);
    free(correction.values);
}

/* What the world does: a line in one of the hidden rates and in the action's slope. */
static void consequence(const float *hidden, uint64_t action, double *features) {
    const double slope = slopes[COEFFICIENTS * action + 1];
    features[0] = 0.5 * hidden[2] - slope;
    features[1] = 0.25 + slope * hidden[0];
}

static void observed(int step, float *hidden) {
    for (int index = 0; index < HIDDEN; ++index)
        hidden[index] = (float)sin(1.7 * step + 2.3 * index);
}

/* The mean squared miss over every action, and the first action's variance. */
static double missed(Correction correction, const float *rates, size_t rate_count, double *variance) {
    float hidden[HIDDEN];
    double means[ACTIONS * FEATURES], variances[ACTIONS], wanted[FEATURES], total = 0;
    observed(1000, hidden);
    REQUIRE(elisa_learn_correction_predict(WHOLE(correction), hidden, HIDDEN, rates, rate_count, every_action, ACTIONS, means,
                                           ACTIONS * FEATURES, variances, ACTIONS) == 0);
    for (size_t action = 0; action < ACTIONS; ++action) {
        consequence(hidden, action, wanted);
        for (size_t feature = 0; feature < FEATURES; ++feature)
            total += pow(means[action * FEATURES + feature] - wanted[feature], 2);
    }
    *variance = variances[0];
    return total / (ACTIONS * FEATURES);
}

/* Learns, growing where an action needs a head there is no room for. */
static Correction taught(Correction correction, uint64_t coefficients, const float *rates, size_t rate_count, int first,
                         int last) {
    for (int step = first; step < last; ++step) {
        const uint64_t action = (uint64_t)step % ACTIONS;
        float hidden[HIDDEN];
        double features[FEATURES];
        observed(step, hidden);
        consequence(hidden, action, features);
        int32_t status = elisa_learn_correction_update(WHOLE(correction), hidden, HIDDEN, rates, rate_count, action, features,
                                                       FEATURES);
        if (status == FULL) {
            Correction larger = begun(coefficients, 2 * correction.counts[5]);
            REQUIRE(elisa_learn_correction_move(WHOLE(correction), WHOLE(larger)) == 0);
            ended(correction);
            correction = larger;
            status = elisa_learn_correction_update(WHOLE(correction), hidden, HIDDEN, rates, rate_count, action, features, FEATURES);
        }
        REQUIRE(status == 0);
    }
    return correction;
}

static void refusals(Correction correction, uint64_t coefficients, const float *rates, size_t rate_count) {
    const float hidden[HIDDEN] = {0};
    const uint64_t selected[READ] = {1, 1};
    const double infinite[FEATURES] = {INFINITY, 0}, plain[FEATURES] = {0};
    double *before = malloc(correction.size * sizeof *before);
    REQUIRE(before != NULL);
    memcpy(before, correction.values, correction.size * sizeof *before);
    REQUIRE(elisa_learn_correction_update(WHOLE(correction), hidden, HIDDEN, rates, rate_count, ACTIONS, plain, FEATURES) ==
            NO_ACTION);
    REQUIRE(elisa_learn_correction_update(WHOLE(correction), hidden, HIDDEN, rates, rate_count, 0, infinite, FEATURES) ==
            NONFINITE);
    REQUIRE(elisa_learn_correction_update(WHOLE(correction), hidden, HIDDEN - 1, rates, rate_count, 0, plain, FEATURES) == SHAPE);
    REQUIRE(elisa_learn_correction_restore(WHOLE(correction), 0, NULL, 0, NULL, 0) == SETTING);
    REQUIRE(memcmp(before, correction.values, correction.size * sizeof *before) == 0);
    free(before);
    REQUIRE(elisa_learn_correction_counts(READ, ACTIONS, ACTIONS + 1) == 0);
    REQUIRE(elisa_learn_correction_counts(READ, UINT64_MAX, 1) == 0);
    Correction other = lent(correction.length, 1);
    REQUIRE(elisa_learn_correction_describe(other.counts, other.length, HIDDEN, selected, READ, coefficients, ACTIONS, FEATURES,
                                            correction.counts[5]) == SETTING);
    ended(other);
}

/* The same correction with room for all of these actions. */
static Correction grown(Correction correction, const uint64_t *actions, size_t count) {
    uint64_t lengths[2];
    REQUIRE(elisa_learn_correction_grown(correction.counts, correction.length, actions, count, lengths, 2) == 0);
    if (lengths[0] == correction.length) return correction;
    Correction larger = lent((size_t)lengths[0], (size_t)lengths[1]);
    REQUIRE(elisa_learn_correction_grow(WHOLE(correction), larger.counts, larger.length - 1, larger.values, larger.size) == SHAPE);
    REQUIRE(elisa_learn_correction_grow(WHOLE(correction), WHOLE(larger)) == 0);
    REQUIRE(elisa_learn_correction_alike(WHOLE(correction), WHOLE(larger)) == 0);
    ended(correction);
    return larger;
}

/* A stretch learned in one call, but for growing, is what its steps teach one by one, and all heads travel at once. */
static void followed(uint64_t coefficients, const float *rates, size_t rate_count) {
    enum { STRETCH = 40 };
    double hidden[STRETCH * HIDDEN], wide_rates[STRETCH * FEATURES * COEFFICIENTS * ACTIONS], features[STRETCH * FEATURES];
    float narrow[STRETCH * HIDDEN];
    uint64_t actions[STRETCH], owners[ACTIONS], taken = 0;
    REQUIRE(rate_count <= FEATURES * COEFFICIENTS * ACTIONS);
    for (int step = 0; step < STRETCH; ++step) {
        float row[HIDDEN];
        observed(step, row);
        actions[step] = (uint64_t)step % ACTIONS;
        consequence(row, actions[step], features + step * FEATURES);
        for (size_t index = 0; index < HIDDEN; ++index)
            hidden[step * HIDDEN + index] = narrow[step * HIDDEN + index] = row[index];
        for (size_t index = 0; index < rate_count; ++index)
            wide_rates[step * rate_count + index] = rates[index];
    }
    Correction stepped = taught(begun(coefficients, 1), coefficients, rates, rate_count, 0, STRETCH), whole = begun(coefficients, 1);
    for (size_t done = 0; done < STRETCH; done += taken) {
        const size_t left = STRETCH - done;
        const int32_t status = elisa_learn_correction_follow(WHOLE(whole), done ? NULL : narrow, done ? 0 : left * HIDDEN,
                                                             done ? hidden + done * HIDDEN : NULL, done ? left * HIDDEN : 0, NULL, 0,
                                                             wide_rates + done * rate_count, left * rate_count, actions + done, left,
                                                             NULL, 0, features + done * FEATURES, left * FEATURES, &taken, 1);
        REQUIRE(status == (done + taken < STRETCH ? FULL : 0));
        if (status == FULL)
            whole = grown(whole, actions + done + taken, 1);
    }
    REQUIRE(whole.length == stepped.length && memcmp(whole.counts, stepped.counts, whole.length * sizeof(uint64_t)) == 0);
    uint64_t rows[2];
    REQUIRE(elisa_learn_correction_rows(whole.counts, whole.length, rows, 2) == 0);
    const size_t heads = (size_t)whole.counts[6], factor = heads * (size_t)rows[0], block = heads * (size_t)rows[1];
    double *factors = calloc(2 * factor, sizeof *factors), *targets = calloc(2 * block, sizeof *targets);
    REQUIRE(factors != NULL && targets != NULL);
    REQUIRE(elisa_learn_correction_shown(WHOLE(whole), owners, heads, factors, factor, targets, block) == 0);
    REQUIRE(elisa_learn_correction_shown(WHOLE(stepped), owners, heads, factors + factor, factor, targets + block, block) == 0);
    REQUIRE(memcmp(factors, factors + factor, factor * sizeof *factors) == 0);
    REQUIRE(memcmp(targets, targets + block, block * sizeof *targets) == 0);
    Correction copy = begun(coefficients, coefficients ? 1 : ACTIONS);
    REQUIRE(elisa_learn_correction_filled(WHOLE(copy), owners, heads, factors, factor - 1, targets, block) == SHAPE);
    REQUIRE(elisa_learn_correction_filled(WHOLE(copy), owners, heads, factors, factor, targets, block) == 0);
    REQUIRE(elisa_learn_correction_shown(WHOLE(copy), owners, heads, factors + factor, factor, targets + block, block) == 0);
    REQUIRE(memcmp(factors, factors + factor, factor * sizeof *factors) == 0);
    REQUIRE(memcmp(targets, targets + block, block * sizeof *targets) == 0);
    /* One that the library owns goes on from the same heads, makes room by itself, and takes over what another has learned. */
    {
        const uint64_t selected[READ] = {2, 0};
        const double *catalog = coefficients ? slopes : NULL;
        uint64_t own = 0, other = 0, stranger = 0, place[4];
        REQUIRE(elisa_learn_owned_correction_open(HIDDEN, selected, READ, ACTIONS, FEATURES, catalog, coefficients * ACTIONS, 0, 0.01, &own, 1) == SETTING);
        REQUIRE(elisa_learn_owned_correction_open(HIDDEN, selected, READ, ACTIONS, FEATURES, catalog, coefficients * ACTIONS, 1, 0.01, &own, 1) == 0);
        REQUIRE(elisa_learn_owned_correction_open(HIDDEN, selected, READ, ACTIONS, FEATURES, catalog, coefficients * ACTIONS, 2, 0.01, &stranger, 1) == 0);
        REQUIRE(elisa_learn_owned_correction_copy(own, &other, 1) == 0);
        REQUIRE(elisa_learn_owned_correction_fill(own, owners, heads, factors, factor, targets, block) == 0);
        REQUIRE(elisa_learn_owned_correction_take_over(other, own) == 0 && elisa_learn_owned_correction_take_over(stranger, own) == SETTING);
        REQUIRE(elisa_learn_owned_correction_lend(other, place, 4) == 0);
        Correction seen = {(uint64_t *)(uintptr_t)place[0], (double *)(uintptr_t)place[2], (size_t)place[1], (size_t)place[3]};
        REQUIRE(elisa_learn_correction_shown(WHOLE(seen), owners, heads, factors + factor, factor, targets + block, block) == 0);
        REQUIRE(memcmp(factors, factors + factor, factor * sizeof *factors) == 0 && memcmp(targets, targets + block, block * sizeof *targets) == 0);
        REQUIRE(elisa_learn_owned_correction_make_room(stranger, every_action, ACTIONS) == 0 && elisa_learn_owned_correction_lend(stranger, place, 4) == 0);
        REQUIRE(((uint64_t *)(uintptr_t)place[0])[5] == (coefficients ? 1 : ACTIONS));
        REQUIRE(elisa_learn_owned_correction_lend(0, place, 4) == SHAPE && elisa_learn_owned_correction_close(stranger) == 0);
        REQUIRE(elisa_learn_owned_correction_save(own, "build/library_test/owned_correction") == 0);
        REQUIRE(elisa_learn_owned_correction_load("build/library_test/owned_correction", &stranger, 1) == 0 && elisa_learn_owned_correction_take_over(stranger, other) == 0);
        REQUIRE(elisa_learn_owned_correction_close(own) == 0 && elisa_learn_owned_correction_close(other) == 0 && elisa_learn_owned_correction_close(stranger) == 0);
    }
    copy.values[1] = 0.5;
    REQUIRE(elisa_learn_correction_alike(WHOLE(copy), WHOLE(whole)) == SETTING);
    free(factors);
    free(targets);
    ended(copy);
    ended(whole);
    ended(stepped);
}

/* Moves what every action has learned into a new correction, part by part. */
static void restored(Correction correction, uint64_t coefficients) {
    Correction copy = begun(coefficients, coefficients ? 1 : ACTIONS);
    for (uint64_t owner = 0; owner < (coefficients ? 1 : ACTIONS); ++owner) {
        uint64_t mine[4], theirs[4];
        REQUIRE(elisa_learn_correction_place(correction.counts, correction.length, owner, mine, 4) == 0 && mine[1] > 0);
        REQUIRE(elisa_learn_correction_restore(WHOLE(copy), owner, correction.values + mine[0], mine[1],
                                               correction.values + mine[2], mine[3]) == 0);
        REQUIRE(elisa_learn_correction_place(copy.counts, copy.length, owner, theirs, 4) == 0);
        REQUIRE(memcmp(correction.values + mine[0], copy.values + theirs[0], mine[1] * sizeof(double)) == 0);
        REQUIRE(memcmp(correction.values + mine[2], copy.values + theirs[2], mine[3] * sizeof(double)) == 0);
    }
    ended(copy);
}

static void corrected(uint64_t coefficients, const char *path) {
    /* The predictor's own forecast is nothing, for every action or for every coefficient. */
    const float rates[ACTIONS * FEATURES] = {0};
    const size_t rate_count = (coefficients ? coefficients : ACTIONS) * FEATURES;
    double unsure, sure, variance;
    Correction correction = begun(coefficients, 1);
    const double before = missed(correction, rates, rate_count, &unsure);
    correction = taught(correction, coefficients, rates, rate_count, 0, STEPS / 2);
    REQUIRE(elisa_learn_correction_save(WHOLE(correction), path) == 0);
    correction = taught(correction, coefficients, rates, rate_count, STEPS / 2, STEPS);
    REQUIRE(missed(correction, rates, rate_count, &sure) < 1e-4 * before && sure < 0.01 * unsure);
    REQUIRE(correction.counts[7] == STEPS);

    uint64_t lengths[2];
    REQUIRE(elisa_learn_correction_saved(path, lengths, 2) == 0);
    Correction resumed = lent(lengths[0], lengths[1]);
    REQUIRE(elisa_learn_correction_load(WHOLE(resumed), path) == 0);
    resumed = taught(resumed, coefficients, rates, rate_count, STEPS / 2, STEPS);
    REQUIRE(missed(resumed, rates, rate_count, &variance) == missed(correction, rates, rate_count, &sure) && variance == sure);
    REQUIRE(resumed.length == correction.length &&
            memcmp(resumed.counts, correction.counts, resumed.length * sizeof(uint64_t)) == 0);

    refusals(correction, coefficients, rates, rate_count);
    followed(coefficients, rates, rate_count);
    restored(correction, coefficients);
    ended(resumed);
    ended(correction);
}

static void damaged(const char *path) {
    uint64_t lengths[2];
    FILE *file = fopen(path, "r+b");
    REQUIRE(file != NULL && fseek(file, 40, SEEK_SET) == 0 && fputc(0x55, file) == 0x55 && fclose(file) == 0);
    REQUIRE(elisa_learn_correction_saved(path, lengths, 2) == FORMAT);
}

int main(int count, char **arguments) {
    REQUIRE(count == 2 && elisa_learn_abi_version() == 1);
    corrected(0, arguments[1]);
    corrected(COEFFICIENTS, arguments[1]);
    damaged(arguments[1]);
    puts("corrections: success");
    return 0;
}
