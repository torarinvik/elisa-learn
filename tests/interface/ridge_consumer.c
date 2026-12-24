/* Trains, stops, resumes and uses a ridge learner through elisa_learn.h alone.
 * ridge_direct.elisa does the same steps, and test_library.py compares the files. */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"

enum { WIDTH = 24, OUTPUTS = 3, FIRST = 300, ROWS = 633, COUNTS = 5, THREADS = 4 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

static double features[ROWS * WIDTH], responses[ROWS * OUTPUTS];

typedef struct {
    uint64_t counts[COUNTS];
    double *cells;
    size_t size;
} Learner;

static Learner fresh(void) {
    Learner learner = {{0}, NULL, (size_t)elisa_learn_ridge_cells(WIDTH, OUTPUTS)};
    REQUIRE(learner.size == WIDTH * (WIDTH + 1) / 2 + 2 * WIDTH * OUTPUTS);
    learner.cells = malloc(learner.size * sizeof(double));
    REQUIRE(learner.cells != NULL);
    REQUIRE(elisa_learn_ridge_begin(learner.counts, COUNTS, learner.cells, learner.size, WIDTH, OUTPUTS, 0.5) == 0);
    return learner;
}

static int32_t taught(Learner *learner, int first, int last, uint32_t *cancelled) {
    return elisa_learn_ridge_observe(learner->counts, COUNTS, learner->cells, learner->size,
                                     features + first * WIDTH, (size_t)(last - first) * WIDTH,
                                     responses + first * OUTPUTS, (size_t)(last - first) * OUTPUTS, cancelled);
}

static void refusals(Learner *learner) {
    double *before = malloc(learner->size * sizeof(double));
    uint64_t counts[COUNTS];
    double error = 0, bad[WIDTH] = {NAN}, answer[OUTPUTS] = {0};
    uint32_t stop = 1;
    REQUIRE(before != NULL);
    memcpy(before, learner->cells, learner->size * sizeof(double));
    memcpy(counts, learner->counts, sizeof counts);
    REQUIRE(taught(learner, 0, ROWS, &stop) == 5);
    REQUIRE(elisa_learn_ridge_evaluate(learner->counts, COUNTS, learner->cells, learner->size, features, ROWS * WIDTH,
                                       responses, ROWS * OUTPUTS, &error, 1) == 4);
    REQUIRE(elisa_learn_ridge_observe(learner->counts, COUNTS, learner->cells, learner->size, bad, WIDTH, answer,
                                      OUTPUTS, NULL) == 2);
    REQUIRE(elisa_learn_ridge_observe(learner->counts, COUNTS, learner->cells, learner->size, features, WIDTH - 1,
                                      answer, OUTPUTS, NULL) == 1);
    REQUIRE(elisa_learn_ridge_solve(learner->counts, COUNTS, learner->cells, learner->size - 1) == 1);
    REQUIRE(elisa_learn_ridge_solve(NULL, 0, NULL, 0) == 1);
    REQUIRE(elisa_learn_ridge_load(learner->counts, COUNTS, learner->cells, learner->size, "/nonexistent/none") == 6);
    REQUIRE(elisa_learn_ridge_save(learner->counts, COUNTS, learner->cells, learner->size, "/nonexistent/none") == 6);
    REQUIRE(elisa_learn_ridge_cells(0, 1) == 0 && elisa_learn_ridge_cells(UINT64_MAX, UINT64_MAX) == 0);
    REQUIRE(memcmp(before, learner->cells, learner->size * sizeof(double)) == 0);
    REQUIRE(memcmp(counts, learner->counts, sizeof counts) == 0);
    REQUIRE(strcmp(elisa_learn_status_text(5), "cancelled") == 0);
    free(before);
}

/* A learner that keeps what rounding takes needs more cells, and is not merged with one that drops it. */
static void kinds(void) {
    Learner dropping = fresh(), keeping = {{0}, NULL, (size_t)elisa_learn_ridge_rounded_cells(WIDTH, OUTPUTS, 1)};
    uint32_t kind = 9;
    REQUIRE(elisa_learn_ridge_rounded_cells(WIDTH, OUTPUTS, 0) == dropping.size);
    REQUIRE(elisa_learn_ridge_rounded_cells(WIDTH, OUTPUTS, 2) == 0);
    REQUIRE(keeping.size == dropping.size + WIDTH * (WIDTH + 1) / 2 + WIDTH * OUTPUTS);
    keeping.cells = malloc(keeping.size * sizeof(double));
    REQUIRE(keeping.cells != NULL);
    REQUIRE(elisa_learn_ridge_begin_rounded(keeping.counts, COUNTS, keeping.cells, keeping.size, WIDTH, OUTPUTS, 0.5, 2) == 1);
    REQUIRE(elisa_learn_ridge_begin_rounded(keeping.counts, COUNTS, keeping.cells, keeping.size, WIDTH, OUTPUTS, 0.5, 0) == 1);
    REQUIRE(elisa_learn_ridge_begin_rounded(keeping.counts, COUNTS, keeping.cells, keeping.size, WIDTH, OUTPUTS, 0.5, 1) == 0);
    REQUIRE(elisa_learn_ridge_rounding(keeping.counts, COUNTS, keeping.cells, keeping.size, &kind, 1) == 0 && kind == 1);
    REQUIRE(elisa_learn_ridge_rounding(dropping.counts, COUNTS, dropping.cells, dropping.size, &kind, 1) == 0 && kind == 0);
    REQUIRE(taught(&keeping, 0, ROWS, NULL) == 0);
    REQUIRE(elisa_learn_ridge_merge(keeping.counts, COUNTS, keeping.cells, keeping.size, dropping.counts, COUNTS,
                                    dropping.cells, dropping.size) == 44);
    free(keeping.cells);
    free(dropping.cells);
}

/* Each thread trains a learner of its own. */
static void *independent(void *result) {
    Learner learner = fresh();
    REQUIRE(taught(&learner, 0, ROWS, NULL) == 0);
    memcpy(result, learner.cells, WIDTH * sizeof(double));
    free(learner.cells);
    return NULL;
}

int main(int count, char **values) {
    pthread_t threads[THREADS];
    double rows[THREADS][WIDTH], error = 0;
    uint64_t needed = 0;
    REQUIRE(count == 3 && elisa_learn_abi_version() == 1);
    for (size_t index = 0; index < ROWS * WIDTH; index++)
        features[index] = (double)((index * index * 7 + index * 3) % 1009) / 512.0 - 1.0;
    for (size_t index = 0; index < ROWS * OUTPUTS; index++) responses[index] = (double)((index * 37) % 101) / 64.0 - 1.0;

    Learner first = fresh();
    REQUIRE(taught(&first, 0, FIRST, NULL) == 0);
    REQUIRE(elisa_learn_ridge_save(first.counts, COUNTS, first.cells, first.size, values[1]) == 0);
    free(first.cells);

    Learner learner = fresh();
    REQUIRE(elisa_learn_ridge_saved_cells(values[1], &needed, 1) == 0 && needed == learner.size);
    REQUIRE(elisa_learn_ridge_load(learner.counts, COUNTS, learner.cells, learner.size, values[1]) == 0);
    refusals(&learner);
    kinds();
    REQUIRE(taught(&learner, FIRST, ROWS, NULL) == 0);
    REQUIRE(learner.counts[2] == ROWS);
    REQUIRE(elisa_learn_ridge_solve(learner.counts, COUNTS, learner.cells, learner.size) == 0);
    REQUIRE(elisa_learn_ridge_evaluate(learner.counts, COUNTS, learner.cells, learner.size, features, ROWS * WIDTH,
                                       responses, ROWS * OUTPUTS, &error, 1) == 0);
    REQUIRE(error > 0 && error < 1);
    REQUIRE(elisa_learn_ridge_save(learner.counts, COUNTS, learner.cells, learner.size, values[2]) == 0);

    for (int index = 0; index < THREADS; index++) REQUIRE(pthread_create(&threads[index], NULL, independent, rows[index]) == 0);
    for (int index = 0; index < THREADS; index++) {
        REQUIRE(pthread_join(threads[index], NULL) == 0);
        REQUIRE(memcmp(rows[index], learner.cells, WIDTH * sizeof(double)) == 0);
    }
    free(learner.cells);
    return 0;
}
