/* Follows hidden states, spots a change and fits a line, through the generated headers alone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_estimation.h"

/* Where a track counts its steps, and where its belief begins. */
enum { TAKEN = 2, BELIEF = 3 };
#define SAVED "build/estimate.checkpoint"
enum { STEPS = 200, SHAPE = 1, STORAGE = 6, FORMAT = 7, FULL = 23, UNEXPECTED = 30, SETTING = 41, UNSOLVED = 42, IMPOSSIBLE = 43 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)
#define NEAR(left, right) (fabs((left) - (right)) < 1e-9)

/* An even draw from -1 up to 1. */
static double noise(uint32_t *state) {
    *state = *state * 1664525u + 1013904223u;
    return *state / 2147483648.0 - 1.0;
}

static void situations(void) {
    double belief[] = {0.5, 0.5}, transition[] = {0.9, 0.1, 0.2, 0.8}, chances[] = {0.8, 0.2, 0.3, 0.7}, score;
    REQUIRE(elisa_learn_situation_observe(belief, 2, chances, 4, 2, 0, &score, 1) == 0);
    REQUIRE(NEAR(score, log(0.55)) && NEAR(belief[0], 0.4 / 0.55));
    REQUIRE(elisa_learn_situation_advance(belief, 2, transition, 4, 1) == 0);
    REQUIRE(NEAR(belief[0], (0.4 * 0.9 + 0.15 * 0.2) / 0.55) && elisa_learn_situation_entropy(belief, 2) > 0);
    double kept[] = {belief[0], belief[1]}, never[] = {0, 0};
    REQUIRE(elisa_learn_situation_weigh(belief, 2, never, 2, &score, 1) == IMPOSSIBLE);
    REQUIRE(elisa_learn_situation_observe(belief, 2, chances, 4, 2, 2, &score, 1) == SHAPE);
    REQUIRE(memcmp(belief, kept, sizeof kept) == 0);

    /* The last smoothed row is what filtering finds; a step without an observation is code 0. */
    double start[] = {0.5, 0.5}, rows[6];
    uint32_t seen[] = {1, 0, 2}, bad[] = {3, 0, 0};
    REQUIRE(elisa_learn_situation_smooth(start, 2, transition, 4, chances, 4, seen, 3, rows, 6) == 0);
    double now[] = {0.5, 0.5};
    REQUIRE(elisa_learn_situation_observe(now, 2, chances, 4, 2, 0, &score, 1) == 0);
    REQUIRE(elisa_learn_situation_advance(now, 2, transition, 4, 2) == 0);
    REQUIRE(elisa_learn_situation_observe(now, 2, chances, 4, 2, 1, &score, 1) == 0);
    REQUIRE(NEAR(rows[4], now[0]) && NEAR(rows[0] + rows[1], 1));
    REQUIRE(elisa_learn_situation_smooth(start, 2, transition, 4, chances, 4, bad, 3, rows, 6) == SHAPE);

    /* The second step swaps the situations and is seen through a table with three outcomes. */
    double moves[] = {0.9, 0.1, 0.2, 0.8, 0, 1, 1, 0}, tables[] = {0.8, 0.2, 0.3, 0.7, 0.5, 0.4, 0.1, 0.1, 0.2, 0.7};
    double last[] = {0.5, 0.5}, stepped[] = {0.5, 0.5}, both[6];
    uint64_t outcomes[] = {2, 3};
    uint32_t taken[] = {0, 1, 0}, through[] = {0, 1, 0}, found[] = {1, 3, 0}, far[] = {1, 4, 0};
    REQUIRE(elisa_learn_situations_smooth(last, 2, moves, 8, tables, 10, outcomes, 2, taken, 3, through, 3, found, 3, both, 6) == 0);
    REQUIRE(elisa_learn_situation_observe(stepped, 2, tables, 4, 2, 0, &score, 1) == 0);
    REQUIRE(elisa_learn_situation_advance(stepped, 2, moves + 4, 4, 1) == 0);
    REQUIRE(elisa_learn_situation_observe(stepped, 2, tables + 4, 6, 3, 2, &score, 1) == 0);
    REQUIRE(NEAR(both[2], stepped[0]) && NEAR(both[0], stepped[1]));
    REQUIRE(elisa_learn_situation_advance(stepped, 2, moves, 4, 1) == 0);
    REQUIRE(NEAR(last[0], stepped[0]) && NEAR(last[0], both[4]));
    uint64_t blind[] = {2, 3, 0};
    uint32_t dark[] = {0, 1, 2}, unseen[] = {1, 3, 1};
    double again[] = {0.5, 0.5}, thrice[6];
    REQUIRE(elisa_learn_situations_smooth(again, 2, moves, 8, tables, 10, blind, 3, taken, 3, dark, 3, found, 3, thrice, 6) == 0);
    REQUIRE(memcmp(thrice, both, sizeof both) == 0 && memcmp(again, last, sizeof last) == 0);
    REQUIRE(elisa_learn_situations_smooth(again, 2, moves, 8, tables, 10, blind, 3, taken, 3, dark, 3, unseen, 3, thrice, 6) == SHAPE);
    memcpy(stepped, last, sizeof last);
    REQUIRE(elisa_learn_situations_smooth(last, 2, moves, 8, tables, 10, outcomes, 2, taken, 3, through, 3, far, 3, both, 6) == SHAPE);
    REQUIRE(elisa_learn_situations_smooth(last, 2, moves, 7, tables, 10, outcomes, 2, taken, 3, through, 3, found, 3, both, 6) == SHAPE);
    double never_seen[] = {1, 0, 1, 0};
    uint32_t impossible[] = {2, 0, 0};
    REQUIRE(elisa_learn_situations_smooth(last, 2, moves, 8, never_seen, 4, outcomes, 1, taken, 3, found, 0, impossible, 3, both, 6) == SHAPE);
    uint32_t same[] = {0, 0, 0};
    REQUIRE(elisa_learn_situations_smooth(last, 2, moves, 8, never_seen, 4, outcomes, 1, taken, 3, same, 3, impossible, 3, both, 6) == IMPOSSIBLE);
    REQUIRE(memcmp(last, stepped, sizeof last) == 0);
}

/* A position and a speed, of which only the position is read. */
static void lines(void) {
    enum { SIZE = 2, WIDE = SIZE + SIZE * SIZE };
    double transition[] = {1, 1, 0, 1}, drift[] = {1e-4, 0, 0, 1e-4}, observation[] = {1, 0}, doubt[] = {0.25};
    double belief[WIDE] = {0, 0, 10, 0, 0, 10}, stepped[WIDE], readings[STEPS], scores[STEPS];
    uint32_t random = 5;
    memcpy(stepped, belief, sizeof belief);
    for (int step = 0; step < STEPS; step++) readings[step] = 0.5 * (step + 1) + 0.5 * noise(&random);
    readings[7] = NAN;
    uint64_t length = elisa_learn_kalman_record(SIZE, STEPS);
    double *record = malloc(length * sizeof *record), *means = malloc((STEPS + 1) * SIZE * sizeof *means);
    double *covariances = malloc((STEPS + 1) * SIZE * SIZE * sizeof *covariances);
    REQUIRE(elisa_learn_kalman_filter(belief, WIDE, transition, 4, drift, 4, observation, 2, doubt, 1, NULL, 0, NULL, 0,
                                      readings, STEPS, scores, STEPS, record, length) == 0);
    REQUIRE(fabs(belief[1] - 0.5) < 0.05 && scores[7] == 0);

    /* One step at a time comes to the same. */
    for (int step = 0; step < STEPS; step++) {
        double score;
        REQUIRE(elisa_learn_kalman_predict(stepped, WIDE, transition, 4, drift, 4, NULL, 0, NULL, 0) == 0);
        REQUIRE(elisa_learn_kalman_correct(stepped, WIDE, observation, 2, doubt, 1, &readings[step], 1, &score, 1) == 0);
        REQUIRE(NEAR(score, scores[step]));
    }
    for (int place = 0; place < WIDE; place++) REQUIRE(NEAR(stepped[place], belief[place]));

    REQUIRE(elisa_learn_kalman_smooth(belief, WIDE, transition, 4, record, length, means, (STEPS + 1) * SIZE, covariances,
                                      (STEPS + 1) * SIZE * SIZE) == 0);
    REQUIRE(means[STEPS * SIZE] == belief[0] && fabs(means[1] - 0.5) < 0.05 && covariances[0] < 10);
    REQUIRE(elisa_learn_kalman_filter(belief, WIDE, transition, 4, drift, 4, observation, 2, doubt, 1, NULL, 0, NULL, 0,
                                      readings, STEPS, scores, STEPS, record, length - 1) == SHAPE);
    doubt[0] = -1e6;
    REQUIRE(elisa_learn_kalman_filter(belief, WIDE, transition, 4, drift, 4, observation, 2, doubt, 1, NULL, 0, NULL, 0,
                                      readings, STEPS, scores, STEPS, record, length) == IMPOSSIBLE);
    REQUIRE(means[STEPS * SIZE] == belief[0]);
    free(record);
    free(means);
    free(covariances);
}

/* The same state in a track, which keeps its own record and grows, and one that the caller moves. */
static void tracks(void) {
    enum { SIZE = 2, ROOM = 4 };
    double transition[] = {1, 1, 0, 1}, drift[] = {1e-4, 0, 0, 1e-4}, observation[] = {1, 0}, doubt[] = {0.25};
    double start[] = {0, 0}, spread[] = {10, 0, 0, 10}, readings[STEPS], scores[STEPS], score;
    uint32_t random = 5;
    for (int step = 0; step < STEPS; step++) readings[step] = 0.5 * (step + 1) + 0.5 * noise(&random);
    REQUIRE(elisa_learn_track_cells(0, 1) == 0);
    uint64_t length = elisa_learn_track_cells(SIZE, ROOM), more = elisa_learn_track_cells(SIZE, STEPS);
    double *track = calloc(length, sizeof *track), *larger = calloc(more, sizeof *larger), *once = calloc(more, sizeof *once);
    REQUIRE(elisa_learn_track_begin(track, length - 1, ROOM, start, 2, spread, 4) == SHAPE);
    REQUIRE(elisa_learn_track_begin(track, length, ROOM, start, 2, spread, 4) == 0);
    REQUIRE(elisa_learn_track_begin(once, more, STEPS, start, 2, spread, 4) == 0);
    for (int step = 0; step < STEPS; step++) {
        int32_t status = elisa_learn_track_predict(track, length, transition, 4, drift, 4, 1, NULL, 0, NULL, 0);
        if (step == ROOM) {
            REQUIRE(status == FULL && track[TAKEN] == ROOM);
            REQUIRE(elisa_learn_track_move(track, length, larger, more, STEPS) == 0);
            free(track);
            track = larger, length = more;
            status = elisa_learn_track_predict(track, length, transition, 4, drift, 4, 1, NULL, 0, NULL, 0);
        }
        REQUIRE(status == 0);
        REQUIRE(elisa_learn_track_correct(track, length, observation, 2, doubt, 1, &readings[step], 1, NULL, 0, &score, 1) == 0);
        scores[step] = score;
    }
    double totals[STEPS], means[(STEPS + 1) * SIZE], again[(STEPS + 1) * SIZE];
    static double spreads[(STEPS + 1) * SIZE * SIZE];
    REQUIRE(elisa_learn_track_filter(once, more, transition, 4, drift, 4, 1, NULL, 0, observation, 2, doubt, 1, NULL, 0, readings,
                                     STEPS, totals, STEPS) == 0);
    REQUIRE(elisa_learn_track_filter(once, more, transition, 4, drift, 4, 1, NULL, 0, observation, 2, doubt, 1, NULL, 0, readings,
                                     1, totals, 1) == FULL);
    REQUIRE(elisa_learn_track_smooth(track, length, means, (STEPS + 1) * SIZE, spreads, (STEPS + 1) * SIZE * SIZE) == 0);
    REQUIRE(elisa_learn_track_smooth(once, more, again, (STEPS + 1) * SIZE, spreads, (STEPS + 1) * SIZE * SIZE) == 0);
    for (int step = 0; step < STEPS; step++) REQUIRE(NEAR(means[2 * step], again[2 * step]));
    for (int step = 1; step < STEPS; step++) REQUIRE(NEAR(totals[step], scores[step]));
    REQUIRE(means[STEPS * SIZE] == track[BELIEF] && fabs(means[1] - 0.5) < 0.05);

    /* The caller says where the state goes, and what is to be read there. */
    REQUIRE(elisa_learn_track_restart(track, length) == 0 && track[TAKEN] == 0 && track[BELIEF + 2] == 10);
    double moved[] = {3, 4}, expected[] = {2}, reading[] = {2};
    REQUIRE(elisa_learn_track_follow(track, length, moved, 2, transition, 4, drift, 4, 0.5) == 0);
    REQUIRE(track[BELIEF] == 3 && NEAR(track[BELIEF + 2], 20 + 0.5e-4));
    REQUIRE(elisa_learn_track_correct(track, length, observation, 2, doubt, 1, reading, 1, expected, 1, &score, 1) == 0);
    REQUIRE(track[BELIEF] == 3 && track[BELIEF + 2] < 0.25);
    doubt[0] = -1e6;
    REQUIRE(elisa_learn_track_correct(track, length, observation, 2, doubt, 1, reading, 1, NULL, 0, &score, 1) == IMPOSSIBLE);
    REQUIRE(track[BELIEF] == 3);
    free(track);
    free(once);
}

/* Guesses that the caller moves and judges. */
static void clouds(void) {
    enum { COUNT = 4 };
    double weights[] = {0.25, 0.25, 0.25, 0.25}, even[] = {-1, -1, -1, -1}, sharp[] = {0, -50, -50, -50}, outcome[2];
    double never[] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    uint32_t chosen[COUNT];
    REQUIRE(elisa_learn_particle_weigh(weights, COUNT, even, COUNT, 0.5, 0.5, chosen, COUNT, outcome, 2) == 0);
    REQUIRE(NEAR(outcome[0], -1) && outcome[1] == 0 && NEAR(weights[2], 0.25));
    REQUIRE(elisa_learn_particle_weigh(weights, COUNT, sharp, COUNT, 0.5, 0.5, chosen, COUNT, outcome, 2) == 0);
    REQUIRE(outcome[1] == 1 && chosen[0] == 0 && chosen[3] == 0 && weights[3] == 0.25);
    REQUIRE(elisa_learn_particle_weigh(weights, COUNT, never, COUNT, 0.5, 0.5, chosen, COUNT, outcome, 2) == IMPOSSIBLE);
    REQUIRE(elisa_learn_particle_weigh(weights, COUNT, even, COUNT, 0.5, 1, chosen, COUNT, outcome, 2) == SETTING);
    REQUIRE(weights[0] == 0.25);
}

static void guesses(void) {
    enum { COUNT = 50 };
    static double states[COUNT], weights[COUNT], increments[STEPS * COUNT], readings[STEPS], draws[STEPS], scores[STEPS];
    uint32_t random = 11;
    for (int guess = 0; guess < COUNT; guess++) states[guess] = 3 * noise(&random), weights[guess] = 1.0 / COUNT;
    for (int place = 0; place < STEPS * COUNT; place++) increments[place] = 0.1 * noise(&random);
    for (int step = 0; step < STEPS; step++) readings[step] = 1 + 0.1 * noise(&random), draws[step] = 0.5;
    REQUIRE(elisa_learn_particle_walk(states, COUNT, weights, COUNT, increments, STEPS * COUNT, readings, STEPS, draws, STEPS,
                                      0.01, 0.5, scores, STEPS) == 0);
    double mean, variance;
    REQUIRE(elisa_learn_belief_pool(states, COUNT, NULL, 0, weights, COUNT, &mean, 1, &variance, 1) == 0);
    REQUIRE(fabs(mean - 1) < 0.1 && variance > 0 && variance < 0.1);
    draws[STEPS - 1] = 1;
    REQUIRE(elisa_learn_particle_walk(states, COUNT, weights, COUNT, increments, STEPS * COUNT, readings, STEPS, draws, STEPS,
                                      0.01, 0.5, scores, STEPS) == SETTING);

    double trust[] = {0.5, 0.5}, likelihoods[] = {-1, -1, -3, -3}, totals[2], kept[2];
    REQUIRE(elisa_learn_trust_combine(trust, 2, 0, likelihoods, 4, totals, 2) == 0);
    REQUIRE(NEAR(trust[0], 1 / (1 + exp(-4))) && NEAR(totals[0], log(0.5 * exp(-1) + 0.5 * exp(-3))));
    memcpy(kept, trust, sizeof trust);
    likelihoods[1] = likelihoods[3] = -INFINITY;
    REQUIRE(elisa_learn_trust_combine(trust, 2, 0, likelihoods, 4, totals, 2) == IMPOSSIBLE);
    REQUIRE(elisa_learn_trust_combine(trust, 2, 1, likelihoods, 4, totals, 2) == SETTING);
    REQUIRE(memcmp(trust, kept, sizeof trust) == 0);
}

/* What is saved goes on as if it had never stopped. */
static void keeping(void) {
    double mean[] = {0, 0}, covariance[] = {4, 0, 0, 4}, transition[] = {1, 1, 0, 1}, doubt[] = {0.01, 0, 0, 0.01}, cells[64] = {0}, saved[64] = {0};
    uint64_t length = elisa_learn_track_cells(2, 1), count, guesses;
    REQUIRE(length <= 64 && elisa_learn_track_begin(cells, length, 1, mean, 2, covariance, 4) == 0);
    REQUIRE(elisa_learn_track_predict(cells, length, transition, 4, doubt, 4, 1, NULL, 0, NULL, 0) == 0);
    REQUIRE(elisa_learn_track_save(cells, length, SAVED) == 0 && elisa_learn_track_saved(SAVED, &count, 1) == 0 && count == length);
    REQUIRE(elisa_learn_track_load(saved, length, SAVED) == 0 && memcmp(saved, cells, sizeof cells) == 0);
    REQUIRE(elisa_learn_track_load(saved, length - 1, SAVED) == FORMAT);

    double states[] = {1, 2, 3, 4}, weights[] = {0.25, 0.75}, cloud[6];
    REQUIRE(elisa_learn_particle_save(states, 4, weights, 2, SAVED) == 0 && elisa_learn_particle_saved(SAVED, &count, 1) == 0 && count == 6);
    REQUIRE(elisa_learn_particle_load(cloud, 6, &guesses, 1, SAVED) == 0 && guesses == 2);
    REQUIRE(memcmp(cloud, weights, sizeof weights) == 0 && memcmp(cloud + 2, states, sizeof states) == 0);
    weights[0] = 0.5;
    REQUIRE(elisa_learn_particle_save(states, 4, weights, 2, SAVED) == FORMAT);

    double situation[] = {1, 0.25, 0.75}, another[3];
    REQUIRE(elisa_learn_situations_save(situation, 3, SAVED) == 0 && elisa_learn_situations_saved(SAVED, &count, 1) == 0 && count == 3);
    REQUIRE(elisa_learn_situations_load(another, 3, SAVED) == 0 && memcmp(another, situation, sizeof situation) == 0);
    situation[1] = -0.25;
    REQUIRE(elisa_learn_situations_save(situation, 3, SAVED) == FORMAT && elisa_learn_situations_load(another, 2, SAVED) == FORMAT);

    double trust[] = {0.75, 0.25}, trusted[2];
    REQUIRE(elisa_learn_trust_save(trust, 2, SAVED) == 0 && elisa_learn_trust_saved(SAVED, &count, 1) == 0 && count == 2);
    REQUIRE(elisa_learn_trust_load(trusted, 2, SAVED) == 0 && memcmp(trusted, trust, sizeof trust) == 0);
    trust[0] = trust[1] = 0;
    REQUIRE(elisa_learn_trust_save(trust, 2, SAVED) == FORMAT && elisa_learn_situations_saved(SAVED, &count, 1) == FORMAT);
}

/* Estimates and detectors that the library owns go on where those in a program's own cells are. */
static void owned_watching(const double *known, const double *watch, const ElisaLearnChangeRule *rule, const float *steps) {
    uint64_t number = 0, other = 0, places[4], row, own_row;
    uint32_t changed, own_changed;
    double mine[8];
    float values[] = {2, 5};
    REQUIRE(elisa_learn_owned_noise_open(2, 0.25, &number, 1) == 0 && elisa_learn_owned_noise_lend(number, places, 4) == 0);
    REQUIRE(places[1] == 1 && *(double *)(uintptr_t)places[0] == 0.25 && places[3] == 6 && *(double *)(uintptr_t)places[2] == 0);
    REQUIRE(elisa_learn_owned_noise_close(number) == 0);
    memcpy(mine, known, 6 * sizeof *known);
    REQUIRE(elisa_learn_owned_noise_over(mine, 6, 0.25, &number, 1) == 0 && elisa_learn_owned_noise_save(number, SAVED) == 0);
    REQUIRE(elisa_learn_owned_noise_load(SAVED, &other, 1) == 0 && elisa_learn_owned_noise_lend(other, places, 4) == 0);
    REQUIRE(elisa_learn_noise_observe((double *)(uintptr_t)places[2], places[3], values, 2, 0.25) == 0);
    REQUIRE(elisa_learn_noise_observe(mine, 6, values, 2, 0.25) == 0 && memcmp((void *)(uintptr_t)places[2], mine, 6 * sizeof *mine) == 0);
    REQUIRE(elisa_learn_owned_noise_close(number) == 0 && elisa_learn_owned_noise_close(other) == 0 && elisa_learn_owned_noise_close(0) == 0);
    REQUIRE(elisa_learn_owned_noise_open(0, 0.25, &number, 1) == SHAPE && elisa_learn_owned_noise_open(2, 1.5, &number, 1) == SETTING);
    REQUIRE(elisa_learn_owned_noise_over(mine, 5, 0.25, &number, 1) == SHAPE && elisa_learn_owned_noise_lend(0, places, 4) == SHAPE);
    REQUIRE(elisa_learn_owned_changes_load(SAVED, &number, 1) == FORMAT && elisa_learn_owned_noise_load("build/no such file", &number, 1) == STORAGE);

    memcpy(mine, watch, sizeof mine);
    REQUIRE(elisa_learn_owned_changes_over(mine, 8, rule, &number, 1) == 0 && elisa_learn_owned_changes_save(number, SAVED) == 0);
    REQUIRE(elisa_learn_owned_changes_load(SAVED, &other, 1) == 0 && elisa_learn_owned_changes_lend(other, places, 4) == 0);
    REQUIRE(places[1] == 5 && places[3] == 8 && memcmp((void *)(uintptr_t)places[0], rule, sizeof *rule) == 0);
    REQUIRE(elisa_learn_changes_watch((double *)(uintptr_t)places[2], places[3], steps, STEPS - 120, (ElisaLearnChangeRule *)(uintptr_t)places[0], &own_changed, 1, &own_row, 1) == 0);
    REQUIRE(elisa_learn_changes_watch(mine, 8, steps, STEPS - 120, rule, &changed, 1, &row, 1) == 0);
    REQUIRE(own_row == row && row > 0 && own_changed == changed && memcmp((void *)(uintptr_t)places[2], mine, sizeof mine) == 0);
    REQUIRE(elisa_learn_owned_changes_close(number) == 0 && elisa_learn_owned_changes_close(other) == 0);
    REQUIRE(elisa_learn_owned_changes_open(1, rule, &number, 1) == 0 && elisa_learn_owned_changes_close(number) == 0);
    ElisaLearnChangeRule restless = *rule;
    restless.settle = 1;
    REQUIRE(elisa_learn_owned_changes_open(1, &restless, &number, 1) == SETTING && elisa_learn_owned_changes_open(0, rule, &number, 1) == SHAPE);
}

static void watching(void) {
    double known[6] = {0}, watch[8] = {0}, calibration[4];
    float values[] = {1, 10, 3, NAN, 5, 30}, trust[2], steps[STEPS];
    REQUIRE(elisa_learn_noise_observe(known, 6, values, 6, 0) == 0);
    REQUIRE(known[0] == 3 && known[1] == 20 && known[4] == 3 && known[5] == 2);
    REQUIRE(elisa_learn_noise_precision(known, 6, 1e-3, 1, trust, 2) == 0 && fabsf(trust[0] + trust[1] - 2) < 1e-5f);
    REQUIRE(elisa_learn_noise_observe(known, 6, values, 5, 0) == SHAPE);
    double kept[6] = {0}, rate = -1;
    uint64_t cells;
    REQUIRE(elisa_learn_noise_save(known, 6, 0.25, SAVED) == 0 && elisa_learn_noise_saved(SAVED, &cells, 1) == 0 && cells == 6);
    REQUIRE(elisa_learn_noise_load(kept, 6, &rate, 1, SAVED) == 0 && rate == 0.25 && memcmp(kept, known, sizeof kept) == 0);
    REQUIRE(elisa_learn_noise_load(kept, 3, &rate, 1, SAVED) == FORMAT && elisa_learn_changes_saved(SAVED, &cells, 1) == FORMAT);
    REQUIRE(elisa_learn_noise_saved("build/no such file", &cells, 1) == STORAGE);

    ElisaLearnChangeRule rule = {.rate = 0.005, .settle = 50, .slack = 0.5, .limit = 10, .spike = 3};
    uint32_t random = 3, changed;
    uint64_t row;
    for (int step = 0; step < STEPS; step++) steps[step] = (float)(noise(&random) + (step >= 120 ? 4 : 0));
    REQUIRE(elisa_learn_changes_watch(watch, 8, steps, 120, &rule, &changed, 1, &row, 1) == 0 && row == 0);
    ElisaLearnChangeRule same = {0};
    double saved[8];
    REQUIRE(elisa_learn_changes_save(watch, 8, &rule, SAVED) == 0 && elisa_learn_changes_load(saved, 8, &same, SAVED) == 0);
    REQUIRE(memcmp(saved, watch, sizeof watch) == 0 && memcmp(&same, &rule, sizeof rule) == 0);
    owned_watching(known, watch, &rule, steps + 120);
    REQUIRE(elisa_learn_changes_watch(watch, 8, steps + 120, STEPS - 120, &rule, &changed, 1, &row, 1) == 0);
    REQUIRE(row > 1 && row < 10 && changed == 1);
    rule.spike = 20;
    REQUIRE(elisa_learn_changes_watch(watch, 8, steps, STEPS, &rule, &changed, 1, &row, 1) == SETTING);

    REQUIRE(elisa_learn_calibration_begin(calibration, 4, 0.01) == 0);
    for (int step = 0; step < 2000; step++) REQUIRE(elisa_learn_calibration_observe(calibration, 4, 1, 3 * noise(&random)) == 0);
    REQUIRE(calibration[0] > 2 && calibration[0] < 4 && calibration[1] > 0.95 && calibration[2] == 2000);
    REQUIRE(elisa_learn_calibration_observe(calibration, 4, 0, 1) == SETTING);
    REQUIRE(elisa_learn_calibration_save(calibration, 4, SAVED) == 0 && elisa_learn_calibration_load(saved, 4, SAVED) == 0);
    REQUIRE(memcmp(saved, calibration, sizeof calibration) == 0 && remove(SAVED) == 0);

    double report[25], other[25], figure[3], trusted, told, spread[] = {1, 0}, around[] = {1, 0.5};
    REQUIRE(elisa_learn_uncertainty_begin(report, 25, 2) == SETTING && elisa_learn_uncertainty_begin(report, 25, 0.02) == 0);
    REQUIRE(elisa_learn_uncertainty_figure(report, 25, 2, figure, 3) == UNEXPECTED && elisa_learn_uncertainty_learn(report, 25, 2, 1) == UNEXPECTED);
    REQUIRE(elisa_learn_uncertainty_expect(report, 25, 2, 0.5) == 0 && elisa_learn_uncertainty_expect(report, 25, 5, 0.5) == SETTING);
    for (int step = 0; step < 50; step++) REQUIRE(elisa_learn_uncertainty_learn(report, 25, 2, 2) == 0);
    REQUIRE(elisa_learn_uncertainty_figure(report, 25, 2, figure, 3) == 0 && figure[0] > 1 && NEAR(figure[0], 0.5 * figure[1]));
    REQUIRE(elisa_learn_uncertainty_precision(report, 25, 2, 1, &trusted, 1) == 0 && NEAR(trusted, 1 / (figure[0] + 1)));
    REQUIRE(elisa_learn_uncertainty_save(report, 25, SAVED) == 0 && elisa_learn_uncertainty_load(other, 25, SAVED) == 0);
    REQUIRE(elisa_learn_uncertainty_precision(other, 25, 2, 1, &told, 1) == 0 && told == trusted && remove(SAVED) == 0);
    REQUIRE(elisa_learn_normal_information(spread, 2, around, 2, &told, 1) == 0 && NEAR(told, 0.5 * log(2)));
    REQUIRE(elisa_learn_normal_information(spread, 2, around, 1, &told, 1) == SHAPE);
    REQUIRE(elisa_learn_normal_information(around, 2, spread, 2, &told, 1) == SETTING);

    double design[] = {1, 0, 1, 1, 1, 2}, targets[] = {1, 3, 5}, solution[2];
    REQUIRE(elisa_learn_least_squares(design, 6, targets, 3, 2, 1e-12, solution, 2, &row, 1) == 0);
    REQUIRE(row == 2 && NEAR(solution[0], 1) && NEAR(solution[1], 2));
    REQUIRE(elisa_learn_least_squares(design, 6, targets, 2, 2, 1e-12, solution, 2, &row, 1) == SHAPE);
}

int main(void) {
    REQUIRE(strstr(elisa_learn_status_text(IMPOSSIBLE), "observed") != NULL && elisa_learn_status_text(UNSOLVED) != NULL);
    situations();
    lines();
    tracks();
    clouds();
    guesses();
    keeping();
    watching();
    return 0;
}
