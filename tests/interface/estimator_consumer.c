/* Follows a state, a situation, a cloud of guesses and the trust in estimators that the library keeps. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_estimation.h"

#define SAVED "build/estimator.checkpoint"
enum { STEPS = 40, COUNT = 200, SHAPE = 1, GIVEN_UP = 5, FORMAT = 7, SETTING = 41, IMPOSSIBLE = 43, RUNNING = 56 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)
#define NEAR(left, right) (fabs((left) - (right)) < 1e-9)

static const double MOVE[] = {1, 1, 0, 1}, NOISE[] = {0.01, 0, 0, 0.04}, SEE[] = {1, 0}, DOUBT[] = {0.25};

static double followed(uint64_t state, int first, int steps) {
    double total = 0, score;
    for (int step = first; step < first + steps; step++) {
        double reading = step % 5 == 4 ? NAN : 0.5 * step;
        REQUIRE(elisa_learn_followed_state_predict(state, MOVE, 4, NOISE, 4, 1, NULL, 0, NULL, 0) == 0);
        REQUIRE(elisa_learn_followed_state_correct(state, SEE, 2, DOUBT, 1, &reading, 1, NULL, 0, &score, 1) == 0);
        total += score;
    }
    return total;
}

static void states(void) {
    double mean[] = {0, 0}, covariance[] = {4, 0, 0, 4}, wrong[] = {1, 1, 0}, now[2], spread[4], other[4];
    double means[2 * (STEPS + 1)], covariances[4 * (STEPS + 1)], readings[STEPS], scores[STEPS], total = 0;
    uint64_t state, copy, whole, sizes[2];
    REQUIRE(elisa_learn_followed_state_open(mean, 2, wrong, 3, &state, 1) == SHAPE);
    REQUIRE(elisa_learn_followed_state_open(mean, 2, covariance, 4, &state, 1) == 0);
    REQUIRE(elisa_learn_followed_state_open(mean, 2, covariance, 4, &whole, 1) == 0);
    double early = followed(state, 0, STEPS / 2);
    REQUIRE(elisa_learn_followed_state_copy(state, &copy, 1) == 0 && elisa_learn_followed_state_save(state, SAVED) == 0);
    double late = followed(state, STEPS / 2, STEPS / 2);
    REQUIRE(followed(copy, STEPS / 2, STEPS / 2) == late && elisa_learn_followed_state_close(copy) == 0);
    REQUIRE(elisa_learn_followed_state_load(SAVED, &copy, 1) == 0 && followed(copy, STEPS / 2, STEPS / 2) == late);
    REQUIRE(elisa_learn_followed_state_close(copy) == 0);

    /* Every step in one call finds the same. */
    for (int step = 0; step < STEPS; step++) readings[step] = step % 5 == 4 ? NAN : 0.5 * step;
    REQUIRE(elisa_learn_followed_state_filter(whole, MOVE, 4, NOISE, 4, 1, NULL, 0, SEE, 2, DOUBT, 1, NULL, 0, readings, STEPS, scores, STEPS) == 0);
    for (int step = 0; step < STEPS; step++) total += scores[step];
    REQUIRE(NEAR(total, early + late));
    REQUIRE(elisa_learn_followed_state_size(state, sizes, 2) == 0 && sizes[0] == 2 && sizes[1] == STEPS);
    REQUIRE(elisa_learn_followed_state_belief(state, now, 2, spread, 4) == 0);
    REQUIRE(elisa_learn_followed_state_smooth(state, means, 2 * (STEPS + 1), covariances, 4 * (STEPS + 1)) == 0);
    REQUIRE(NEAR(means[2 * STEPS], now[0]) && NEAR(covariances[4 * STEPS], spread[0]) && covariances[0] < 4);
    REQUIRE(elisa_learn_followed_state_smooth(state, means, 2 * STEPS, covariances, 4 * STEPS) == SHAPE);

    /* Whoever moves the state gets what the matrix would have given. */
    double moved[] = {now[0] + now[1], now[1]};
    REQUIRE(elisa_learn_followed_state_follow(state, moved, 2, MOVE, 4, NOISE, 4, 1) == 0);
    REQUIRE(elisa_learn_followed_state_predict(whole, MOVE, 4, NOISE, 4, 1, NULL, 0, NULL, 0) == 0);
    REQUIRE(elisa_learn_followed_state_belief(state, now, 2, spread, 4) == 0 && elisa_learn_followed_state_belief(whole, moved, 2, other, 4) == 0);
    REQUIRE(NEAR(now[0], moved[0]) && NEAR(spread[1], other[1]));
    REQUIRE(elisa_learn_followed_state_restart(state) == 0 && elisa_learn_followed_state_belief(state, now, 2, spread, 4) == 0);
    REQUIRE(now[0] == 0 && memcmp(spread, covariance, sizeof spread) == 0);
    REQUIRE(elisa_learn_followed_state_close(state) == 0 && elisa_learn_followed_state_close(whole) == 0 && elisa_learn_followed_state_close(0) == 0);
}

/* Two tables: the second swaps the situations and has three outcomes. */
#define MODEL moves, 8, tables, 10, outcomes, 2

static void situations(void) {
    double moves[] = {0.9, 0.1, 0.2, 0.8, 0, 1, 1, 0}, tables[] = {0.8, 0.2, 0.3, 0.7, 0.5, 0.4, 0.1, 0.1, 0.2, 0.7};
    double prior[] = {0.5, 0.5}, unfair[] = {0.5, 0.6}, never[] = {0, 0}, shares[2], other[2], rows[6], score, again;
    uint64_t outcomes[] = {2, 3}, situation, copy, table;
    uint32_t taken[] = {0, 1, 0}, through[] = {0, 1, 1}, seen[] = {1, 3, 0};
    REQUIRE(elisa_learn_followed_situation_open(unfair, 2, 0, &situation, 1) == SHAPE);
    REQUIRE(elisa_learn_followed_situation_open(prior, 2, 0, &situation, 1) == 0 && elisa_learn_followed_situation_count(situation) == 2);
    REQUIRE(NEAR(elisa_learn_followed_situation_undecided(situation), log(2)));
    REQUIRE(elisa_learn_followed_situation_observe(situation, MODEL, 0, &score, 1) == 0 && NEAR(score, log(0.55)));
    REQUIRE(elisa_learn_followed_situation_observe(situation, MODEL, 2, &score, 1) == SHAPE);
    REQUIRE(elisa_learn_followed_situation_advance(situation, MODEL, 1, 1, 1) == 0);
    REQUIRE(elisa_learn_followed_situation_belief(situation, shares, 2, &table, 1) == 0 && table == 1 && NEAR(shares[1], 0.4 / 0.55));
    REQUIRE(elisa_learn_followed_situation_copy(situation, &copy, 1) == 0 && elisa_learn_followed_situation_save(situation, SAVED) == 0);
    REQUIRE(elisa_learn_followed_situation_observe(situation, MODEL, 2, &score, 1) == 0);
    REQUIRE(elisa_learn_followed_situation_observe(copy, MODEL, 2, &again, 1) == 0 && again == score);
    REQUIRE(elisa_learn_followed_situation_close(copy) == 0 && elisa_learn_followed_situation_load(SAVED, &copy, 1) == 0);
    REQUIRE(elisa_learn_followed_situation_observe(copy, MODEL, 2, &again, 1) == 0 && again == score);
    REQUIRE(elisa_learn_followed_situation_weigh(copy, never, 2, &again, 1) == IMPOSSIBLE);
    REQUIRE(elisa_learn_followed_situation_belief(situation, shares, 2, &table, 1) == 0);

    /* Smoothing ends where following does. */
    REQUIRE(elisa_learn_followed_situation_restart(copy, prior, 2, 0) == 0);
    REQUIRE(elisa_learn_followed_situation_smooth(copy, MODEL, taken, 3, through, 3, seen, 3, rows, 6) == 0);
    REQUIRE(elisa_learn_followed_situation_advance(situation, MODEL, 0, 1, 1) == 0);
    REQUIRE(elisa_learn_followed_situation_belief(situation, shares, 2, &table, 1) == 0);
    REQUIRE(elisa_learn_followed_situation_belief(copy, other, 2, &table, 1) == 0 && table == 1);
    REQUIRE(NEAR(shares[0], other[0]) && NEAR(rows[4], other[0]));
    REQUIRE(elisa_learn_followed_situation_close(situation) == 0 && elisa_learn_followed_situation_close(copy) == 0);
}

struct place { double reading; uint64_t cloud; int asked, ends; };

static int32_t wander(void *context, double *guess, double *random) {
    struct place *place = context;
    double score;
    ElisaLearnGuessModel none = {0};
    REQUIRE(elisa_learn_guess_cloud_correct(place->cloud, &none, &score, 1) == RUNNING);
    guess[0] += 0.25 + 0.1 * elisa_learn_cloud_normal(random);
    return ++place->asked == place->ends;
}

static int32_t judge(void *context, const double *guess, double *found) {
    struct place *place = context;
    *found = -2 * (place->reading - guess[0]) * (place->reading - guess[0]);
    return ++place->asked == place->ends;
}

static double wandered(uint64_t cloud, int first, int steps) {
    struct place place = {.cloud = cloud};
    ElisaLearnGuessModel model = {&place, wander, (void *)judge};
    double total = 0, score;
    for (int step = first; step < first + steps; step++) {
        place.reading = 0.25 * step;
        REQUIRE(elisa_learn_guess_cloud_predict(cloud, &model) == 0 && elisa_learn_guess_cloud_correct(cloud, &model, &score, 1) == 0);
        total += score;
    }
    return total;
}

static void clouds(void) {
    double guesses[COUNT], before[COUNT], weights[COUNT], kept[COUNT], mean, variance, score;
    uint64_t cloud, copy, sizes[2];
    for (int guess = 0; guess < COUNT; guess++) guesses[guess] = 0.01 * guess - 1;
    REQUIRE(elisa_learn_guess_cloud_open(guesses, COUNT, COUNT, 1.5, 3, &cloud, 1) == SETTING);
    REQUIRE(elisa_learn_guess_cloud_open(guesses, COUNT, COUNT, 0.5, 3, &cloud, 1) == 0);
    REQUIRE(elisa_learn_guess_cloud_size(cloud, sizes, 2) == 0 && sizes[0] == COUNT && sizes[1] == 1);
    wandered(cloud, 0, 10);
    REQUIRE(elisa_learn_guess_cloud_copy(cloud, &copy, 1) == 0 && elisa_learn_guess_cloud_save(cloud, SAVED) == 0);
    score = wandered(cloud, 10, 10);
    REQUIRE(wandered(copy, 10, 10) == score && elisa_learn_guess_cloud_resume(copy, SAVED) == 0 && wandered(copy, 10, 10) == score);
    REQUIRE(elisa_learn_guess_cloud_close(copy) == 0 && elisa_learn_guess_cloud_load(SAVED, &copy, 1) == 0 && wandered(copy, 10, 10) == score);
    REQUIRE(elisa_learn_guess_cloud_belief(cloud, &mean, 1, &variance, 1) == 0 && fabs(mean - 4.75) < 0.5 && variance > 0);

    /* A function that gives up leaves the cloud, and is not called again. */
    struct place place = {.cloud = cloud, .ends = 3};
    ElisaLearnGuessModel model = {&place, wander, (void *)judge};
    REQUIRE(elisa_learn_guess_cloud_read(cloud, before, COUNT, kept, COUNT) == 0);
    REQUIRE(elisa_learn_guess_cloud_predict(cloud, &model) == GIVEN_UP && place.asked == 3);
    place.asked = 0;
    REQUIRE(elisa_learn_guess_cloud_correct(cloud, &model, &score, 1) == GIVEN_UP && place.asked == 3);
    REQUIRE(elisa_learn_guess_cloud_read(cloud, guesses, COUNT, weights, COUNT) == 0);
    REQUIRE(memcmp(guesses, before, sizeof guesses) == 0 && memcmp(weights, kept, sizeof weights) == 0);

    /* The guesses and weights alone, as they were kept before, and a walk as `elisa_learn_particle_walk` takes it. */
    static double increments[2 * COUNT], evidence[2];
    double readings[] = {5, NAN}, draws[] = {0.5, 2}, scores[2];
    REQUIRE(elisa_learn_particle_save(guesses, COUNT, weights, COUNT, SAVED) == 0 && elisa_learn_guess_cloud_resume(copy, SAVED) == 0);
    REQUIRE(elisa_learn_guess_cloud_walk(copy, increments, 2 * COUNT, readings, 2, draws, 2, 0.25, scores, 2) == 0);
    REQUIRE(elisa_learn_particle_walk(guesses, COUNT, weights, COUNT, increments, COUNT, readings, 1, draws, 1, 0.25, 0.5, evidence, 1) == 0);
    REQUIRE(elisa_learn_guess_cloud_read(copy, before, COUNT, kept, COUNT) == 0 && scores[0] == evidence[0] && scores[1] == 0);
    REQUIRE(memcmp(guesses, before, sizeof guesses) == 0 && memcmp(weights, kept, sizeof weights) == 0);
    draws[0] = 2;
    REQUIRE(elisa_learn_guess_cloud_walk(copy, increments, 2 * COUNT, readings, 2, draws, 2, 0.25, scores, 2) == SETTING);
    REQUIRE(elisa_learn_guess_cloud_walk(copy, increments, COUNT, readings, 2, draws, 2, 0.25, scores, 2) == SHAPE);
    REQUIRE(elisa_learn_guess_cloud_close(copy) == 0 && elisa_learn_guess_cloud_close(cloud) == 0);
}

struct pair { double own[2]; int moved, ends; };

static int32_t move_on(void *context, uint64_t place) {
    struct pair *pair = context;
    pair->own[place] += 1;
    return ++pair->moved == pair->ends;
}

static int32_t expect(void *context, uint64_t place, double *found) {
    struct pair *pair = context;
    *found = pair->ends < 0 ? -INFINITY : -0.5 * pair->own[place] * pair->own[place];
    return 0;
}

static void trust(void) {
    double shares[] = {0.75, 0.25}, nothing[] = {0, 0}, score, totals[4], stepped[4];
    uint64_t trust, copy, found[2];
    REQUIRE(elisa_learn_estimator_trust_open(nothing, 2, &trust, 1) == SETTING);
    REQUIRE(elisa_learn_estimator_trust_open(shares, 2, &trust, 1) == 0 && elisa_learn_estimator_trust_lend(trust, found, 2) == 0 && found[1] == 2);
    double *own = (double *)(uintptr_t)found[0];
    struct pair pair = {{-1, 1}, 0, 0};
    ElisaLearnCandidates candidates = {&pair, move_on, expect};
    REQUIRE(elisa_learn_trust_predict(own, 2, 0.5, &candidates) == 0 && pair.moved == 2 && NEAR(own[0], 0.5));
    REQUIRE(elisa_learn_trust_correct(own, 2, &candidates, &score, 1) == 0 && NEAR(score, log(0.5 + 0.5 * exp(-2))) && own[0] > 0.8);
    pair.ends = 3;
    REQUIRE(elisa_learn_trust_predict(own, 2, 0, &candidates) == GIVEN_UP && pair.moved == 3);
    pair.ends = -1;
    memcpy(shares, own, sizeof shares);
    REQUIRE(elisa_learn_trust_correct(own, 2, &candidates, &score, 1) == IMPOSSIBLE && memcmp(shares, own, sizeof shares) == 0);
    REQUIRE(elisa_learn_estimator_trust_save(trust, SAVED) == 0 && elisa_learn_estimator_trust_load(SAVED, &copy, 1) == 0);
    REQUIRE(elisa_learn_estimator_trust_lend(copy, found, 2) == 0 && memcmp((double *)(uintptr_t)found[0], own, sizeof shares) == 0);
    REQUIRE(elisa_learn_guess_cloud_load(SAVED, &copy, 1) == FORMAT);

    /* Two blocks of two steps, and the same steps with one row for each estimator. */
    double blocks[] = {-1, -2, -3, -1, -2, -2, -1, -4}, rows[] = {-1, -2, -2, -2, -3, -1, -1, -4};
    double *other = (double *)(uintptr_t)found[0];
    REQUIRE(elisa_learn_trust_combine_blocks(own, 2, 0.125, blocks, 8, 2, totals, 4) == 0);
    REQUIRE(elisa_learn_trust_combine(other, 2, 0.125, rows, 8, stepped, 4) == 0);
    REQUIRE(memcmp(totals, stepped, sizeof totals) == 0 && memcmp(own, other, 2 * sizeof *own) == 0);
    REQUIRE(elisa_learn_trust_combine_blocks(own, 2, 0.125, blocks, 8, 3, totals, 4) == SHAPE);
    REQUIRE(elisa_learn_estimator_trust_close(trust) == 0);
}

int main(void) {
    states();
    situations();
    clouds();
    trust();
    return remove(SAVED);
}
