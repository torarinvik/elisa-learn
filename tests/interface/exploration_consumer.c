/* Finds the best of a few options, stops and resumes, and rewards finding out, through the generated headers alone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_exploration.h"

enum { ARMS = 4, FEATURES = 2, STEPS = 400, SHAPE = 1, NONFINITE = 2, GIVEN_UP = 5, FORMAT = 7, TURN = 33, REPORTED = 34, NAME = 35, SETTING = 40, RUNNING = 56 };
enum { REMEMBERS = 0, OPTIMISTIC = 1, SAMPLED = 2, LINEAR = 3, KINDS = 4 };
enum { CURIOSITY = 35, LATEST = 23, TOTALS = 29 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

/* An even draw from -1 up to 1. */
static double noise(uint32_t *state) {
    *state = *state * 1664525u + 1013904223u;
    return *state / 2147483648.0 - 1.0;
}

/* Play from step FIRST up to LAST with a bandit, and answer how often it took the option that was best there. */
static int played(double *cells, uint64_t size, uint32_t kind, int first, int last, uint32_t *random) {
    int right = 0;
    for (int step = first; step < last; step++) {
        double context[FEATURES] = {1, step % 3 == 0 ? 1 : -1};
        size_t width = kind == LINEAR ? FEATURES : 0;
        uint32_t arm, best = kind == LINEAR && context[1] < 0 ? 0 : 2;
        REQUIRE(elisa_learn_bandit_choose(cells, size, context, width, NULL, 0, &arm, 1) == 0 && arm < ARMS);
        right += arm == best;
        REQUIRE(elisa_learn_bandit_learn(cells, size, arm, (arm == best) + 0.2 * noise(random), 1, context, width) == 0);
    }
    return right;
}

static void bandits(const char *path) {
    for (uint32_t kind = OPTIMISTIC; kind < KINDS; kind++) {
        ElisaLearnBanditRule rule = {.discount = 1, .cost_limit = INFINITY, .confidence = 1, .variance = 0.1, .prior = 1, .kind = kind};
        uint64_t features = kind == LINEAR ? FEATURES : 0, size = elisa_learn_bandit_cells(ARMS, features), saved;
        double *cells = malloc(size * sizeof *cells), *resumed = malloc(size * sizeof *resumed);
        uint32_t random = 7, best;
        REQUIRE(elisa_learn_bandit_begin(cells, size, ARMS, features, &rule, 3) == 0);
        played(cells, size, kind, 0, STEPS / 2, &random);

        /* A bandit that stopped in the middle goes on as if it had not. */
        REQUIRE(elisa_learn_bandit_save(cells, size, path) == 0);
        REQUIRE(elisa_learn_bandit_saved(path, &saved, 1) == 0 && saved == size);
        REQUIRE(elisa_learn_bandit_load(resumed, size - 1, path) == FORMAT);
        REQUIRE(elisa_learn_bandit_load(resumed, size, path) == 0);
        uint32_t again = random;
        REQUIRE(played(cells, size, kind, STEPS / 2, STEPS, &random) > STEPS * 4 / 10);
        played(resumed, size, kind, STEPS / 2, STEPS, &again);
        REQUIRE(memcmp(cells, resumed, size * sizeof *cells) == 0);
        if (kind != LINEAR) REQUIRE(elisa_learn_bandit_best(cells, size, &best, 1) == 0 && best == 2);

        double parts[4 * ARMS], tries = 0;
        REQUIRE(elisa_learn_bandit_statistics(cells, size, parts, 4 * ARMS) == 0);
        for (int arm = 0; arm < ARMS; arm++) tries += parts[arm];
        REQUIRE(tries == STEPS);

        /* Refused arguments change nothing. */
        double nowhere[FEATURES] = {NAN, 0};
        uint32_t arm, missing = ARMS, two[] = {3, 1};
        REQUIRE(elisa_learn_bandit_choose(cells, size, nowhere, 1, NULL, 0, &arm, 1) == SHAPE);
        REQUIRE(elisa_learn_bandit_choose(cells, size, nowhere, features, &missing, 1, &arm, 1) == SHAPE);
        REQUIRE(elisa_learn_bandit_learn(cells, size, ARMS, 1, 0, nowhere, features) == SHAPE);
        REQUIRE(elisa_learn_bandit_learn(cells, size - 1, 0, 1, 0, nowhere, features) == SHAPE);
        if (kind == LINEAR) REQUIRE(elisa_learn_bandit_choose(cells, size, nowhere, features, NULL, 0, &arm, 1) == NONFINITE);
        REQUIRE(memcmp(cells, resumed, size * sizeof *cells) == 0);
        nowhere[0] = 1;
        REQUIRE(elisa_learn_bandit_choose(cells, size, nowhere, features, two, 2, &arm, 1) == 0 && (arm == 3 || arm == 1));
        rule.discount = 0;
        REQUIRE(elisa_learn_bandit_begin(cells, size, ARMS, features, &rule, 3) == SETTING);
        free(cells);
        free(resumed);
    }
}

static void tables(void) {
    ElisaLearnBanditRule rule = {.discount = 1, .cost_limit = INFINITY, .confidence = 2, .kind = OPTIMISTIC};
    double cells[1024], rewards[] = {1, 2, 1, 2, 1, 2}, draws[] = {0.8, 0, 0};
    uint64_t size = elisa_learn_bandit_cells(2, 0);
    uint32_t chosen[3], arm;
    REQUIRE(size <= 1024 && elisa_learn_bandit_begin(cells, size, 2, 0, &rule, 0) == 0);
    REQUIRE(elisa_learn_bandit_play(cells, size, rewards, 6, NULL, 0, NULL, 0, draws, 3, NULL, 0, chosen, 3) == 0);
    REQUIRE(chosen[0] == 1 && chosen[1] == 0 && chosen[2] == 1);
    REQUIRE(elisa_learn_bandit_play(cells, size, rewards, 5, NULL, 0, NULL, 0, draws, 3, NULL, 0, chosen, 3) == SHAPE);
    rule.kind = REMEMBERS;
    REQUIRE(elisa_learn_bandit_begin(cells, size, 2, 0, &rule, 0) == 0);
    REQUIRE(elisa_learn_bandit_learn(cells, size, 1, 2, 0, NULL, 0) == 0);
    REQUIRE(elisa_learn_bandit_best(cells, size, &arm, 1) == 0 && arm == 1);
    REQUIRE(elisa_learn_bandit_choose(cells, size, NULL, 0, NULL, 0, &arm, 1) == SETTING);
    REQUIRE(elisa_learn_bandit_cells(0, 0) == 0 && elisa_learn_bandit_cells(1, 1ull << 40) == 0);
}

static void curiosity(void) {
    double track[5] = {0}, rate[6];
    float errors[STEPS];
    for (int step = 0; step < STEPS; step++) errors[step] = (float)exp(-step / 100.0);
    REQUIRE(elisa_learn_progress_follow(track, 5, errors, STEPS, 0.1, 0.01) == 0 && track[3] == STEPS);
    REQUIRE(elisa_learn_progress_made(track, 5, 0.1, 0.01, 2.5) > 0.01);
    REQUIRE(elisa_learn_progress_follow(track, 4, errors, STEPS, 0.1, 0.01) == SHAPE);

    double unsure[] = {1, 1, 1}, rates[3];
    REQUIRE(elisa_learn_exploration_rate_begin(rate, 6, 0, 1, 0.5, 2) == 0);
    REQUIRE(elisa_learn_exploration_rate_run(rate, 6, unsure, 3, NULL, 0, NULL, 0, rates, 3) == 0);
    REQUIRE(rates[0] == 1 && rates[1] == 0.5 && rates[2] == 0.25 && rate[5] == 0.25);
    REQUIRE(elisa_learn_exploration_rate_update(rate, 6, 1, 0, 1) == 0 && rate[5] == 1);
    double sure[] = {1, 0}, mixed[2];
    REQUIRE(elisa_learn_exploration_rate_mix(rate, 6, sure, 2, 2, unsure, 1, NULL, 0, NULL, 0, mixed, 2) == 0);
    REQUIRE(mixed[0] == 0.5 && mixed[1] == 0.5);
    REQUIRE(elisa_learn_exploration_rate_begin(rate, 6, 1, 0, 0.5, 2) == SHAPE);

    double belief[] = {0.5, 0.5}, chances[] = {0.9, 0.1, 0.1, 0.9, 0.5, 0.5, 0.5, 0.5}, gains[2], planned[2];
    REQUIRE(elisa_learn_expected_information(belief, 2, chances, 8, 2, gains, 2) == 0);
    REQUIRE(fabs(gains[0] - (log(2) + 0.9 * log(0.9) + 0.1 * log(0.1))) < 1e-12 && fabs(gains[1]) < 1e-12);
    REQUIRE(elisa_learn_plan_information(belief, 2, chances, 8, NULL, 0, 2, 2, planned, 2) == 0 && planned[0] > gains[0]);

    double cells[CURIOSITY], weights[] = {0, 0, 2, 1, 0, 1}, before[] = {0.5, 0.25}, after[] = {0.25, 0.5}, rewards[2];
    REQUIRE(elisa_learn_curiosity_begin(cells, CURIOSITY, 0.1, 0.01, 2.5, weights, 6) == 0);
    REQUIRE(elisa_learn_curiosity_reward(cells, CURIOSITY, NULL, 0, NULL, 0, before, 2, after, 2, NULL, 0, 0.25, rewards, 2) == 0);
    REQUIRE(rewards[0] == 0.5 + 1 + 0.25 && fabs(rewards[1] - (-0.5 + sqrt(0.5) + 0.25)) < 1e-12);
    REQUIRE(cells[LATEST + 2] == -0.5 && cells[TOTALS + 2] == 0 && cells[TOTALS + 5] == 0.5);
    REQUIRE(elisa_learn_curiosity_reward(cells, CURIOSITY, before, 1, NULL, 0, NULL, 0, NULL, 0, NULL, 0, 0, rewards, 2) == SHAPE);
}

/* Knows that errors fall by 2 in context 7 and have come to stay elsewhere, and counts how often it is asked. */
static int32_t knowing(void *asked, uint64_t context, ElisaLearnErrorCourse *course) {
    ++*(int *)asked;
    *course = (ElisaLearnErrorCourse){.progress = context == 7 ? 2 : 0, .error_now = 0.05, .noise = 0.05, .count = 1000};
    return 0;
}

static int32_t speechless(void *asked, uint64_t context, ElisaLearnErrorCourse *course) {
    (void)asked, (void)context, (void)course;
    return 1;
}

static int32_t impatient(void *context) {
    return --*(int *)context == 0;
}

/* What learns from a record goes by what a judge says of it, unless the judge or a listener gives up. */
static void judged(void) {
    int asked = 0, waits = 1;
    const ElisaLearnCourseJudge judge = {.context = &asked, .judged = knowing}, silent = {.context = NULL, .judged = speechless};
    const ElisaLearnCourseJudge heard = {.context = &waits, .judged = knowing, .cancelled = impatient, .heard = 1};
    const double weights[6] = {1, 0, 0, 0, 0, 1}, failures[3] = {0.1, 0.01, 2.5}, offered[2] = {0, 1}, error = 1;
    const float errors[3] = {9, 9, 9};
    uint64_t progress = 0, curious = 0, regulator = 0, chooser = 0;
    double reward = 0, shares[3], chosen[5];
    uint32_t verdict = 9, option;
    REQUIRE(elisa_learn_progress_open(0.1, 0.01, 2.5, &progress, 1) == 0 && elisa_learn_curious_open(weights, 6, failures, 3, &curious, 1) == 0);
    REQUIRE(elisa_learn_regulator_open(0.1, 0, 0.3, 1, 50, &regulator, 1) == 0 && elisa_learn_share_chooser_open(offered, 2, 1, 5, &chooser, 1) == 0);
#define REWARDED(context, judge) elisa_learn_curious_reward_by(curious, progress, context, &error, 1, NULL, 0, NULL, 0, NULL, 0, NULL, 0, \
        judge, &reward, 1)
    REQUIRE(REWARDED(7, &judge) == 0 && reward == 2 && asked == 1);
    REQUIRE(REWARDED(8, &judge) == 0 && reward == 2 && asked == 3);
    REQUIRE(REWARDED(8, &silent) == GIVEN_UP && REWARDED(8, &heard) == GIVEN_UP && waits == 0 && asked == 3);
    REQUIRE(REWARDED(8, NULL) == 0 && reward == 0);
    REQUIRE(elisa_learn_regulator_observe_by(regulator, progress, 9, errors, 3, &judge, shares, 3) == 0 && shares[0] == 0 && shares[2] == 0);
    REQUIRE(elisa_learn_regulator_lesson_by(regulator, progress, 7, errors, 3, &judge, shares, 1) == 0 && shares[0] == 1);
    REQUIRE(elisa_learn_regulator_lesson_by(regulator, progress, 9, errors, 3, &silent, shares, 1) == GIVEN_UP);
    REQUIRE(elisa_learn_regulator_share(regulator, progress, 9) == 0);
    REQUIRE(elisa_learn_regulator_judge_by(regulator, progress, 9, &judge, &verdict, 1) == 0 && verdict == 1);
    REQUIRE(elisa_learn_progress_judge_by(progress, 7, 0.1, 50, &judge, &verdict, 1) == 0 && verdict == 0);
    REQUIRE(elisa_learn_share_chooser_choose_by(chooser, progress, 7, 0, &judge, &option, 1, chosen, 5) == 0);
    REQUIRE(chosen[2] == 0.5 && chosen[3] == 20);
    REQUIRE(elisa_learn_share_chooser_choose_by(chooser, progress, 7, 0, &silent, &option, 1, chosen, 5) == GIVEN_UP);
    REQUIRE(elisa_learn_share_chooser_close(chooser) == 0 && elisa_learn_regulator_close(regulator) == 0);
    REQUIRE(elisa_learn_curious_close(curious) == 0 && elisa_learn_progress_close(progress) == 0);
}

typedef struct {
    uint64_t progress, curious, regulator, chooser;
    const char *call;
    int asks;
} Learners;

static int is_running(uint64_t learner, const char *call) {
    return strcmp((const char *)elisa_learn_running_call(learner), call) == 0;
}

/* A judge that asks for changes to whatever is running, which are refused, and for what is known, which is answered. */
static int32_t meddling(void *context, uint64_t at, ElisaLearnErrorCourse *course) {
    Learners *all = context;
    const float errors[1] = {1};
    double measures[4], shares[1];
    REQUIRE(course->count > 0 && is_running(all->progress, all->call));
    REQUIRE(elisa_learn_progress_take(all->progress, at, errors, 1) == RUNNING && elisa_learn_progress_close(all->progress) == RUNNING);
    REQUIRE(elisa_learn_regulator_lesson(all->regulator, all->progress, at, errors, 1, shares, 1) == RUNNING);
    REQUIRE(elisa_learn_progress_measure(all->progress, at, measures, 4) == 0 && (uint64_t)measures[3] == course->count);
    all->asks++;
    return 0;
}

static int32_t meddling_with_curiosity(void *context, uint64_t at, ElisaLearnErrorCourse *course) {
    Learners *all = context;
    const double weights[6] = {0, 1, 0, 0, 0, 0}, error = 1;
    double reward = 7, parts[18];
    REQUIRE(is_running(all->curious, all->call) && elisa_learn_curious_close(all->curious) == RUNNING);
    REQUIRE(elisa_learn_curious_weigh(all->curious, weights, 6) == RUNNING && elisa_learn_curious_parts(all->curious, parts, 18) == 0);
    REQUIRE(elisa_learn_curious_reward(all->curious, all->progress, at, &error, 1, NULL, 0, NULL, 0, NULL, 0, NULL, 0, &reward, 1) == RUNNING);
    REQUIRE(reward == 7);
    return meddling(context, at, course);
}

static int32_t meddling_with_shares(void *context, uint64_t at, ElisaLearnErrorCourse *course) {
    Learners *all = context;
    const double situation[4] = {0, 0, 0, 0};
    REQUIRE(is_running(all->regulator, all->call) != is_running(all->chooser, all->call));
    if (is_running(all->regulator, all->call)) REQUIRE(elisa_learn_regulator_close(all->regulator) == RUNNING);
    else REQUIRE(elisa_learn_share_chooser_close(all->chooser) == RUNNING
                 && elisa_learn_share_chooser_report(all->chooser, 0, situation, 4, 1) == RUNNING);
    return meddling(context, at, course);
}

/* A learner that asks its caller something keeps still until the call is over, however that ends. */
static void meanwhile(void) {
    Learners all = {.call = "elisa_learn_curious_reward_by"};
    ElisaLearnCourseJudge judge = {.context = &all, .judged = meddling_with_curiosity};
    const ElisaLearnCourseJudge silent = {.judged = speechless};
    const double weights[6] = {1, 0, 0, 0, 0, 1}, failures[3] = {0.1, 0.01, 2.5}, offered[2] = {0, 1}, error = 1;
    const float errors[3] = {9, 9, 9};
    double reward, shares[3], chosen[5];
    uint32_t verdict, option;
    REQUIRE(elisa_learn_progress_open(0.1, 0.01, 2.5, &all.progress, 1) == 0 && elisa_learn_curious_open(weights, 6, failures, 3, &all.curious, 1) == 0);
    REQUIRE(elisa_learn_regulator_open(0.1, 0, 0.3, 1, 50, &all.regulator, 1) == 0 && elisa_learn_share_chooser_open(offered, 2, 1, 5, &all.chooser, 1) == 0);
    REQUIRE(elisa_learn_progress_take(all.progress, 7, errors, 3) == 0);
#define REWARDED_BY(judge) elisa_learn_curious_reward_by(all.curious, all.progress, 7, &error, 1, NULL, 0, NULL, 0, NULL, 0, NULL, 0, judge, &reward, 1)
    REQUIRE(REWARDED_BY(&judge) == 0 && all.asks > 0 && REWARDED_BY(&silent) == GIVEN_UP && is_running(all.curious, ""));
    judge.judged = meddling_with_shares;
    all.call = "elisa_learn_regulator_observe_by";
    REQUIRE(elisa_learn_regulator_observe_by(all.regulator, all.progress, 7, errors, 3, &judge, shares, 3) == 0);
    all.call = "elisa_learn_regulator_lesson_by";
    REQUIRE(elisa_learn_regulator_lesson_by(all.regulator, all.progress, 7, errors, 3, &judge, shares, 1) == 0);
    all.call = "elisa_learn_regulator_judge_by";
    REQUIRE(elisa_learn_regulator_judge_by(all.regulator, all.progress, 7, &judge, &verdict, 1) == 0);
    all.call = "elisa_learn_share_chooser_choose_by";
    REQUIRE(elisa_learn_share_chooser_choose_by(all.chooser, all.progress, 7, 0, &judge, &option, 1, chosen, 5) == 0);
    judge.judged = meddling;
    all.call = "elisa_learn_progress_judge_by";
    REQUIRE(elisa_learn_progress_judge_by(all.progress, 7, 0.1, 50, &judge, &verdict, 1) == 0);
    REQUIRE(elisa_learn_share_chooser_close(all.chooser) == 0 && elisa_learn_regulator_close(all.regulator) == 0);
    REQUIRE(elisa_learn_curious_close(all.curious) == 0 && elisa_learn_progress_close(all.progress) == 0);
}

/* Learners that the library owns: one record of errors serves curiosity, a regulator and a chooser. */
static void contextual(const char *path) {
    uint64_t progress = 0, curious = 0, regulator = 0, chooser = 0;
    double weights[6] = {1, 0, 0, 1, 0, 0}, failures[3] = {0.1, 0.01, 2.5}, offered[2] = {0, 1};
    REQUIRE(elisa_learn_progress_open(0.1, 0.2, 1, &progress, 1) == SETTING && progress == 0);
    REQUIRE(elisa_learn_progress_open(0.1, 0.01, 2.5, &progress, 1) == 0 && progress != 0);
    REQUIRE(elisa_learn_curious_open(weights, 6, failures, 3, &curious, 1) == 0);
    REQUIRE(elisa_learn_regulator_open(0.1, 0.05, 0.3, 0.2, 50, &regulator, 1) == 0);
    REQUIRE(elisa_learn_share_chooser_open(offered, 2, 1, 5, &chooser, 1) == 0);
    double steps[3] = {0.5, 0.5, 0.5}, rewards[3], parts[18], measures[4], share[1];
    REQUIRE(elisa_learn_curious_reward(curious, progress, 7, steps, 3, NULL, 0, NULL, 0, NULL, 0, NULL, 0, rewards, 3) == 0);
    REQUIRE(rewards[0] == 1 && fabs(rewards[2] - 1 / sqrt(3)) < 1e-12);
    REQUIRE(elisa_learn_curious_reward(curious, progress, 7, steps, 2, NULL, 0, NULL, 0, NULL, 0, NULL, 0, rewards, 3) == SHAPE);
    REQUIRE(elisa_learn_curious_parts(curious, parts, 18) == 0 && parts[3] == rewards[2] && parts[15] == 1);
    REQUIRE(fabs(parts[9] - rewards[0] - rewards[1] - rewards[2]) < 1e-12);
    weights[3] = 0;
    REQUIRE(elisa_learn_curious_weigh(curious, weights, 6) == 0 && elisa_learn_curious_weigh(curious, weights, 5) == SHAPE);
    REQUIRE(elisa_learn_curious_reward(curious, progress, 7, steps, 1, NULL, 0, NULL, 0, NULL, 0, NULL, 0, rewards, 1) == 0 && rewards[0] == 0);
    weights[3] = INFINITY;
    REQUIRE(elisa_learn_curious_weigh(curious, weights, 6) == SETTING);
    weights[3] = 1;
    REQUIRE(elisa_learn_curious_weigh(curious, weights, 6) == 0);
    float low = 0.05f;
    for (int step = 0; step < 300; step++)
        REQUIRE(elisa_learn_regulator_observe(regulator, progress, 9, &low, 1, share, 1) == 0);
    REQUIRE(fabs(share[0] - 0.05) < 1e-9 && elisa_learn_regulator_share(regulator, progress, 9) == share[0]);
    REQUIRE(elisa_learn_regulator_share(regulator, progress, 7) == 1);
    REQUIRE(elisa_learn_regulator_lesson(regulator, progress, 7, &low, 1, share, 1) == 0 && share[0] == 1);
    REQUIRE(elisa_learn_progress_measure(progress, 9, measures, 4) == 0 && measures[3] == 300 && measures[0] == 0);
    REQUIRE(elisa_learn_progress_measure(progress, 8, measures, 4) == 0 && isnan(measures[1]));
    uint64_t seen[2];
    uint32_t verdict;
    REQUIRE(elisa_learn_progress_seen(progress) == 2);
    REQUIRE(elisa_learn_progress_contexts(progress, seen, 2) == 0 && seen[0] == 7 && seen[1] == 9);
    REQUIRE(elisa_learn_progress_judge(progress, 9, 0.1, 50, &verdict, 1) == 0 && verdict == 1);
    uint32_t option = 0;
    double chosen[5];
    for (int turn = 0; turn < 60; turn++) {
        REQUIRE(elisa_learn_share_chooser_choose(chooser, progress, 9, 0, &option, 1, chosen, 5) == 0 && chosen[0] == offered[option]);
        REQUIRE(elisa_learn_share_chooser_report(chooser, option, chosen + 1, 4, chosen[0]) == 0);
    }
    REQUIRE(option == 1);
    REQUIRE(elisa_learn_share_chooser_report(chooser, 2, chosen + 1, 4, 1) == SHAPE);
    /* What a file holds goes on as the learner it was saved from. */
    uint64_t kept = 0;
    double again[1], more[5];
    REQUIRE(elisa_learn_regulator_judge(regulator, progress, 9, &verdict, 1) == 0 && verdict == 1);
    REQUIRE(elisa_learn_regulator_save(regulator, path) == 0 && elisa_learn_regulator_load(path, &kept, 1) == 0);
    REQUIRE(elisa_learn_regulator_share(kept, progress, 9) == elisa_learn_regulator_share(regulator, progress, 9));
    REQUIRE(elisa_learn_regulator_close(kept) == 0);
    REQUIRE(elisa_learn_share_chooser_load(path, &kept, 1) == FORMAT);
    REQUIRE(elisa_learn_share_chooser_save(chooser, path) == 0 && elisa_learn_share_chooser_load(path, &kept, 1) == 0);
    REQUIRE(elisa_learn_share_chooser_choose(kept, progress, 9, 0, &option, 1, more, 5) == 0 && more[0] == 1);
    REQUIRE(elisa_learn_share_chooser_close(kept) == 0);
    REQUIRE(elisa_learn_progress_save(progress, path) == 0 && elisa_learn_progress_load(path, &kept, 1) == 0);
    REQUIRE(elisa_learn_progress_seen(kept) == 2 && elisa_learn_progress_close(kept) == 0);
    REQUIRE(elisa_learn_curious_save(curious, path) == 0 && elisa_learn_curious_load(path, &kept, 1) == 0);
    REQUIRE(elisa_learn_curious_reward(kept, progress, 7, steps, 1, NULL, 0, NULL, 0, NULL, 0, NULL, 0, again, 1) == 0 && fabs(again[0] - 1 / sqrt(5)) < 1e-12);
    REQUIRE(elisa_learn_curious_close(kept) == 0);
    REQUIRE(elisa_learn_share_chooser_close(chooser) == 0 && elisa_learn_regulator_close(regulator) == 0);
    REQUIRE(elisa_learn_curious_close(curious) == 0 && elisa_learn_progress_close(progress) == 0);
    REQUIRE(elisa_learn_progress_close(0) == 0 && elisa_learn_progress_take(0, 1, &low, 1) == SHAPE);
}

/* Which of two critics had better teach: the second one's episodes bring more. */
static void horizons(const char *path) {
    uint64_t horizon = 0, kept = 0;
    uint32_t critic, best;
    double mix[2], earned, again, episodes[2], returns[2], none[3] = {0};
    REQUIRE(elisa_learn_horizon_open(0, 0.9, 1, &horizon, 1) == SETTING && elisa_learn_horizon_open(2, 1.5, 1, &horizon, 1) == SETTING);
    REQUIRE(elisa_learn_horizon_over(none, 3, 0.9, &horizon, 1) == SETTING && horizon == 0);
    REQUIRE(elisa_learn_horizon_open(2, 0.5, 1, &horizon, 1) == 0 && elisa_learn_horizon_critics(horizon) == 2);
    REQUIRE(elisa_learn_horizon_finish(horizon, &earned, 1) == TURN && elisa_learn_horizon_reward(horizon, 1, 1) == TURN);
    for (int episode = 0; episode < 100; episode++) {
        REQUIRE(elisa_learn_horizon_start(horizon, &critic, 1, mix, 2) == 0 && mix[critic] == 1 && mix[1 - critic] == 0);
        REQUIRE(elisa_learn_horizon_reward(horizon, critic, 2) == 0 && elisa_learn_horizon_reward(horizon, 4, 1) == 0);
        REQUIRE(elisa_learn_horizon_finish(horizon, &earned, 1) == 0 && earned == critic + 1);
    }
    REQUIRE(elisa_learn_horizon_best(horizon, &best, 1) == 0 && best == 1);
    REQUIRE(elisa_learn_horizon_results(horizon, episodes, 2, returns, 2) == 0 && episodes[1] > episodes[0]);
    REQUIRE(fabs(returns[0] - 1) < 1e-12 && fabs(returns[1] - 2) < 1e-12);
    REQUIRE(elisa_learn_horizon_results(horizon, episodes, 2, returns, 1) == SHAPE);
    REQUIRE(elisa_learn_horizon_start(horizon, &critic, 1, mix, 1) == SHAPE);
    REQUIRE(elisa_learn_horizon_start(horizon, &critic, 1, mix, 2) == 0 && elisa_learn_horizon_start(horizon, &critic, 1, mix, 2) == TURN);
    REQUIRE(elisa_learn_horizon_reward(horizon, INFINITY, 1) == NONFINITE && elisa_learn_horizon_reward(horizon, 3, 1) == 0);
    REQUIRE(elisa_learn_horizon_save(horizon, path) == 0 && elisa_learn_horizon_load(path, &kept, 1) == 0);
    REQUIRE(elisa_learn_horizon_finish(horizon, &earned, 1) == 0 && elisa_learn_horizon_finish(kept, &again, 1) == 0 && earned == again);
    REQUIRE(elisa_learn_progress_load(path, &kept, 1) == FORMAT);
    REQUIRE(elisa_learn_horizon_close(kept) == 0 && elisa_learn_horizon_close(horizon) == 0);
    REQUIRE(elisa_learn_horizon_close(0) == 0 && elisa_learn_horizon_critics(0) == 0);
}

/* A fair sample of examples of two parts, whose rows belong together. */
static void rehearsed(const char *path) {
    enum { EMPTY = 30 };
    uint64_t widths[2] = {2, 1}, rehearsal = 0;
    float rows[12];
    REQUIRE(elisa_learn_rehearsal_open(0, widths, 2, 1, &rehearsal, 1) == SETTING);
    REQUIRE(elisa_learn_rehearsal_open(5, widths, 2, 1, &rehearsal, 1) == 0);
    REQUIRE(elisa_learn_rehearsal_sample(rehearsal, 4, rows, 12) == EMPTY);
    for (int example = 0; example < 40; example++) {
        float one[3] = {(float)example, (float)-example, (float)(10 * example)};
        REQUIRE(elisa_learn_rehearsal_add(rehearsal, 1, one, 3) == 0);
    }
    REQUIRE(elisa_learn_rehearsal_add(rehearsal, 2, rows, 3) == SHAPE);
    REQUIRE(elisa_learn_rehearsal_count(rehearsal) == 5 && elisa_learn_rehearsal_seen(rehearsal) == 40);
    REQUIRE(elisa_learn_rehearsal_sample(rehearsal, 4, rows, 12) == 0);
    for (int row = 0; row < 4; row++)
        REQUIRE(rows[2 * row + 1] == -rows[2 * row] && rows[8 + row] == 10 * rows[2 * row]);
    uint64_t kept = 0, found[2];
    REQUIRE(elisa_learn_rehearsal_save(rehearsal, path) == 0 && elisa_learn_rehearsal_load(path, &kept, 1) == 0);
    REQUIRE(elisa_learn_rehearsal_parts(kept) == 2 && elisa_learn_rehearsal_widths(kept, found, 2) == 0);
    REQUIRE(found[0] == 2 && found[1] == 1 && elisa_learn_rehearsal_seen(kept) == 40);
    REQUIRE(elisa_learn_rehearsal_close(kept) == 0 && elisa_learn_rehearsal_close(rehearsal) == 0);
}

/* Three rates of learning, of which the second does best. Reports come late, once, and also after the tuner was in a file. */
static void tuners(const char *path) {
    static const uint8_t names[] = "slowfasthasty";
    static const uint64_t ends[3] = {4, 8, 13}, alike[3] = {4, 8, 12};
    ElisaLearnBanditRule rule = {.discount = 1, .cost_limit = INFINITY, .confidence = 1, .kind = OPTIMISTIC};
    ElisaLearnTunerDecision first, second;
    uint64_t tuner = 0, kept = 0;
    uint32_t option = 9, allowed = 2;
    double counts[3], means[3];
    REQUIRE(elisa_learn_tuner_open((const uint8_t *)"fastfastslow", 12, alike, 3, 0, &rule, 5, &tuner, 1) == NAME && tuner == 0);
    REQUIRE(elisa_learn_tuner_open(names, 13, ends, 3, 0, &rule, 5, &tuner, 1) == 0 && elisa_learn_tuner_options(tuner) == 3);
    REQUIRE(elisa_learn_tuner_find(tuner, (const uint8_t *)"fast", 4, &option, 1) == 0 && option == 1);
    REQUIRE(elisa_learn_tuner_find(tuner, (const uint8_t *)"fas", 3, &option, 1) == SHAPE);
    REQUIRE(elisa_learn_tuner_decide(tuner, NULL, 0, NULL, 0, &first) == 0);
    REQUIRE(elisa_learn_tuner_decide(tuner, NULL, 0, &allowed, 1, &second) == 0 && second.option == 2);
    REQUIRE(elisa_learn_tuner_report(tuner, second.ticket, 0, 0) == 0 && elisa_learn_tuner_report(tuner, second.ticket, 0, 0) == REPORTED);
    REQUIRE(elisa_learn_tuner_report(tuner, first.ticket, NAN, 0) == NONFINITE && elisa_learn_tuner_waiting(tuner) == 1);
    REQUIRE(elisa_learn_tuner_save(tuner, path) == 0 && elisa_learn_tuner_load(path, &kept, 1) == 0);
    REQUIRE(elisa_learn_tuner_forget(tuner, first.ticket) == 0 && elisa_learn_tuner_waiting(tuner) == 0);
    REQUIRE(elisa_learn_tuner_report(kept, first.ticket, first.option == 1, 0) == 0);
    for (int step = 0; step < STEPS; step++) {
        REQUIRE(elisa_learn_tuner_decide(kept, NULL, 0, NULL, 0, &first) == 0);
        REQUIRE(elisa_learn_tuner_report(kept, first.ticket, first.option == 1, 0) == 0);
    }
    REQUIRE(elisa_learn_tuner_best(kept, &option, 1) == 0 && option == 1);
    REQUIRE(elisa_learn_tuner_results(kept, counts, 3, means, 3) == 0 && counts[1] > STEPS / 2 && means[1] == 1 && means[0] == 0);
    REQUIRE(counts[0] + counts[1] + counts[2] == STEPS + 2);
    REQUIRE(elisa_learn_tuner_close(tuner) == 0 && elisa_learn_tuner_close(kept) == 0);

    /* A bandit that knows the best option already chooses for a tuner, which has a copy of it. */
    double cells[1024], own[1024];
    const uint64_t size = elisa_learn_bandit_cells(3, 0);
    REQUIRE(size <= 1024 && elisa_learn_bandit_begin(cells, size, 3, 0, &rule, 5) == 0);
    for (uint32_t turn = 0; turn < 300; turn++) REQUIRE(elisa_learn_bandit_learn(cells, size, turn % 3, turn % 3 == 2, 0, NULL, 0) == 0);
    memcpy(own, cells, size * sizeof *own);
    REQUIRE(elisa_learn_tuner_over(names, 8, ends, 2, cells, size, &tuner, 1) == SETTING);
    REQUIRE(elisa_learn_tuner_over(names, 13, ends, 3, cells, size, &tuner, 1) == 0);
    REQUIRE(elisa_learn_tuner_best(tuner, &option, 1) == 0 && option == 2);
    REQUIRE(elisa_learn_tuner_decide(tuner, NULL, 0, NULL, 0, &first) == 0 && first.option == 2);
    REQUIRE(elisa_learn_tuner_report(tuner, first.ticket, 1, 0) == 0 && memcmp(own, cells, size * sizeof *own) == 0);
    REQUIRE(elisa_learn_tuner_close(tuner) == 0);
}

int main(int count, char **values) {
    REQUIRE(count == 2 && elisa_learn_abi_version() == 1);
    REQUIRE(strstr(elisa_learn_status_text(SETTING), "bandit") != NULL);
    bandits(values[1]);
    tables();
    curiosity();
    contextual(values[1]);
    judged();
    meanwhile();
    horizons(values[1]);
    rehearsed(values[1]);
    tuners(values[1]);
    return 0;
}
