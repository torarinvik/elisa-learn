/* Lets learners take turns in two environments, through the generated header alone. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn_mixtures.h"

enum { LEARNERS = 4, ENVIRONMENTS = 2, USAGE = 4 + LEARNERS };
enum { SHAPE = 1, SETTING = 11 };
/* How each learner spends the time it does not act. */
enum { FREEZE, RESET, DECAY, SLOW };
/* What one that sleeps is to do after a step. */
enum { LEARN = 1, WATCH = 2 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

/* What the learners of a team were asked: how often each of the first two acted, and what taught them. */
typedef struct Asked {
    uint32_t next, chosen[3];
    double paid[3];
    int refuses;
} Asked;

static int32_t choose(void *context, uint64_t learner, uint64_t environment, const uint32_t *menu, uint64_t count, uint32_t fresh, uint32_t *action) {
    Asked *asked = context;
    (void)environment, (void)fresh;
    asked->chosen[learner] += 1;
    *action = learner < 2 ? 7 : count > 0 ? menu[0] : asked->next;
    return asked->refuses;
}

static int32_t reward(void *context, uint64_t learner, uint64_t environment, double cost, double elapsed, uint32_t ended, double *error) {
    (void)environment, (void)elapsed, (void)ended;
    ((Asked *)context)->paid[learner] += 1 - cost;
    *error = 0.5;
    return 0;
}

static int32_t learn(void *context, uint64_t learner, uint64_t teacher, uint64_t environment, double elapsed, uint32_t ended) {
    (void)environment, (void)elapsed, (void)ended;
    ((Asked *)context)->paid[learner] += 100 * (double)teacher;
    return 0;
}

static int32_t nothing(void *context, uint64_t learner, uint64_t environment) {
    (void)context, (void)learner, (void)environment;
    return 0;
}

static int32_t keep(void *context, uint64_t learner, uint64_t environment, double share) {
    (void)context, (void)learner, (void)environment;
    return share == 1;
}

static double fading(void *context, uint64_t learner) {
    (void)context, (void)learner;
    return 0.9;
}

static void teams(void) {
    const uint32_t ways[2] = {FREEZE, RESET};
    const double prices[2] = {0, 0.25};
    Asked asked = {.next = 0};
    const ElisaLearnLearners learners = {&asked, choose, reward, learn, nothing, nothing, keep, fading, nothing, 1, 0};
    size_t length = elisa_learn_teams_cells(2, 1);
    double *cells = calloc(length, sizeof *cells), *again = calloc(length, sizeof *again), error = 0;
    uint32_t chosen[2];
    uint64_t saved = 0;
    REQUIRE(elisa_learn_teams_acting(cells, length, 0) == -1);
    REQUIRE(elisa_learn_teams_begin(cells, length, ways, 2, prices, 2, 1, 2, 2) == 0);
    REQUIRE(elisa_learn_teams_acting(cells, length, 0) == 2);
    REQUIRE(elisa_learn_teams_reward(cells, length, 0, 1, 0, (ElisaLearnLearners *)&learners, &error, 1) == 30);
    REQUIRE(elisa_learn_teams_choose(cells, length, 0, (ElisaLearnLearners *)&learners, chosen, 2) == 0 && chosen[0] == 0 && chosen[1] == 7);
    REQUIRE(elisa_learn_teams_reward(cells, length, 0, 1, 0, (ElisaLearnLearners *)&learners, &error, 1) == 0 && error == 0.5);
    asked.next = 1;
    REQUIRE(elisa_learn_teams_choose(cells, length, 0, (ElisaLearnLearners *)&learners, chosen, 2) == 0 && chosen[0] == 1);
    REQUIRE(elisa_learn_teams_acting(cells, length, 0) == 1);
    REQUIRE(elisa_learn_teams_reward(cells, length, 0, 1, 0, (ElisaLearnLearners *)&learners, &error, 1) == 0);
    /* The second expert taught the first, which had gone to sleep, and cost the router a quarter. */
    REQUIRE(asked.paid[0] == 101 && asked.paid[1] == 1 && asked.paid[2] == 1.75 && asked.chosen[2] == 2);
    REQUIRE(elisa_learn_teams_save(cells, length, "build/teams.checkpoint") == 0);
    REQUIRE(elisa_learn_teams_saved("build/teams.checkpoint", &saved, 1) == 0 && saved == length);
    REQUIRE(elisa_learn_teams_load(again, length, "build/teams.checkpoint") == 0 && memcmp(again, cells, length * sizeof *cells) == 0);
    REQUIRE(elisa_learn_teams_keep(cells, length, 0, 0.5, (ElisaLearnLearners *)&learners) == 0);
    REQUIRE(elisa_learn_teams_keep(cells, length, 0, 1, (ElisaLearnLearners *)&learners) == 5);
    REQUIRE(elisa_learn_teams_watch(cells, length, 0, (ElisaLearnLearners *)&learners) == 0);
    REQUIRE(elisa_learn_teams_learn(cells, length, 0, 1, 0, (ElisaLearnLearners *)&learners) == 0 && asked.paid[1] == 301);
    REQUIRE(elisa_learn_teams_rest(cells, length, 0, (ElisaLearnLearners *)&learners) == 0 && elisa_learn_teams_acting(cells, length, 0) == 2);
    asked.refuses = 1;
    REQUIRE(elisa_learn_teams_choose(cells, length, 0, (ElisaLearnLearners *)&learners, chosen, 2) == 5);
    free(cells);
    free(again);
}

/* Teams by their numbers hold the cells that a program would. */
static void owned_teams(void) {
    const uint32_t ways[2] = {FREEZE, RESET};
    const double prices[2] = {0, 0.25};
    Asked asked = {.next = 1};
    const ElisaLearnLearners learners = {&asked, choose, reward, learn, nothing, nothing, keep, fading, nothing, 1, 0};
    const size_t length = elisa_learn_teams_cells(2, 1);
    double *cells = calloc(length, sizeof *cells);
    uint32_t chosen[2];
    uint64_t numbers[3] = {0}, found[2], again[2];
    REQUIRE(cells != NULL && elisa_learn_teams_begin(cells, length, ways, 2, prices, 2, 1, 2, 2) == 0);
    REQUIRE(elisa_learn_owned_team_open(ways, 2, prices, 1, 1, 2, 2, numbers, 1) == SHAPE);
    REQUIRE(elisa_learn_owned_team_open(ways, 2, prices, 2, 1, 0, 2, numbers, 1) == SETTING && numbers[0] == 0);
    REQUIRE(elisa_learn_owned_team_open(ways, 2, prices, 2, 1, 2, 2, numbers, 1) == 0);
    REQUIRE(elisa_learn_owned_team_lend(numbers[0], found, 2) == 0 && found[1] == length);
    double *own = (double *)(uintptr_t)found[0];
    REQUIRE(memcmp(own, cells, length * sizeof *cells) == 0);
    REQUIRE(elisa_learn_teams_choose(own, length, 0, (ElisaLearnLearners *)&learners, chosen, 2) == 0 && chosen[0] == 1);
    REQUIRE(elisa_learn_owned_team_save(numbers[0], "build/teams.checkpoint") == 0);
    REQUIRE(elisa_learn_owned_team_load("build/teams.checkpoint", &numbers[1], 1) == 0);
    REQUIRE(elisa_learn_owned_team_over(own, length, &numbers[2], 1) == 0);
    for (int place = 1; place < 3; place++) {
        REQUIRE(elisa_learn_owned_team_lend(numbers[place], again, 2) == 0 && again[1] == length && again[0] != found[0]);
        REQUIRE(memcmp((const double *)(uintptr_t)again[0], own, length * sizeof *own) == 0);
    }
    REQUIRE(elisa_learn_owned_team_over(own, length - 1, again, 1) == SHAPE);
    REQUIRE(elisa_learn_owned_team_load("build/no_such_team", again, 1) == 6);
    for (int place = 0; place < 3; place++) REQUIRE(elisa_learn_owned_team_close(numbers[place]) == 0);
    free(cells);
}

int main(void) {
    teams();
    owned_teams();
    const uint32_t ways[LEARNERS] = {FREEZE, RESET, DECAY, SLOW}, unknown[LEARNERS] = {FREEZE, RESET, DECAY, 4};
    const double fading[LEARNERS] = {0.9, 0.9, 0.9, 0.9};
    size_t length = elisa_learn_turns_cells(LEARNERS, ENVIRONMENTS);
    double *cells = calloc(length, sizeof *cells), *before = calloc(length, sizeof *cells), keep;
    uint32_t calls[LEARNERS], resting;
    REQUIRE(elisa_learn_turns_begin(cells, length - 1, ways, LEARNERS, ENVIRONMENTS, 2, 2) == SHAPE);
    REQUIRE(elisa_learn_turns_begin(cells, length, unknown, LEARNERS, ENVIRONMENTS, 2, 2) == SETTING);
    REQUIRE(elisa_learn_turns_begin(cells, length, ways, LEARNERS, ENVIRONMENTS, 0, 2) == SETTING);
    REQUIRE(elisa_learn_turns_begin(cells, length, ways, LEARNERS, ENVIRONMENTS, 2, 2) == 0);

    /* Every learner acts once, the last one first. Those before it learn from what comes, and the slow one looks at
       every other step. */
    for (uint32_t turn = 0; turn < LEARNERS; turn++) {
        uint32_t learner = LEARNERS - 1 - turn;
        REQUIRE(elisa_learn_turns_take(cells, length, 1, learner, &keep, 1, &resting, 1) == 0 && keep == 1);
        REQUIRE(resting == learner + 1 && elisa_learn_turns_acting(cells, length, 1) == learner);
        REQUIRE(elisa_learn_turns_pass(cells, length, 1, 1, 0, fading, LEARNERS, calls, LEARNERS) == 0);
        for (uint32_t other = 0; other < LEARNERS; other++) {
            uint32_t looks = other == SLOW && turn == 2 ? WATCH : 0;
            REQUIRE(calls[other] == (other <= learner ? 0u : LEARN | looks));
        }
    }
    REQUIRE(elisa_learn_turns_acting(cells, length, 0) == LEARNERS);

    /* The third has slept for two steps, half of its activity is left, and the second starts at rest. */
    REQUIRE(elisa_learn_turns_take(cells, length, 1, DECAY, &keep, 1, &resting, 1) == 0 && keep == 0.5 && resting == 0);
    REQUIRE(elisa_learn_turns_take(cells, length, 1, RESET, &keep, 1, &resting, 1) == 0 && keep == 0 && resting == DECAY);
    REQUIRE(elisa_learn_turns_take(cells, length, 1, RESET, &keep, 1, &resting, 1) == 0 && keep == 1 && resting == LEARNERS);
    REQUIRE(cells[USAGE + FREEZE] == 1 && cells[USAGE + RESET] == 3 && cells[USAGE + DECAY] == 2);

    /* Refused calls change nothing. */
    memcpy(before, cells, length * sizeof *cells);
    REQUIRE(elisa_learn_turns_take(cells, length, ENVIRONMENTS, 0, &keep, 1, &resting, 1) == SHAPE);
    REQUIRE(elisa_learn_turns_take(cells, length, 0, LEARNERS, &keep, 1, &resting, 1) == SHAPE);
    REQUIRE(elisa_learn_turns_pass(cells, length, 1, 1, 0, fading, LEARNERS - 1, calls, LEARNERS) == SHAPE);
    REQUIRE(memcmp(before, cells, length * sizeof *cells) == 0);

    /* Traces that have faded teach no more, but the end of an episode reaches everybody and wakes them all. */
    REQUIRE(elisa_learn_turns_pass(cells, length, 1, 100, 0, fading, LEARNERS, calls, LEARNERS) == 0 && calls[FREEZE] == 0);
    REQUIRE(elisa_learn_turns_pass(cells, length, 1, 1, 1, fading, LEARNERS, calls, LEARNERS) == 0 && calls[FREEZE] == LEARN);
    REQUIRE(elisa_learn_turns_acting(cells, length, 1) == LEARNERS);
    REQUIRE(elisa_learn_turns_take(cells, length, 1, RESET, &keep, 1, &resting, 1) == 0 && keep == 1);

    /* An episode left to another team goes by there. */
    REQUIRE(elisa_learn_turns_leave(cells, length, 1) == 0 && elisa_learn_turns_acting(cells, length, 1) == LEARNERS);
    REQUIRE(elisa_learn_turns_pass_over(cells, length, 1, 1, 0) == 0);
    REQUIRE(elisa_learn_turns_take(cells, length, 1, RESET, &keep, 1, &resting, 1) == 0 && keep == 0);
    free(cells);
    free(before);
    return 0;
}
