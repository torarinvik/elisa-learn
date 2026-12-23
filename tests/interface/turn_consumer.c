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

int main(void) {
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
