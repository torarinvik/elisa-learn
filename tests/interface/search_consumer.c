/* Searches ahead with the headers alone: along a line of cells, and through imagined steps of a predictor. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_networks.h"
#include "elisa_learn_predictions.h"

enum { ROOM = 64, WIDTH = 2, ACTIONS = 2, GOAL = 4, FEATURES = 2, HIDDEN = 5, NEURONS = HIDDEN + FEATURES * ACTIONS };
enum { SHAPE = 1, NONFINITE = 2, SETTING = 11, FULL = 23 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

typedef struct {
    uint64_t *counts, room;
    double *scores;
    size_t length;
} Search;

#define WHOLE(search) (search).counts, (search).length, (search).scores, (size_t)(search).room + 1

static Search lent(uint64_t room) {
    Search search = {NULL, room, NULL, (size_t)elisa_learn_search_counts(room)};
    search.counts = calloc(search.length, sizeof *search.counts);
    search.scores = calloc((size_t)room + 1, sizeof *search.scores);
    REQUIRE(search.counts != NULL && search.scores != NULL);
    return search;
}

static void ended(Search search) {
    free(search.counts);
    free(search.scores);
}

/* Left and right along five cells, from the first to the last. Going back never helps, so the queue finds the shortest way. */
static void line(uint64_t room, int queueing, uint64_t outcome[4]) {
    uint64_t followed[WIDTH] = {0}, cells[ROOM + 1] = {0}, parents[WIDTH * ACTIONS], states[WIDTH * ACTIONS], count = 1;
    double scores[WIDTH * ACTIONS];
    uint32_t finished[WIDTH * ACTIONS];
    Search search = lent(room);
    REQUIRE(elisa_learn_search_begin(WHOLE(search), queueing, WIDTH, 6, ROOM, room) == 0);
    outcome[2] = 0;
    while (count != 0) {
        size_t offered = 0;
        for (size_t branch = 0; branch < count; ++branch)
            for (uint64_t action = 0; action < ACTIONS; ++action, ++offered) {
                const uint64_t cell = cells[followed[branch]];
                parents[offered] = followed[branch];
                states[offered] = action ? (cell < GOAL ? cell + 1 : GOAL) : (cell ? cell - 1 : 0);
                scores[offered] = -(double)(GOAL - states[offered]);
                finished[offered] = states[offered] == GOAL;
                cells[outcome[2] + offered + 1] = states[offered];
            }
        int status = elisa_learn_search_offer(WHOLE(search), parents, offered, scores, offered, finished, offered, states, offered,
                                              followed, WIDTH, outcome, 4);
        if (status == FULL) {
            Search larger = lent(2 * search.room);
            REQUIRE(elisa_learn_search_move(WHOLE(search), WHOLE(larger), larger.room) == 0);
            ended(search);
            search = larger;
            continue;
        }
        REQUIRE(status == 0);
        count = outcome[0];
    }
    REQUIRE(cells[outcome[1]] == GOAL);
    ended(search);
}

static void refusals(void) {
    uint64_t parents[3] = {0, 0, 0}, states[3] = {1, 2, 3}, chosen[WIDTH], outcome[4];
    uint32_t finished[3] = {0, 0, 0};
    double scores[3] = {1, 2, NAN};
    Search search = lent(4);
#define OFFER(count, given) \
    elisa_learn_search_offer(WHOLE(search), parents, count, scores, count, finished, count, states, given, chosen, WIDTH, outcome, 4)
    REQUIRE(elisa_learn_search_counts(0) == 0);
    REQUIRE(elisa_learn_search_begin(WHOLE(search), 1, 0, 1, 5, 4) == SETTING);
    REQUIRE(elisa_learn_search_begin(WHOLE(search), 1, WIDTH, 1, 5, 3) == SHAPE);
    REQUIRE(elisa_learn_search_begin(WHOLE(search), 1, WIDTH, 1, 5, 4) == 0);
    REQUIRE(OFFER(3, 3) == NONFINITE && OFFER(2, 0) == SHAPE);
    parents[0] = 1;
    REQUIRE(OFFER(2, 2) == SHAPE);
    parents[0] = 0;
    states[0] = 5;
    REQUIRE(OFFER(2, 2) == SHAPE);
    states[0] = 1;
    scores[2] = 0;
    /* One step is all a branch may have, so nothing is left to follow. */
    REQUIRE(OFFER(3, 3) == 0 && outcome[0] == 0 && outcome[1] == 2 && outcome[2] == 3);
    REQUIRE(OFFER(2, 2) == FULL && OFFER(3, 3) == SETTING);
    parents[0] = 1;
    REQUIRE(OFFER(1, 1) == SHAPE);
    ended(search);
}

/* Follow the best branches of an untrained predictor, and take the actions found: the network gets where the plan said. */
static void imagined(void) {
    const uint64_t widths[2] = {FEATURES, HIDDEN};
    ElisaLearnSuccessorRule rule = {.dt = 0.1, .tau_m = 0.3, .tau_r = 0.2};
    enum { DEPTH = 3, MOST = 1 + ACTIONS + (DEPTH - 1) * WIDTH * ACTIONS };
    static float states[MOST][NEURONS], rates[MOST][FEATURES * ACTIONS];
    static double features[MOST][FEATURES];
    uint64_t counts[12], taken[MOST] = {0}, from[MOST] = {0}, chosen[WIDTH] = {0}, outcome[4] = {1, 0, 0, 0};
    float seen[FEATURES] = {0.5f, -0.25f};
    Search search = lent(ROOM);
    REQUIRE(elisa_learn_successor_describe(counts, 12, 1, widths, 2, FEATURES * ACTIONS, 0) == 0);
    const size_t size = (size_t)elisa_learn_network_cells(counts, 12);
    float *cells = calloc(size, sizeof *cells);
    REQUIRE(cells != NULL && elisa_learn_successor_begin(counts, 12, cells, size, 0.1, 3) == 0);
    REQUIRE(elisa_learn_successor_observe(counts, 12, cells, size, &rule, seen, FEATURES) == 0);
    REQUIRE(elisa_learn_successor_state(counts, 12, cells, size, states[0], NEURONS) == 0);
    REQUIRE(elisa_learn_search_begin(WHOLE(search), 0, WIDTH, DEPTH, ROOM, ROOM) == 0);
    memset(rates, 0, sizeof rates);
    while (outcome[0] != 0) {
        uint64_t parents[WIDTH * ACTIONS];
        double scores[WIDTH * ACTIONS];
        uint32_t finished[WIDTH * ACTIONS] = {0};
        size_t offered = 0;
        for (size_t branch = 0; branch < outcome[0]; ++branch) {
            const uint64_t parent = chosen[branch];
            if (parent != 0) {
                float input[FEATURES] = {(float)features[parent][0], (float)features[parent][1]};
                REQUIRE(elisa_learn_successor_imagine(counts, 12, cells, size, &rule, states[parent], NEURONS, input, FEATURES,
                                                      states[parent], NEURONS, NULL, 0, rates[parent], FEATURES * ACTIONS) == 0);
            }
            for (uint64_t action = 0; action < ACTIONS; ++action, ++offered) {
                const uint64_t number = outcome[2] + offered + 1;
                parents[offered] = from[number] = parent;
                taken[number] = action;
                memcpy(states[number], states[parent], sizeof states[number]);
                for (size_t feature = 0; feature < FEATURES; ++feature)
                    features[number][feature] = rates[parent][action * FEATURES + feature];
                scores[offered] = features[number][0] - features[number][1];
            }
        }
        REQUIRE(elisa_learn_search_offer(WHOLE(search), parents, offered, scores, offered, finished, offered, NULL, 0, chosen, WIDTH,
                                         outcome, 4) == 0);
    }
    REQUIRE(outcome[2] == MOST - 1 && outcome[3] == 2 * WIDTH && outcome[1] > ACTIONS + WIDTH * ACTIONS);
    REQUIRE(from[outcome[1]] != 0 && taken[outcome[1]] < ACTIONS);
    free(cells);
    ended(search);
}

int main(void) {
    uint64_t roomy[4], grown[4];
    line(ROOM, 1, roomy);
    line(4, 1, grown);
    REQUIRE(memcmp(roomy, grown, sizeof roomy) == 0 && roomy[2] == 8 && roomy[3] == 3);
    line(ROOM, 0, roomy);
    line(4, 0, grown);
    REQUIRE(memcmp(roomy, grown, sizeof roomy) == 0);
    refusals();
    imagined();
    puts("searches: success");
    return 0;
}
