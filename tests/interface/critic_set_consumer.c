/* Names critics from C, shares out what two streams paid in two environments, and gets the critics back from a file. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn_policies.h"

enum { SHAPE = 1, NOT_FINITE = 2, FORMAT = 7, STORAGE = 6, NAME = 35, LIMITS = 40 };
enum { CRITICS = 3, STREAMS = 2, ROOMS = 2 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

static const char *path = "build/library_test/critics";
static uint8_t names[] = "rewardnearcurious", streams[] = "tasktasknovelty";
static uint64_t name_ends[CRITICS] = {6, 10, 17}, stream_ends[CRITICS] = {4, 8, 15};
static double settings[4 * CRITICS] = {0.95, 0.9, 0.05, 1, 0.5, 0.8, 0.1, 0, 0.9, 0.7, 0.2, 0.25};

static int32_t opened(uint64_t *critics) {
    return elisa_learn_critics_open(names, 17, name_ends, CRITICS, streams, 15, stream_ends, CRITICS, settings, 4 * CRITICS, critics, 1);
}

static void refuses(void) {
    uint64_t none = 0, twice[CRITICS] = {4, 8, 11}, other = 0;
    settings[0] = 1.5;
    REQUIRE(opened(&none) == LIMITS && none == 0);
    settings[0] = 0.95;
    REQUIRE(elisa_learn_critics_open((uint8_t *)"nearnearfar", 11, twice, CRITICS, streams, 15, stream_ends, CRITICS, settings,
                                     4 * CRITICS, &none, 1) == NAME);
    REQUIRE(elisa_learn_critics_open(names, 17, name_ends, CRITICS, streams, 15, stream_ends, CRITICS, settings, 7, &none, 1) == SHAPE);
    REQUIRE(elisa_learn_critics_load("build/library_test/no_critics", &other, 1) == STORAGE && other == 0);
    REQUIRE(elisa_learn_critics_count(0) == 0 && elisa_learn_critics_close(0) == 0);
}

static void knows(uint64_t critics) {
    uint64_t place = 9, lent[4];
    REQUIRE(elisa_learn_critics_count(critics) == CRITICS && elisa_learn_critics_streams(critics) == STREAMS);
    REQUIRE(elisa_learn_critics_find(critics, (uint8_t *)"curious", 7, &place, 1) == 0 && place == 2);
    REQUIRE(elisa_learn_critics_stream(critics, (uint8_t *)"novelty", 7, &place, 1) == 0 && place == 1);
    REQUIRE(elisa_learn_critics_find(critics, (uint8_t *)"novelty", 7, &place, 1) == SHAPE && place == 1);
    REQUIRE(elisa_learn_critics_lend(critics, lent, 4) == 0 && lent[1] == 4 * CRITICS && lent[3] == CRITICS);
    REQUIRE(memcmp((double *)(uintptr_t)lent[0], settings, sizeof settings) == 0 && ((uint32_t *)(uintptr_t)lent[2])[2] == 1);
}

static void shares(uint64_t critics) {
    double paid[ROOMS * STREAMS] = {1, 0.25, -2, 0.5}, rewards[ROOMS * CRITICS] = {0};
    const double wanted[ROOMS * CRITICS] = {1, 1, 0.25, -2, -2, 0.5};
    REQUIRE(elisa_learn_critics_share_out(critics, paid, 4, rewards, 6) == 0 && memcmp(rewards, wanted, sizeof wanted) == 0);
    paid[3] = INFINITY;
    REQUIRE(elisa_learn_critics_share_out(critics, paid, 4, rewards, 6) == NOT_FINITE && memcmp(rewards, wanted, sizeof wanted) == 0);
    REQUIRE(elisa_learn_critics_share_out(critics, paid, 2, rewards, 6) == SHAPE);
}

int main(void) {
    uint64_t critics = 0, again = 0;
    refuses();
    REQUIRE(opened(&critics) == 0 && critics != 0);
    knows(critics);
    shares(critics);
    REQUIRE(elisa_learn_critics_save(critics, path) == 0 && elisa_learn_critics_close(critics) == 0);
    REQUIRE(elisa_learn_critics_load(path, &again, 1) == 0);
    knows(again);
    shares(again);
    REQUIRE(elisa_learn_critics_close(again) == 0);
    FILE *file = fopen(path, "ab");
    REQUIRE(file != NULL && fputc(1, file) == 1 && fclose(file) == 0);
    REQUIRE(elisa_learn_critics_load(path, &again, 1) == FORMAT);
    return 0;
}
