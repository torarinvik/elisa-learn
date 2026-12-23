/* Numbers the ways that three actions can turn out, and codes what followed them, through the headers alone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn_predictions.h"

enum { ACTIONS = 3, EVENTS = 6, VALUES = 5, DISTINCT = 5, ROWS = 5 };
enum { SUCCESS, SHAPE = 1, NONFINITE = 2, SETTING = 11, NO_ACTION = 24 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

typedef struct {
    double observations[VALUES], rewards[EVENTS];
    uint64_t widths[EVENTS];
    uint32_t terminals[EVENTS];
    uint64_t values, count;
} Rows;

static ElisaLearnEvents lent(Rows *rows) {
    ElisaLearnEvents events = {0};
    events.observations = rows->observations;
    events.observation_length = rows->values;
    events.widths = (void *)rows->widths;
    events.rewards = rows->rewards;
    events.terminals = rows->terminals;
    events.count = rows->count;
    return events;
}

int main(void) {
    /* The first action leads to (1) or (1, 0); the second to (1, 0) or the end; the third to (1) paid or (). */
    Rows schema = {.observations = {1, 1, 0, 1, 0}, .widths = {1, 2, 2, 0, 0, 0}, .rewards = {0, 0, 0, 1, 1, 0},
                   .terminals = {0, 0, 0, 1, 0, 0}, .values = VALUES, .count = EVENTS};
    uint64_t offered[ACTIONS] = {2, 2, 2}, offsets[ACTIONS + 1], distinct = 0;
    uint32_t columns[EVENTS], allowed[EVENTS], codes[ROWS];
    const uint32_t wanted[EVENTS] = {0, 1, 1, 2, 3, 4};
    ElisaLearnEvents events = lent(&schema);
#define INDEX() elisa_learn_outcomes_index(&events, offered, ACTIONS, offsets, ACTIONS + 1, columns, EVENTS, allowed, EVENTS, &distinct, 1)
    REQUIRE(INDEX() == SUCCESS && distinct == DISTINCT);
    for (size_t place = 0; place < EVENTS; ++place)
        REQUIRE(columns[place] == wanted[place] && allowed[place] == wanted[place] + 1);
    for (uint64_t action = 0; action <= ACTIONS; ++action)
        REQUIRE(offsets[action] == 2 * action);

    /* A negative zero is a zero, and a row without an action may hold anything finite. */
    Rows seen = {.observations = {1, -0.0, 7, 1, 0}, .widths = {2, 0, 1, 0, 2}, .rewards = {-0.0, 1, 3, 0, 0},
                 .terminals = {0, 9, 0, 0, 0}, .values = 5, .count = ROWS};
    uint32_t actions[ROWS] = {1, 2, 0, 3, 2};
    const uint32_t followed[ROWS] = {2, 3, 0, 5, 2};
    ElisaLearnEvents happened = lent(&seen);
#define ENCODE() elisa_learn_outcomes_encode(&events, offered, ACTIONS, actions, ROWS, &happened, codes, ROWS)
    REQUIRE(ENCODE() == SUCCESS && memcmp(codes, followed, sizeof codes) == 0);

    /* Refusals write nothing. */
    memset(codes, 7, sizeof codes);
    actions[0] = 3;
    REQUIRE(ENCODE() == NO_ACTION);
    actions[0] = ACTIONS + 1;
    REQUIRE(ENCODE() == NO_ACTION);
    actions[0] = 1;
    seen.observations[1] = 5;
    REQUIRE(ENCODE() == NO_ACTION);
    seen.observations[1] = NAN;
    REQUIRE(ENCODE() == NONFINITE);
    seen.observations[1] = 0;
    seen.widths[0] = UINT64_MAX;
    REQUIRE(ENCODE() == SHAPE);
    seen.widths[0] = 2;
    for (size_t row = 0; row < ROWS; ++row)
        REQUIRE(codes[row] == 0x07070707);
    distinct = 0;
    schema.rewards[1] = INFINITY;
    REQUIRE(INDEX() == NONFINITE);
    schema.rewards[1] = 0;
    schema.terminals[4] = 0;
    schema.rewards[4] = 0;
    REQUIRE(INDEX() == SETTING);
    schema.rewards[4] = 1;
    offered[0] = 0;
    offered[1] = 4;
    REQUIRE(INDEX() == SETTING);
    offered[1] = 3;
    REQUIRE(INDEX() == SHAPE);
    REQUIRE(distinct == 0);
    return 0;
}
