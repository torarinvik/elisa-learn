/* Teaches an encoder with two heads and a slow copy from C, by a judge of its own, and makes a habit of the ways that worked. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_networks.h"
#include "elisa_learn_predictions.h"
#include "growth.h"

enum { SHAPE = 1, NOT_FINITE = 2, LIMITS = 40, RUNNING = 56, SEEN = 3, CODE = 2, ACTIONS = 3, WORLDS = 2, STEPS = 4, ROWS = (STEPS - 1) * WORLDS };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

typedef struct {
    uint64_t *counts, count_length;
    float *cells;
    uint64_t cell_length;
} Network;

#define NETWORK(one) (one).counts, (one).count_length, (one).cells, (one).cell_length

typedef struct {
    uint64_t encoder;
    int asks;
    double worth;
} Meanwhile;

/* Would like every code to be larger, and may not close the encoder that asks. */
static double larger(void *context, const float *codes, float *signals, uint64_t count) {
    Meanwhile *meanwhile = context;
    REQUIRE(count == STEPS * WORLDS * CODE && codes[0] == codes[0] && signals[0] == 0);
    REQUIRE(elisa_learn_encoder_close(meanwhile->encoder) == RUNNING);
    for (uint64_t place = 0; place < count; place++) {
        signals[place] = 0.5f;
    }
    meanwhile->asks++;
    return meanwhile->worth;
}

static Network made(uint64_t batch, uint64_t inputs, uint64_t outputs, uint64_t seed) {
    const uint64_t widths[2] = {inputs, outputs}, activations[1] = {0}, extras[1] = {0};
    Network one = {.count_length = elisa_learn_network_counts(1)};
    one.counts = calloc(one.count_length, sizeof *one.counts);
    REQUIRE(elisa_learn_network_describe(one.counts, one.count_length, batch, widths, 2, activations, 1, extras, 1, 0) == 0);
    one.cell_length = elisa_learn_network_cells(one.counts, one.count_length);
    one.cells = calloc(one.cell_length, sizeof *one.cells);
    REQUIRE(elisa_learn_network_begin(NETWORK(one), seed) == 0);
    return one;
}

static void let_go(Network one) {
    free(one.counts);
    free(one.cells);
}

static const ElisaLearnCodePace pace = {.dt = 1, .tau_m = 1, .tau_r = 1, .second_decay = 0.999, .epsilon = 1e-8, .threads = 1};

static void encodes(void) {
    const ElisaLearnActionForm form = {.width = ACTIONS, .floor = 0.001};
    const Network encoder = made(WORLDS, SEEN, CODE, 1), slow = made(WORLDS, SEEN, CODE, 1);
    const Network forward = made(WORLDS, CODE + ACTIONS, CODE, 2), inverse = made(WORLDS, 2 * CODE, ACTIONS, 3), none = {0};
    const uint32_t choices[ROWS] = {1, 3, 0, 2, 2, 1}, outside[ROWS] = {4};
    float seen[STEPS * WORLDS * SEEN];
    double losses[3], first = 0;
    Meanwhile meanwhile = {0};
    const ElisaLearnCodeJudge judge = {.context = &meanwhile, .judge = larger};
    for (int place = 0; place < STEPS * WORLDS * SEEN; place++) {
        seen[place] = (float)(place * 7 % 11 - 5) * 0.2f;
    }
#define OPENED(form, decays, length)                                                                                             \
    elisa_learn_encoder_open(&pace, form, 1, 1, NETWORK(encoder), NETWORK(forward), NETWORK(inverse), NETWORK(slow), decays, length, \
                             &meanwhile.encoder, 1)
#define LEARNED(choices, eta, share, judge)                                                                                    \
    elisa_learn_encoder_learn(meanwhile.encoder, NETWORK(encoder), NETWORK(forward), NETWORK(inverse), NETWORK(slow), seen,     \
                              STEPS * WORLDS * SEEN, choices, ROWS, NULL, 0, eta, share, judge, losses, 3)
    const ElisaLearnActionForm wider = {.width = ACTIONS + 1, .floor = 0.001};
    const float decay = 0.5f;
    REQUIRE(OPENED(&wider, NULL, 0) == SHAPE && OPENED(&form, &decay, 1) == LIMITS && meanwhile.encoder == 0);
    REQUIRE(OPENED(&form, NULL, 0) == 0 && meanwhile.encoder != 0);
    const float before = encoder.cells[0];
    float *untouched = malloc(encoder.cell_length * sizeof *untouched);
    REQUIRE(LEARNED(outside, 0.05, 0.1, NULL) != 0 && LEARNED(choices, 0.05, 2, NULL) == LIMITS);
    REQUIRE(encoder.cells[0] == before);
    for (int lesson = 0; lesson < 300; lesson++) {
        REQUIRE(LEARNED(choices, 0.05, 0.1, NULL) == 0 && losses[0] == 0);
        first = lesson == 0 ? losses[1] + losses[2] : first;
    }
    REQUIRE(losses[1] + losses[2] < 0.9 * first && encoder.cells[0] != before && slow.cells[0] != before);
    meanwhile.worth = 0.25;
    REQUIRE(LEARNED(choices, 0.05, 0.1, &judge) == 0 && losses[0] == 0.25 && meanwhile.asks == 1);
    /* No weight moves where the judge has no number to say. */
    uint64_t place, bias[2];
    REQUIRE(elisa_learn_network_place(encoder.counts, encoder.count_length, 0, 0, bias, 2) == 0);
    memcpy(untouched, encoder.cells + bias[0], bias[1] * sizeof *untouched);
    meanwhile.worth = NAN;
    REQUIRE(LEARNED(choices, 0.05, 0.1, &judge) == NOT_FINITE && meanwhile.asks == 2);
    for (place = 0; place < bias[1]; place++) {
        REQUIRE(encoder.cells[bias[0] + place] == untouched[place]);
    }
    REQUIRE(elisa_learn_encoder_close(meanwhile.encoder) == 0 && elisa_learn_encoder_close(0) == 0);
    /* An encoder may do without heads and without a slow copy, and is then taught by its judge alone. */
    REQUIRE(elisa_learn_encoder_open(&pace, &form, 1, 1, NETWORK(encoder), NETWORK(none), NETWORK(none), NETWORK(none), &decay, 1, &meanwhile.encoder, 1) == 0);
    meanwhile.worth = 1;
    REQUIRE(elisa_learn_encoder_learn(meanwhile.encoder, NETWORK(encoder), NETWORK(none), NETWORK(none), NETWORK(none), seen, STEPS * WORLDS * SEEN,
                                      choices, ROWS, NULL, 0, 0.05, 0, &judge, losses, 3) == 0);
    REQUIRE(losses[0] == 1 && losses[1] == 0 && losses[2] == 0 && elisa_learn_encoder_close(meanwhile.encoder) == 0);
    free(untouched);
    let_go(encoder), let_go(slow), let_go(forward), let_go(inverse);
}

/* On a line, a way to the right is made by going right, and one to the left by going left. */
static void makes_a_habit(void) {
    enum { RIGHT = 2, LEFT = 1, LONG = 4 };
    const ElisaLearnActionForm form = {.width = 2, .floor = 0.001};
    const Network network = made(1, 2, 2, 4);
    const float up[LONG + 1] = {-1, -0.5f, 0, 0.5f, 1}, down[LONG + 1] = {1, 0.5f, 0, -0.5f, -1};
    const uint32_t right[LONG] = {RIGHT, RIGHT, RIGHT, RIGHT}, left[LONG] = {LEFT, LEFT, LEFT, LEFT};
    const float here[2] = {0, 0}, there[2] = {1, -1};
    uint32_t chosen[2] = {0, 0};
    uint64_t habit = 0;
    double loss = 0;
#define PRACTISED(way, done, horizon, eta) elisa_learn_habit_practise(habit, NETWORK(network), way, LONG + 1, done, LONG, NULL, 0, horizon, eta, &loss, 1)
    REQUIRE(elisa_learn_habit_open(&pace, &form, 2, NETWORK(network), NULL, 0, &habit, 1) == SHAPE && habit == 0);
    REQUIRE(elisa_learn_habit_open(&pace, &form, 1, NETWORK(network), NULL, 0, &habit, 1) == 0 && habit != 0);
    REQUIRE(PRACTISED(up, right, 0, 0.1) == LIMITS && PRACTISED(up, right, 4, NAN) == LIMITS && loss == 0);
    for (int turn = 0; turn < 300; turn++) {
        REQUIRE(PRACTISED(up, right, 4, 0.2) == 0 && PRACTISED(down, left, 4, 0.2) == 0);
    }
    REQUIRE(loss > 0 && loss < 0.3);
    REQUIRE(elisa_learn_habit_choose(habit, NETWORK(network), here, 2, there, 2, chosen, 2, NULL, 0) == 0);
    REQUIRE(chosen[0] == RIGHT && chosen[1] == LEFT);
    REQUIRE(elisa_learn_habit_choose(habit, NETWORK(network), here, 2, there, 1, chosen, 2, NULL, 0) == SHAPE);
    REQUIRE(elisa_learn_habit_choose(habit, NETWORK(network), here, 2, there, 2, chosen, 1, NULL, 0) == SHAPE);
    REQUIRE(elisa_learn_habit_close(habit) == 0 && elisa_learn_habit_close(0) == 0);
    let_go(network);
}

typedef struct {
    Network encoder, forward, inverse, habits;
    uint64_t codes, habit;
} Learners;

static void encodes_once(void *context, int number) {
    const Learners *own = context;
    static const float seen[STEPS * WORLDS * SEEN] = {0.5f, -1, 0.2f, 1, 0, -0.4f, 0.3f};
    static const uint32_t choices[ROWS] = {1, 3, 0, 2, 2, 1};
    const Network none = {0};
    double losses[3];
    (void)number;
    REQUIRE(elisa_learn_encoder_learn(own->codes, NETWORK(own->encoder), NETWORK(own->forward), NETWORK(own->inverse), NETWORK(none), seen,
                                      STEPS * WORLDS * SEEN, choices, ROWS, NULL, 0, 0.001, 0, NULL, losses, 3) == 0);
}

static void practises_once(void *context, int number) {
    const Learners *own = context;
    static const float way[5] = {-1, -0.5f, 0, 0.5f, 1};
    static const uint32_t done[4] = {2, 2, 2, 2};
    double loss;
    (void)number;
    REQUIRE(elisa_learn_habit_practise(own->habit, NETWORK(own->habits), way, 5, done, 4, NULL, 0, 4, 0.001, &loss, 1) == 0);
}

static void learns_for_long(void) {
    const ElisaLearnActionForm form = {.width = ACTIONS, .floor = 0.001}, two = {.width = 2, .floor = 0.001};
    const Network none = {0};
    Learners own = {made(WORLDS, SEEN, CODE, 1), made(WORLDS, CODE + ACTIONS, CODE, 2), made(WORLDS, 2 * CODE, ACTIONS, 3), made(1, 2, 2, 4), 0, 0};
    REQUIRE(elisa_learn_encoder_open(&pace, &form, 1, 1, NETWORK(own.encoder), NETWORK(own.forward), NETWORK(own.inverse), NETWORK(none), NULL, 0,
                                     &own.codes, 1) == 0);
    REQUIRE(elisa_learn_habit_open(&pace, &two, 1, NETWORK(own.habits), NULL, 0, &own.habit, 1) == 0);
    REQUIRE(stays_small("encoder", encodes_once, &own) && stays_small("habit", practises_once, &own));
    REQUIRE(elisa_learn_encoder_close(own.codes) == 0 && elisa_learn_habit_close(own.habit) == 0);
    let_go(own.encoder), let_go(own.forward), let_go(own.inverse), let_go(own.habits);
}

int main(void) {
    encodes();
    makes_a_habit();
    learns_for_long();
    return 0;
}
