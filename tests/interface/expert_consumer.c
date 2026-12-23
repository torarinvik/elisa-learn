/* A router over a linear network and a whole mixture, taught a step of learning at a time and by many batches in one
   call, through the generated headers alone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_mixtures.h"
#include "elisa_learn_networks.h"

enum { ROWS = 24, BATCH = 10, INPUTS = 2, OUTPUTS = 1, HIDDEN = 8, LESSONS = 1200, USAGE = 9, NESTED = 6 };
enum { SHAPE = 1, SETTING = 11, UNANSWERED = 30, ASLEEP = 50, WAITING = 51 };
/* What a route asks for. */
enum { UPDATE = 1, EXPLORE = 2, INPUT_SIGNALS = 4 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

static const ElisaLearnMixtureStep ADAM = {.eta = 0.01, .momentum = 0.9, .second_decay = 0.999, .epsilon = 1e-8, .adam = 1};

/* The arrays of a mixture as the functions of one take them. */
#define WHOLE(m)                                                                                                         \
    (uint64_t *)(m).router.counts, (m).router.count_length, (m).router.cells, (m).router.cell_length,                   \
        (uint64_t *)(m).experts.counts, (m).experts.count_length, (m).experts.cells, (m).experts.cell_length, (m).state, \
        (m).state_length, (m).choices, (m).choice_length, (m).cells, (m).cell_length

/* An even draw from -1 up to 1. */
static float noise(uint32_t *state) {
    *state = *state * 1664525u + 1013904223u;
    return (float)(*state / 2147483648.0 - 1.0);
}

static void *numbers(size_t count, size_t size) {
    void *found = calloc(count ? count : 1, size);
    REQUIRE(found != NULL);
    return found;
}

/* State, choices and cells for a mixture whose networks are described, with room for so many rows. */
static void given_room(ElisaLearnMixture *m, uint64_t kept, uint64_t rows) {
    uint64_t lengths[3];
    REQUIRE(elisa_learn_mixtures_room((uint64_t *)m->router.counts, m->router.count_length, (uint64_t *)m->experts.counts,
                                      m->experts.count_length, kept, rows, lengths, 3) == 0);
    m->state = numbers(m->state_length = lengths[0], sizeof *m->state);
    m->choices = numbers(m->choice_length = lengths[1], sizeof *m->choices);
    m->cells = numbers(m->cell_length = lengths[2], sizeof *m->cells);
}

/* A router over `networks` alike with a hidden layer, and as `behind` says, a mixture that comes so far behind this one. */
static ElisaLearnMixture described(uint64_t networks, uint64_t behind, uint64_t kept, uint64_t rows, uint64_t seed) {
    const uint64_t scoring[] = {INPUTS, networks + (behind > 0)}, answering[] = {INPUTS, HIDDEN, OUTPUTS}, kinds[] = {1, 0},
                   extras[] = {0, 0};
    const size_t one = elisa_learn_network_counts(2);
    ElisaLearnMixtureRule rule = {.price = 0.01, .entropy = 0.01, .seed = 3};
    ElisaLearnMixture m = {0};
    m.router.count_length = elisa_learn_network_counts(1);
    m.router.counts = numbers(m.router.count_length, sizeof(uint64_t));
    REQUIRE(elisa_learn_network_describe((uint64_t *)m.router.counts, m.router.count_length, BATCH, scoring, 2, &kinds[1], 1, extras, 1, 2) == 0);
    m.router.cell_length = elisa_learn_network_cells((uint64_t *)m.router.counts, m.router.count_length);
    m.router.cells = numbers(m.router.cell_length, sizeof(float));
    REQUIRE(elisa_learn_network_begin((uint64_t *)m.router.counts, m.router.count_length, m.router.cells, m.router.cell_length, seed) == 0);

    /* Experts of one shape share a set of counts; beside another kind each has its own. */
    const uint64_t sets = behind ? networks : 1;
    m.experts.count_length = sets * one + (behind ? NESTED : 0);
    uint64_t *counts = numbers(m.experts.count_length, sizeof *counts);
    for (uint64_t set = 0; set < sets; set++)
        REQUIRE(elisa_learn_network_describe(counts + set * one, one, 1, answering, 3, kinds, 2, extras, 2, 2) == 0);
    const size_t size = elisa_learn_network_cells(counts, one);
    m.experts.cell_length = networks * size;
    m.experts.cells = numbers(m.experts.cell_length, sizeof(float));
    for (uint64_t set = 0; set < sets; set++)
        REQUIRE(elisa_learn_network_begin(counts + set * one, one, m.experts.cells + set * size, behind ? size : m.experts.cell_length,
                                          seed + 1 + set) == 0);
    if (behind) {
        REQUIRE(elisa_learn_mixtures_nest(counts + sets * one, NESTED, 0, INPUTS, OUTPUTS, 2) == SHAPE);
        REQUIRE(elisa_learn_mixtures_nest(counts + sets * one, NESTED, behind, INPUTS, OUTPUTS, 2) == 0);
    }
    m.experts.counts = (void *)counts;
    given_room(&m, kept, rows);
    REQUIRE(elisa_learn_mixture_begin(WHOLE(m), kept, &rule, NULL, 0) == 0);
    return m;
}

static void released(ElisaLearnMixture *m, int whole) {
    if (whole) {
        free(m->router.counts);
        free(m->router.cells);
        free(m->experts.counts);
        free(m->experts.cells);
        free(m->state);
    }
    free(m->choices);
    free(m->cells);
}

static float wanted(const float *row) { return row[0] > 0 ? 2 * row[1] : 1 - row[1]; }

/* A lesson whose gradient comes from two answers, and its mean squared error. */
static double taught(ElisaLearnMixture *team, uint64_t mixtures, uint32_t lesson) {
    float inputs[ROWS * INPUTS], answers[ROWS], signals[ROWS], rewards[ROWS], below[ROWS * INPUTS];
    double loss = 0, earned;
    uint32_t random = 100 + lesson;
    for (int half = 0; half < 2; half++) {
        for (int place = 0; place < ROWS * INPUTS; place++) inputs[place] = noise(&random);
        REQUIRE(elisa_learn_mixtures_answer(team, mixtures, 1, inputs, ROWS * INPUTS, 1, answers, ROWS) == 0);
        for (int row = 0; row < ROWS; row++) {
            signals[row] = wanted(inputs + row * INPUTS) - answers[row];
            rewards[row] = -signals[row] * signals[row];
            loss -= rewards[row] / (2 * ROWS);
        }
        REQUIRE(elisa_learn_mixtures_credit(team, mixtures, 1, 2 * ROWS, signals, ROWS, below, half ? ROWS * INPUTS : 0) == 0);
        REQUIRE(elisa_learn_mixtures_reward(team, mixtures, 1, rewards, ROWS, &earned, 1) == 0 && earned <= 0);
    }
    REQUIRE(elisa_learn_mixtures_step(team, mixtures, (ElisaLearnMixtureStep *)&ADAM, 1) == 0);
    return loss;
}

/* A mixture among the experts learns with them, and what is refused changes nothing. */
static void nested(void) {
    ElisaLearnMixture team[] = {described(1, 1, 1, ROWS, 5), described(3, 0, 2, ROWS, 9)};
    float inputs[ROWS * INPUTS] = {0}, answers[ROWS], signals[ROWS] = {0};
    double before = 0, after = 0, work, earned;
    for (uint32_t lesson = 0; lesson < 20; lesson++) before += taught(team, 2, lesson) / 20;
    for (uint32_t lesson = 20; lesson < LESSONS; lesson++) after = 0.95 * after + 0.05 * taught(team, 2, lesson);
    REQUIRE(after < before / 10);
    /* The inner one answered two experts for each row that it was sent. */
    REQUIRE(team[0].state[USAGE] + team[0].state[USAGE + 1] == 2.0 * LESSONS * ROWS);
    REQUIRE(team[1].state[USAGE] + team[1].state[USAGE + 1] + team[1].state[USAGE + 2] == 2 * team[0].state[USAGE + 1]);

    const double network = INPUTS * HIDDEN + HIDDEN * OUTPUTS, inner = INPUTS * 3 + 2 * network;
    REQUIRE(elisa_learn_mixtures_work(team, 2, &work, 1) == 0 && work == INPUTS * 2 + (network + inner) / 2);
    REQUIRE(elisa_learn_mixtures_price(team, 2, 0.5) == 0);
    REQUIRE(elisa_learn_mixtures_price(team, 2, NAN) == SETTING && elisa_learn_mixtures_work(team, 1, &work, 1) == SHAPE);

    REQUIRE(elisa_learn_mixtures_credit(team, 2, 1, 0, signals, ROWS, NULL, 0) == UNANSWERED);
    REQUIRE(elisa_learn_mixtures_answer(team, 2, 1, inputs, ROWS * INPUTS - 1, 0, answers, ROWS) == SHAPE);
    REQUIRE(elisa_learn_mixtures_answer(team, 2, 1, inputs, ROWS * INPUTS, 0, answers, ROWS) == 0);
    REQUIRE(elisa_learn_mixtures_credit(team, 2, 1, NAN, signals, ROWS, NULL, 0) == SETTING);
    REQUIRE(elisa_learn_mixtures_credit(team, 2, 1, 0, signals, ROWS - 1, NULL, 0) == SHAPE);
    REQUIRE(elisa_learn_mixtures_reward(team, 2, 1, signals, ROWS - 1, &earned, 1) == SHAPE);
    REQUIRE(elisa_learn_mixtures_credit(team, 2, 1, 0, signals, ROWS, NULL, 0) == 0);
    ElisaLearnMixtureStep wrong[2] = {ADAM, ADAM};
    wrong[1].eta = NAN;
    REQUIRE(elisa_learn_mixtures_step(team, 2, wrong, 2) == SETTING);
    REQUIRE(elisa_learn_mixtures_step(team, 2, wrong, 1) == 0);
    /* An answer teaches until its step, and an inner mixture that answered since no more. */
    REQUIRE(elisa_learn_mixtures_learn(team, 2, wrong, 1, signals, ROWS, NULL, 0) == UNANSWERED);
    REQUIRE(elisa_learn_mixture_wake(WHOLE(team[0]), 0, 0) == 0 && elisa_learn_mixture_wake(WHOLE(team[0]), 1, 0) == ASLEEP);
    REQUIRE(elisa_learn_mixtures_answer(team, 2, 1, inputs, ROWS * INPUTS, 0, answers, ROWS) == 0);
    REQUIRE(elisa_learn_mixtures_answer(team + 1, 1, 1, inputs, ROWS * INPUTS, 0, answers, ROWS) == 0);
    REQUIRE(elisa_learn_mixtures_learn(team, 2, wrong, 1, signals, ROWS, NULL, 0) == UNANSWERED);
    /* Nothing is read past the end of the list. */
    REQUIRE(elisa_learn_mixtures_nest((uint64_t *)team[0].experts.counts + team[0].experts.count_length - NESTED, NESTED, 2, INPUTS,
                                      OUTPUTS, 2) == 0);
    REQUIRE(elisa_learn_mixtures_answer(team, 2, 1, inputs, ROWS * INPUTS, 0, answers, ROWS) == SHAPE);
    released(&team[0], 1);
    released(&team[1], 1);
}

/* Batches with known signals in one call teach what they do one by one. */
static void followed(void) {
    enum { ROUTES = 5, STEPS = 3 };
    ElisaLearnMixture one = described(3, 0, 2, BATCH, 5), other = described(3, 0, 2, ROWS, 5), wide = one;
    float inputs[2 * ROWS * INPUTS], signals[2 * ROWS], answers[ROUTES * ROWS], each[ROWS], below[2 * ROWS * INPUTS];
    const uint32_t batches[ROUTES] = {1, 0, 0, 1, 1};
    const uint8_t flags[ROUTES] = {EXPLORE | INPUT_SIGNALS, UPDATE, UPDATE | INPUT_SIGNALS, EXPLORE, UPDATE};
    const float rates[STEPS] = {0.01f, 0.02f, 0.03f};
    uint32_t random = 4;
    for (int place = 0; place < 2 * ROWS * INPUTS; place++) inputs[place] = noise(&random);
    for (int row = 0; row < 2 * ROWS; row++) signals[row] = noise(&random);
#define FOLLOW(m, length)                                                                                                       \
    elisa_learn_mixtures_follow(&(m), 1, (ElisaLearnMixtureStep *)&ADAM, ROWS, inputs, 2 * ROWS * INPUTS, signals, 2 * ROWS,    \
                                batches, ROUTES, flags, ROUTES, rates, length, answers, ROUTES * ROWS, below, 2 * ROWS * INPUTS)
    /* Room for more rows than the router's own comes from longer arrays, and the networks and the state stay. */
    REQUIRE(FOLLOW(one, STEPS) == SHAPE);
    given_room(&wide, 2, ROWS);
    free(wide.state);
    wide.state = one.state;
    REQUIRE(elisa_learn_mixtures_widen(&one, 1, &wide, 1) == 0);
    released(&one, 0);
    REQUIRE(elisa_learn_mixtures_arrange(&wide, 1, ROWS + 1, 2) == SHAPE && elisa_learn_mixtures_arrange(&wide, 1, ROWS, 2) == 0);
    REQUIRE(FOLLOW(wide, STEPS - 1) == SHAPE && FOLLOW(wide, STEPS) == 0);
    ElisaLearnMixtureStep step = ADAM;
    for (int route = 0, steps = 0; route < ROUTES; route++) {
        const uint32_t batch = batches[route] * ROWS;
        REQUIRE(elisa_learn_mixtures_answer(&other, 1, 1, inputs + batch * INPUTS, ROWS * INPUTS, (flags[route] & EXPLORE) != 0, each, ROWS) == 0);
        REQUIRE(memcmp(each, answers + route * ROWS, sizeof each) == 0);
        REQUIRE(elisa_learn_mixtures_credit(&other, 1, 1, 0, signals + batch, ROWS, NULL, 0) == 0);
        if (route == 3) REQUIRE(FOLLOW(other, STEPS) == WAITING);
        step.eta = flags[route] & UPDATE ? rates[steps++] : 0;
        if (flags[route] & UPDATE) REQUIRE(elisa_learn_mixtures_step(&other, 1, &step, 1) == 0);
    }
#undef FOLLOW
    REQUIRE(memcmp(wide.experts.cells, other.experts.cells, other.experts.cell_length * sizeof(float)) == 0);
    REQUIRE(memcmp(wide.router.cells, other.router.cells, other.router.cell_length * sizeof(float)) == 0);
    REQUIRE(memcmp(wide.state + USAGE, other.state + USAGE, 3 * sizeof(double)) == 0);
    released(&wide, 1);
    released(&other, 1);
}

int main(void) {
    REQUIRE(elisa_learn_abi_version() == 1 && strstr(elisa_learn_status_text(WAITING), "step") != NULL);
    nested();
    followed();
    return 0;
}
