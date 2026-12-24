/* Finds out which of two predictors holds before it relies on one, through the headers alone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_networks.h"
#include "elisa_learn_predictions.h"

enum { HYPOTHESES = 2, READINGS = 2, HIDDEN = 4, LAYERS = 2, ACTIONS = 3, FEATURES = 2, OUTPUTS = ACTIONS * FEATURES };
enum { RELY = 0, INSPECT = 2 };
enum { SUCCESS, SHAPE = 1, NONFINITE = 2, CANCELLED = 5, SETTING = 11 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

typedef struct {
    uint64_t *counts;
    float *cells;
    size_t length, size;
} Network;

#define NET(network) (network).counts, (network).length, (network).cells, (network).size

static const ElisaLearnSuccessorRule timing = {.dt = 0.125, .tau_m = 0.625, .tau_r = 0.25, .second_decay = 0.999, .epsilon = 1e-8};

/* A predictor of one row that has seen NOTED. */
static Network begun(uint64_t seed, float noted) {
    const uint64_t widths[LAYERS] = {1, HIDDEN};
    Network network = {NULL, NULL, (size_t)elisa_learn_network_counts(LAYERS), 0};
    network.counts = calloc(network.length, sizeof *network.counts);
    REQUIRE(network.counts != NULL);
    REQUIRE(elisa_learn_successor_describe(network.counts, network.length, 1, widths, LAYERS, OUTPUTS, 0) == SUCCESS);
    network.size = (size_t)elisa_learn_network_cells(network.counts, network.length);
    network.cells = calloc(network.size, sizeof *network.cells);
    REQUIRE(network.cells != NULL && elisa_learn_successor_begin(NET(network), timing.dt, seed) == SUCCESS);
    REQUIRE(elisa_learn_successor_observe(NET(network), &timing, &noted, 1) == SUCCESS);
    return network;
}

/* What the network itself foresees of relying on it once it has seen READING, as its last step. */
static double foreseen(Network network, float reading) {
    uint64_t place[2];
    REQUIRE(elisa_learn_successor_observe(NET(network), &timing, &reading, 1) == SUCCESS);
    REQUIRE(elisa_learn_network_place(network.counts, network.length, LAYERS - 1, 4, place, 2) == SUCCESS);
    return network.cells[place[0] + RELY * FEATURES];
}

typedef struct {
    double chance;
    int given_up, forecasts, looks, plans;
    ElisaLearnDecision first, after[READINGS];
    double likely[READINGS][HYPOTHESES];
    uint64_t depth, asked, imagined;
} Mind;

static int64_t possible(void *context, const double *observation, uint64_t *actions) {
    (void)context;
    actions[0] = observation[0] < 0 ? INSPECT : RELY;
    return 1;
}

/* An inspection reads the hypothesis' own number four times in five. Relying on a predictor pays what it foresees. */
static int64_t outcomes(void *context, uint64_t hypothesis, uint64_t action, const double *features,
                        ElisaLearnVisibleOutcome *found, double *observations) {
    Mind *mind = context;
    ++mind->forecasts;
    if (mind->given_up) return -1;
    if (action != INSPECT) {
        found[0] = (ElisaLearnVisibleOutcome){.probability = 1, .reward = features[0], .terminal = 1};
        observations[0] = 7;
        return 1;
    }
    for (uint64_t reading = 0; reading < READINGS; ++reading) {
        found[reading] = (ElisaLearnVisibleOutcome){.probability = reading == hypothesis ? mind->chance : 0.2, .reward = -0.05};
        observations[reading] = (double)reading;
    }
    return READINGS;
}

static int64_t look(void *context, uint64_t hypothesis, const double *observation, double *inputs) {
    REQUIRE(hypothesis < HYPOTHESES);
    ++((Mind *)context)->looks;
    inputs[0] = observation[0];
    return 0;
}

static void planned(void *context, const ElisaLearnOutcomePlan *found) {
    Mind *mind = context;
    const ElisaLearnContingentPlan *plan = &found->plan;
    ++mind->plans;
    mind->first = plan->decisions[plan->root];
    mind->depth = plan->depth, mind->asked = found->forecasts, mind->imagined = found->imagined;
    for (uint64_t place = mind->first.first; place < mind->first.first + mind->first.count; ++place) {
        const ElisaLearnBranch branch = plan->branches[place];
        const int reading = (int)found->observations[branch.observation];
        REQUIRE(branch.decision != UINT64_MAX && !branch.terminal && reading >= 0 && reading < READINGS);
        mind->after[reading] = plan->decisions[branch.decision];
        memcpy(mind->likely[reading], plan->posteriors + place * HYPOTHESES, sizeof mind->likely[0]);
    }
}

/* Gives a call up when it has been asked as often as CONTEXT says. */
static int32_t impatient(void *context) {
    return --*(int *)context == 0;
}

int main(void) {
    const double start[1] = {-1}, prior[HYPOTHESES] = {5, 5};
    Network networks[HYPOTHESES] = {begun(13, 0), begun(14, 1)};
    ElisaLearnHypothesis hypotheses[HYPOTHESES];
    float *before[HYPOTHESES];
    for (int slot = 0; slot < HYPOTHESES; ++slot) {
        const Network own = networks[slot];
        hypotheses[slot] = (ElisaLearnHypothesis){.counts = own.counts, .count_length = own.length, .cells = own.cells,
                                                  .cell_length = own.size, .rule = timing, .features = FEATURES};
        before[slot] = malloc(own.size * sizeof(float));
        REQUIRE(before[slot] != NULL);
        memcpy(before[slot], own.cells, own.size * sizeof(float));
    }
    Mind mind = {.chance = 0.8};
    ElisaLearnOutcomeJudge judge = {.context = &mind, .possible = possible, .outcomes = outcomes, .look = look, .planned = planned};
    ElisaLearnContingentRule rule = {.actions = ACTIONS, .outcomes = READINGS, .horizon = 2, .budget = 100, .discount = 0.9};
#define PLAN(weights, listener) elisa_learn_outcome_plan(&rule, hypotheses, HYPOTHESES, start, 1, prior, weights, &judge, listener)

    REQUIRE(PLAN(HYPOTHESES, NULL) == SUCCESS && mind.plans == 1 && mind.depth == 2 && mind.first.action == INSPECT);
    REQUIRE(mind.asked == 6 && mind.forecasts == 6 && mind.imagined == 4 && mind.looks == 4);
    for (int slot = 0; slot < HYPOTHESES; ++slot)
        REQUIRE(memcmp(before[slot], networks[slot].cells, networks[slot].size * sizeof(float)) == 0);

    /* A listener is asked before each callback and before the plan is handed over: six forecasts, four looks, three menus. */
    int asks = 100;
    const ElisaLearnListener listener = {.context = &asks, .cancelled = impatient};
    REQUIRE(PLAN(HYPOTHESES, &listener) == SUCCESS && mind.plans == 2 && asks < 100);
    const int all = 100 - asks;
    for (int patience = 1; patience <= all; patience += all - 1) {
        asks = patience;
        REQUIRE(PLAN(HYPOTHESES, &listener) == CANCELLED && mind.plans == 2 && asks == 0);
    }

    /* Too small a budget gives no plan, and what cannot be is refused. */
    rule.budget = 1;
    REQUIRE(PLAN(HYPOTHESES, NULL) == SUCCESS && mind.plans == 2);
    rule.budget = 100;
    REQUIRE(PLAN(1, NULL) == SHAPE);
    mind.given_up = 1;
    REQUIRE(PLAN(HYPOTHESES, NULL) == CANCELLED);
    mind.given_up = 0, mind.chance = 0.7;
    REQUIRE(PLAN(HYPOTHESES, NULL) == SETTING);
    mind.chance = 2;
    REQUIRE(PLAN(HYPOTHESES, NULL) == NONFINITE);
    rule.outcomes = 0;
    REQUIRE(PLAN(HYPOTHESES, NULL) == SETTING && mind.plans == 2);
    hypotheses[0].features = FEATURES + 1, rule.outcomes = READINGS;
    REQUIRE(PLAN(HYPOTHESES, NULL) == SHAPE);

    /* What a reading is worth is what the predictors foresee once they have seen it, each as likely as the reading makes it. */
    double worth = 0;
    for (int reading = 0; reading < READINGS; ++reading) {
        double expected = 0;
        for (int slot = 0; slot < HYPOTHESES; ++slot) {
            memcpy(networks[slot].cells, before[slot], networks[slot].size * sizeof(float));
            REQUIRE(fabs(mind.likely[reading][slot] - (slot == reading ? 0.8 : 0.2)) < 1e-12);
            expected += mind.likely[reading][slot] * foreseen(networks[slot], (float)reading);
        }
        REQUIRE(mind.after[reading].action == RELY && expected != 0 && fabs(mind.after[reading].expected - expected) < 1e-6);
        worth += 0.5 * expected;
    }
    REQUIRE(fabs(mind.first.expected - (-0.05 + 0.9 * worth)) < 1e-6);

    for (int slot = 0; slot < HYPOTHESES; ++slot) {
        free(before[slot]);
        free(networks[slot].counts);
        free(networks[slot].cells);
    }
    puts("outcome plans: ok");
    return 0;
}
