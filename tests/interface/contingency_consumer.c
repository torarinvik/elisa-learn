/* Finds out which of two doors is safe before it opens one, through the headers alone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn_networks.h"
#include "elisa_learn_predictions.h"

enum { DOORS = 2, LISTEN = 2, ACTIONS = 3, HYPOTHESES = 2 };
/* What can be seen: the start, a growl behind either door, and what an opened door shows. */
enum { START, LEFT_GROWL, RIGHT_GROWL, OPENED };
enum { SUCCESS, SHAPE = 1, NONFINITE = 2, CANCELLED = 5, SETTING = 11 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

typedef struct {
    double heard;
    int given_up, menus, forecasts, moves, plans;
    ElisaLearnDecision first, after[DOORS + 1];
    double likely[DOORS + 1][HYPOTHESES];
    uint64_t depth, evaluations;
} Doors;

static int64_t menu(void *context, uint64_t observation, uint64_t *actions) {
    ++((Doors *)context)->menus;
    if (observation == OPENED) return 0;
    for (int action = 0; action < ACTIONS; ++action) actions[action] = (uint64_t)action;
    return ACTIONS;
}

/* Hypothesis 0 has the tiger behind door 0. States count how often it was listened for. */
static int64_t outcomes(void *context, uint64_t tiger, uint64_t state, uint64_t action, ElisaLearnOutcome *found) {
    Doors *doors = context;
    ++doors->forecasts;
    REQUIRE(tiger < HYPOTHESES && state < 4);
    if (doors->given_up) return -1;
    if (action != LISTEN) {
        found[0] = (ElisaLearnOutcome){.observation = OPENED, .probability = 1, .reward = action == tiger ? -100 : 10, .terminal = 1};
        return 1;
    }
    found[0] = (ElisaLearnOutcome){.observation = LEFT_GROWL, .probability = tiger == 0 ? doors->heard : 1 - doors->heard, .reward = -1};
    found[1] = (ElisaLearnOutcome){.observation = RIGHT_GROWL, .probability = tiger == 1 ? doors->heard : 1 - doors->heard, .reward = -1};
    return 2;
}

static int64_t advance(void *context, uint64_t tiger, uint64_t state, const uint64_t *observations, uint64_t count, uint64_t *states) {
    ++((Doors *)context)->moves;
    for (uint64_t place = 0; place < count; ++place) {
        REQUIRE(tiger < HYPOTHESES && (observations[place] == LEFT_GROWL || observations[place] == RIGHT_GROWL));
        states[place] = state + 1;
    }
    return 0;
}

static void planned(void *context, const ElisaLearnContingentPlan *plan) {
    Doors *doors = context;
    ++doors->plans;
    doors->first = plan->decisions[plan->root];
    doors->depth = plan->depth;
    doors->evaluations = plan->evaluations;
    for (uint64_t place = doors->first.first; place < doors->first.first + doors->first.count; ++place) {
        const ElisaLearnBranch branch = plan->branches[place];
        if (branch.decision == UINT64_MAX) continue;
        REQUIRE(branch.observation == LEFT_GROWL || branch.observation == RIGHT_GROWL);
        doors->after[branch.observation] = plan->decisions[branch.decision];
        memcpy(doors->likely[branch.observation], plan->posteriors + place * HYPOTHESES, sizeof doors->likely[0]);
    }
}

/* Gives a call up when it has been asked as often as CONTEXT says. */
static int32_t impatient(void *context) {
    return --*(int *)context == 0;
}

int main(void) {
    const uint64_t states[HYPOTHESES] = {0, 0};
    const double prior[HYPOTHESES] = {3, 3}, nothing[HYPOTHESES] = {0, 0};
    Doors doors = {.heard = 0.95};
    ElisaLearnForesight foresight = {.context = &doors, .menu = menu, .outcomes = outcomes, .advance = advance, .planned = planned};
    ElisaLearnContingentRule rule = {.actions = ACTIONS, .outcomes = 2, .horizon = 2, .budget = 1000, .discount = 0.9};

    REQUIRE(elisa_learn_contingent_plan(&rule, &foresight, START, states, HYPOTHESES, prior, HYPOTHESES) == SUCCESS);
    REQUIRE(doors.plans == 1 && doors.depth == 2 && doors.first.action == LISTEN);
    /* It opens the door that the growl did not come from, and expects what that is worth. */
    REQUIRE(doors.after[LEFT_GROWL].action == 1 && doors.after[RIGHT_GROWL].action == 0);
    REQUIRE(fabs(doors.likely[LEFT_GROWL][0] - 0.95) < 1e-12 && fabs(doors.likely[RIGHT_GROWL][0] - 0.05) < 1e-12);
    REQUIRE(fabs(doors.first.expected - (-1 + 0.9 * (0.95 * 10 - 0.05 * 100))) < 1e-12);
    /* Two hypotheses times three actions at depth one, and again with six more after each growl at depth two. */
    REQUIRE(doors.evaluations == 6 + 6 + 12 && doors.forecasts == 12 && doors.moves == 2);

    /* A listener is asked before each callback and before the plan is handed over: twelve forecasts, two moves, three menus and the plan. */
    const int evaluations = (int)doors.evaluations;
    int asks = 100;
    const ElisaLearnListener listener = {.context = &asks, .cancelled = impatient};
#define HEARD() elisa_learn_contingent_plan_heard(&rule, &foresight, START, states, HYPOTHESES, prior, HYPOTHESES, &listener)
    REQUIRE(HEARD() == SUCCESS && doors.plans == 2 && doors.evaluations == (uint64_t)evaluations && asks == 100 - 18);
    for (int patience = 1; patience <= 18; patience += 17) {
        asks = patience;
        REQUIRE(HEARD() == CANCELLED && doors.plans == 2 && asks == 0);
    }

    /* Ears that tell too little are not worth a listen, but better than a door. */
    doors = (Doors){.heard = 0.6};
    rule.horizon = 1;
    REQUIRE(elisa_learn_contingent_plan(&rule, &foresight, START, states, HYPOTHESES, prior, HYPOTHESES) == SUCCESS);
    REQUIRE(doors.plans == 1 && doors.first.action == LISTEN && doors.first.expected == -1 && doors.moves == 0);

    /* Too small a budget gives no plan. */
    rule.budget = 5;
    REQUIRE(elisa_learn_contingent_plan(&rule, &foresight, START, states, HYPOTHESES, prior, HYPOTHESES) == SUCCESS);
    REQUIRE(doors.plans == 1);
    rule.budget = 100;
    doors.given_up = 1;
    REQUIRE(elisa_learn_contingent_plan(&rule, &foresight, START, states, HYPOTHESES, prior, HYPOTHESES) == CANCELLED);
    doors.given_up = 0;
    doors.heard = 2;
    REQUIRE(elisa_learn_contingent_plan(&rule, &foresight, START, states, HYPOTHESES, prior, HYPOTHESES) == NONFINITE);
    REQUIRE(elisa_learn_contingent_plan(&rule, &foresight, START, states, HYPOTHESES, prior, 1) == SHAPE);
    REQUIRE(elisa_learn_contingent_plan(&rule, &foresight, START, states, HYPOTHESES, nothing, HYPOTHESES) == SETTING);
    rule.outcomes = 1;
    doors.heard = 0.95;
    REQUIRE(doors.plans == 1);
    puts("contingencies: ok");
    return 0;
}
