/* Learns a world that it sees now and then, plans in it and finds ways to goals, through the headers alone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_networks.h"
#include "elisa_learn_predictions.h"

enum { BATCH = 8, STEPS = 6, ROWS = BATCH * STEPS, FEATURES = 1, ACTIONS = 2, HIDDEN = 16, PLANS = 16, AHEAD = 3 };
enum { SHAPE = 1, NONFINITE = 2, GIVEN_UP = 5, STORAGE = 6, FORMAT = 7, SETTING = 11, FULL = 23 };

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
    double *memory;
    size_t length, size, remembered;
} World;

#define WHOLE(world) (world).counts, (world).length, (world).cells, (world).size, (world).memory, (world).remembered
#define NOTHING NULL, 0

static ElisaLearnWorldShape shape = {.features = FEATURES, .state = 4, .actions = ACTIONS, .seed = 3, .floor = 1e-3,
                                           .withhold = 0.2};
static ElisaLearnWorldRule rule = {.dt = 1, .tau_m = 1, .tau_r = 1, .eta = 0.005, .momentum = 0.9,
                                           .second_decay = 0.999, .epsilon = 1e-8, .adam = 1};

static World begun(void) {
    uint64_t widths[2];
    World world = {.length = (size_t)elisa_learn_network_counts(2)};
    REQUIRE(elisa_learn_world_widths(&shape, widths, 2) == 0);
    world.counts = calloc(world.length, sizeof *world.counts);
    REQUIRE(world.counts != NULL);
    {
        const uint64_t layers[3] = {widths[0], HIDDEN, widths[1]}, activations[2] = {1, 0}, extras[2] = {0, 0};
        REQUIRE(elisa_learn_network_describe(world.counts, world.length, BATCH, layers, 3, activations, 2, extras, 2, 2) == 0);
    }
    world.size = (size_t)elisa_learn_network_cells(world.counts, world.length);
    world.remembered = (size_t)elisa_learn_world_memory(world.counts, world.length, &shape);
    REQUIRE(world.size != 0 && world.remembered != 0);
    world.cells = calloc(world.size, sizeof *world.cells);
    world.memory = calloc(world.remembered, sizeof *world.memory);
    REQUIRE(world.cells != NULL && world.memory != NULL);
    REQUIRE(elisa_learn_network_begin(world.counts, world.length, world.cells, world.size, 5) == 0);
    REQUIRE(elisa_learn_world_begin(WHOLE(world), &shape) == 0);
    return world;
}

static void ended(World world) {
    free(world.counts);
    free(world.cells);
    free(world.memory);
}

/* Where an action moves to: halfway toward one end or the other. */
static float moved(float place, uint32_t choice) { return 0.5f * place + (choice == 2 ? 0.5f : -0.5f); }

static uint32_t drawn(uint32_t *state) {
    *state = *state * 1664525u + 1013904223u;
    return *state >> 16;
}

/* A block of random walks, whose reward is where they get to, and one in eight of whose observations is missing. */
static void taught(World world, int lessons, double *losses) {
    uint32_t state = 9;
    for (int lesson = 0; lesson < lessons; ++lesson) {
        float observations[ROWS + BATCH], places[ROWS + BATCH], rewards[ROWS], over[ROWS] = {0};
        uint32_t choices[ROWS];
        for (int row = 0; row < ROWS + BATCH; ++row) {
            places[row] = row < BATCH ? (float)(drawn(&state) % 200) / 100.0f - 1.0f : moved(places[row - BATCH], choices[row - BATCH]);
            observations[row] = drawn(&state) % 8 ? places[row] : NAN;
            if (row < ROWS) choices[row] = drawn(&state) % ACTIONS + 1;
            if (row >= BATCH) rewards[row - BATCH] = places[row];
        }
        REQUIRE(elisa_learn_world_learn(WHOLE(world), &rule, observations, ROWS + BATCH, choices, ROWS, NOTHING, NOTHING,
                                        rewards, ROWS, over, ROWS, losses, 3) == 0);
    }
}

static void followed(World world) {
    double mean, variance, held;
    float place = 0.4f;
    REQUIRE(elisa_learn_world_reset(WHOLE(world)) == 0);
    REQUIRE(elisa_learn_world_belief(WHOLE(world), &mean, 1, &variance, 1) == 0 && mean == 0 && isinf(variance));
    REQUIRE(elisa_learn_world_correct(WHOLE(world), &place, 1, &held, 1) == 0 && held == 0);
    /* What was observed is certain but for the floor, which may be changed. */
    REQUIRE(elisa_learn_world_change(WHOLE(world), 0.25, shape.withhold) == 0);
    REQUIRE(elisa_learn_world_belief(WHOLE(world), &mean, 1, &variance, 1) == 0 && variance == 0.25);
    REQUIRE(elisa_learn_world_change(WHOLE(world), shape.floor, shape.withhold) == 0);
    for (uint32_t step = 0; step < 4; ++step) {
        const uint32_t choice = step % 3 == 0 ? 2 : 1;
        const float unseen = NAN;
        place = moved(place, choice);
        REQUIRE(elisa_learn_world_predict(WHOLE(world), &rule, &choice, 1, NOTHING, 1.0) == 0);
        REQUIRE(elisa_learn_world_belief(WHOLE(world), &mean, 1, &variance, 1) == 0);
        REQUIRE(fabs(mean - place) < 0.25 && variance > 0 && variance < 0.2);
        /* Every second step goes unseen, and the model carries on by itself. */
        REQUIRE(elisa_learn_world_correct(WHOLE(world), step % 2 ? &unseen : &place, 1, &held, 1) == 0);
        REQUIRE(step % 2 ? held == 0 : held > 0);
    }
}

/* A recorded stretch in one call, against a copy that takes every step by itself. */
static void recorded(World world) {
    enum { LONG = 6 };
    World copy = {.counts = world.counts, .cells = world.cells, .memory = malloc(world.remembered * sizeof *copy.memory),
                  .length = world.length, .size = world.size, .remembered = world.remembered};
    const float seen[LONG] = {0.1f, 0.5f, NAN, -0.2f, NAN, 0.7f};
    const uint32_t choices[LONG] = {1, 2, 0, 1, 1, 2};
    const double lengths[LONG] = {1, 0.5, 1, 2, 1, 1};
    double means[LONG], variances[LONG], held[LONG], mean, variance, likelihood;
    REQUIRE(copy.memory != NULL);
    memcpy(copy.memory, world.memory, world.remembered * sizeof *copy.memory);
    REQUIRE(elisa_learn_world_follow(WHOLE(world), &rule, choices, LONG, NOTHING, lengths, LONG, seen, LONG, means, LONG,
                                     variances, LONG, held, LONG) == 0);
    for (int step = 0; step < LONG; ++step) {
        REQUIRE(elisa_learn_world_predict(WHOLE(copy), &rule, choices + step, 1, NOTHING, lengths[step]) == 0);
        REQUIRE(elisa_learn_world_belief(WHOLE(copy), &mean, 1, &variance, 1) == 0);
        REQUIRE(elisa_learn_world_correct(WHOLE(copy), seen + step, 1, &likelihood, 1) == 0);
        REQUIRE(mean == means[step] && variance == variances[step] && likelihood == held[step]);
    }
    REQUIRE(memcmp(copy.memory, world.memory, world.remembered * sizeof *copy.memory) == 0);
    REQUIRE(elisa_learn_world_follow(WHOLE(world), &rule, choices, LONG - 1, NOTHING, NOTHING, seen, LONG, means, LONG,
                                     variances, LONG, held, LONG) == SHAPE);
    REQUIRE(elisa_learn_world_follow(WHOLE(world), &rule, choices, LONG, NOTHING, lengths, 2, seen, LONG, means, LONG,
                                     variances, LONG, held, LONG) == SHAPE);
    free(copy.memory);
}

/* The best plan goes to the right all the way, whether the library or the caller joins the parts. */
static void planned(World world) {
    ElisaLearnPlanRule search = {.steps = AHEAD, .width = ACTIONS, .candidates = PLANS, .elite = 3, .choosing = 1};
    ElisaLearnPlanWorth worth = {.gamma = 0.9, .features = FEATURES};
    const double trust = 1;
    const size_t cells = (size_t)elisa_learn_plans_cells(&search);
    double *state = calloc(2 * cells, sizeof *state), *random = calloc(2 * 627, sizeof *random), scores[PLANS], best[2];
    double *stood = malloc(world.remembered * sizeof *stood);
    uint32_t choices[AHEAD * PLANS], found[2][AHEAD];
    float means[AHEAD * PLANS], variances[AHEAD * PLANS], rewards[AHEAD * PLANS], over[AHEAD * PLANS];
    REQUIRE(state != NULL && random != NULL && stood != NULL && cells != 0);
    memcpy(stood, world.memory, world.remembered * sizeof *stood);
    for (int own = 0; own < 2; ++own)
        REQUIRE(elisa_learn_plans_seed(random + own * 627, 627, 4) == 0 && elisa_learn_plans_begin(state + own * cells, cells, &search) == 0);
    REQUIRE(elisa_learn_world_plan(WHOLE(world), &rule, state, cells, random, 627, 3, 0.9, 0) == 0);
    for (int round = 0; round < 3; ++round) {
        REQUIRE(elisa_learn_plans_draw(state + cells, cells, random + 627, 627, choices, AHEAD * PLANS, NOTHING) == 0);
        REQUIRE(elisa_learn_world_imagine(WHOLE(world), &rule, PLANS, choices, AHEAD * PLANS, NOTHING, means, AHEAD * PLANS, variances,
                                          AHEAD * PLANS, rewards, AHEAD * PLANS, over, AHEAD * PLANS) == 0);
        REQUIRE(elisa_learn_plans_score(&worth, &trust, 1, means, AHEAD * PLANS, variances, AHEAD * PLANS, rewards, AHEAD * PLANS, over,
                                        AHEAD * PLANS, NOTHING, scores, PLANS) == 0);
        REQUIRE(elisa_learn_plans_learn(state + cells, cells, choices, AHEAD * PLANS, NOTHING, scores, PLANS) == 0);
    }
    REQUIRE(memcmp(stood, world.memory, world.remembered * sizeof *stood) == 0);
    REQUIRE(memcmp(state, state + cells, cells * sizeof *state) == 0);
    for (int own = 0; own < 2; ++own) {
        REQUIRE(elisa_learn_plans_best(state + own * cells, cells, found[own], AHEAD, NOTHING, best + own, 1) == 0);
        for (int step = 0; step < AHEAD; ++step) REQUIRE(found[own][step] == 2);
    }
    REQUIRE(best[0] == best[1]);
    scores[0] = NAN;
    REQUIRE(elisa_learn_plans_learn(state, cells, choices, AHEAD * PLANS, NOTHING, scores, PLANS) == NONFINITE);
    REQUIRE(elisa_learn_plans_draw(state, cells, random, 626, choices, AHEAD * PLANS, NOTHING) == SHAPE);
    free(state);
    free(random);
    free(stood);
}

/* Several models plan together, each as far as it is trusted: in one call as when the caller joins the parts. */
static void agreed(World world) {
    enum { MODELS = 2, SEEN = AHEAD * PLANS };
    ElisaLearnPlanRule search = {.steps = AHEAD, .width = ACTIONS, .candidates = PLANS, .elite = 3, .choosing = 1};
    ElisaLearnPlanWorth worth = {.gamma = 0.9, .caution = 0.1, .curiosity = 0.5, .features = FEATURES};
    const double trust[MODELS] = {0.75, 0.25};
    const size_t cells = (size_t)elisa_learn_plans_cells(&search);
    double *state = calloc(2 * cells, sizeof *state), *random = calloc(2 * 627, sizeof *random), scores[PLANS];
    uint32_t choices[SEEN];
    float means[MODELS * SEEN], variances[MODELS * SEEN], rewards[MODELS * SEEN], over[MODELS * SEEN];
    World all = {.counts = malloc(MODELS * world.length * sizeof *all.counts), .cells = malloc(MODELS * world.size * sizeof *all.cells),
                 .memory = malloc(MODELS * world.remembered * sizeof *all.memory), .length = MODELS * world.length,
                 .size = MODELS * world.size, .remembered = MODELS * world.remembered};
    REQUIRE(state != NULL && random != NULL && all.counts != NULL && all.cells != NULL && all.memory != NULL);
    for (int model = 0; model < MODELS; ++model) {
        memcpy(all.counts + model * world.length, world.counts, world.length * sizeof *all.counts);
        memcpy(all.cells + model * world.size, world.cells, world.size * sizeof *all.cells);
        memcpy(all.memory + model * world.remembered, world.memory, world.remembered * sizeof *all.memory);
    }
    /* The second believes something else: its first weights are smaller. */
    for (int weight = 0; weight < HIDDEN; ++weight) all.cells[world.size + weight] *= 0.5f;
    for (int own = 0; own < 2; ++own)
        REQUIRE(elisa_learn_plans_seed(random + own * 627, 627, 4) == 0 && elisa_learn_plans_begin(state + own * cells, cells, &search) == 0);
    REQUIRE(elisa_learn_world_plan_with(WHOLE(all), trust, MODELS, &rule, state, cells, random, 627, 3, 0.9, 0.1, 0.5) == 0);
    for (int round = 0; round < 3; ++round) {
        REQUIRE(elisa_learn_plans_draw(state + cells, cells, random + 627, 627, choices, SEEN, NOTHING) == 0);
        for (int model = 0; model < MODELS; ++model)
            REQUIRE(elisa_learn_world_imagine(all.counts + model * world.length, world.length, all.cells + model * world.size, world.size,
                                              all.memory + model * world.remembered, world.remembered, &rule, PLANS, choices, SEEN, NOTHING,
                                              means + model * SEEN, SEEN, variances + model * SEEN, SEEN, rewards + model * SEEN, SEEN,
                                              over + model * SEEN, SEEN) == 0);
        REQUIRE(elisa_learn_plans_score(&worth, trust, MODELS, means, MODELS * SEEN, variances, MODELS * SEEN, rewards, MODELS * SEEN,
                                        over, MODELS * SEEN, NOTHING, scores, PLANS) == 0);
        REQUIRE(elisa_learn_plans_learn(state + cells, cells, choices, SEEN, NOTHING, scores, PLANS) == 0);
    }
    REQUIRE(memcmp(state, state + cells, cells * sizeof *state) == 0);
    for (int wrong = 0; wrong < 2; ++wrong)
        REQUIRE(elisa_learn_world_plan_with(WHOLE(all), trust, wrong, &rule, state, cells, random, 627, 1, 0.9, 0, 0) == SHAPE);
    all.memory[world.remembered] = 1e300;
    REQUIRE(elisa_learn_world_plan_with(WHOLE(all), trust, MODELS, &rule, state, cells, random, 627, 1, 0.9, 0, 0) == SHAPE);
    ended(all);
    free(state);
    free(random);
}

/* A caller whose own model is one of the library's in disguise, and to whom a plan is worth where its first step leads. */
typedef struct {
    World world;
    int foreseen, valued, patience;
} Caller;

static int32_t foresee(void *context, uint64_t model, const uint32_t *choices, const double *vectors, float *means, float *variances,
                       float *rewards, float *over) {
    Caller *caller = context;
    REQUIRE(model == 1 && vectors == NULL);
    if (caller->foreseen++ == caller->patience) return 1;
    return elisa_learn_world_imagine(WHOLE(caller->world), &rule, PLANS, choices, AHEAD * PLANS, NOTHING, means, AHEAD * PLANS,
                                     variances, AHEAD * PLANS, rewards, AHEAD * PLANS, over, AHEAD * PLANS);
}

static int32_t value(void *context, uint64_t model, const float *means, const float *variances, const float *rewards, const float *over, double *values) {
    Caller *caller = context;
    (void)variances, (void)rewards, (void)over;
    caller->valued++;
    for (int plan = 0; plan < PLANS; ++plan) values[plan] = (model + 1) * means[plan];
    return 0;
}

/* Gives the call up when it has been asked as often as CONTEXT says. */
static int32_t impatient(void *context) {
    return --*(int *)context == 0;
}

/* A planner that starts from the same trust and random numbers finds in one call what the search finds, unless a listener ends it. */
static void planned_by_one_call(const ElisaLearnWorld *worlds, const double *trust, ElisaLearnPlanJudge *judge, const uint32_t *lead,
                                double looks, const float *expected) {
    enum { MODELS = 2, SEEN = AHEAD * PLANS };
    ElisaLearnPlannerRule weighs = {.gamma = 0.9, .caution = 0.1, .curiosity = 0.5};
    ElisaLearnPlanRule search = {.steps = AHEAD, .width = ACTIONS, .candidates = PLANS, .elite = 3, .choosing = 1};
    ElisaLearnPlanWorth worth = {.gamma = 0.9, .caution = 0.1, .curiosity = 0.5, .features = FEATURES};
    double *random = calloc(627, sizeof *random), score = 7, scores[2][PLANS];
    uint32_t best[AHEAD] = {0}, choices[SEEN];
    float means[MODELS * AHEAD] = {0};
    uint64_t planner = 0;
    int asks = 7;
    const ElisaLearnListener listener = {.context = &asks, .cancelled = impatient};
    REQUIRE(random != NULL && elisa_learn_plans_seed(random, 627, 4) == 0);
    REQUIRE(elisa_learn_planner_over(trust, MODELS, random, 627, &weighs, &planner, 1) == 0);
    /* Three rounds with two models ask six times. */
    REQUIRE(elisa_learn_planner_plan(planner, worlds, MODELS, &search, 3, FEATURES, judge, &listener, best, AHEAD, NOTHING, &score, 1,
                                     means, MODELS * AHEAD) == 0 && asks == 1);
    REQUIRE(memcmp(best, lead, sizeof best) == 0 && score == looks && memcmp(means, expected, sizeof means) == 0);
    score = 7;
    REQUIRE(elisa_learn_planner_plan(planner, worlds, MODELS, &search, 3, 0, judge, &listener, best, AHEAD, NOTHING, &score, 1, means,
                                     MODELS * AHEAD) == GIVEN_UP && score == 7);
    REQUIRE(elisa_learn_planner_plan(planner, worlds, 1, &search, 3, 0, judge, NULL, best, AHEAD, NOTHING, &score, 1, means, AHEAD) == SHAPE);
    REQUIRE(elisa_learn_planner_plan(planner, worlds, MODELS, &search, 3, 0, judge, NULL, best, AHEAD, NOTHING, &score, 1, means, AHEAD) == SHAPE);
    REQUIRE(elisa_learn_planner_plan(0, worlds, MODELS, &search, 3, 0, judge, NULL, best, AHEAD, NOTHING, &score, 1, means, AHEAD) == SHAPE);
    for (int action = 0; action < SEEN; ++action) choices[action] = (uint32_t)(action % 5 % ACTIONS + 1);
    REQUIRE(elisa_learn_worlds_score(worlds, MODELS, trust, MODELS, &search, choices, SEEN, NOTHING, &worth, judge, scores[0], PLANS) == 0);
    REQUIRE(elisa_learn_planner_score(planner, worlds, MODELS, &search, choices, SEEN, NOTHING, 0, judge, NULL, scores[1], PLANS) == 0);
    REQUIRE(memcmp(scores[0], scores[1], sizeof scores[0]) == 0);
    REQUIRE(elisa_learn_planner_score(planner, worlds, MODELS, &search, choices, SEEN, NOTHING, 0, judge, NULL, scores[1], 1) == SHAPE);
    REQUIRE(elisa_learn_planner_close(planner) == 0);
    free(random);
}

/* The caller's own model and the caller's own aim take part in one call. */
static void judged(World world) {
    enum { MODELS = 2, SEEN = AHEAD * PLANS };
    const ElisaLearnWorld own = {.counts = (void *)world.counts, .count_length = world.length, .cells = world.cells, .cell_length = world.size,
                                 .memory = world.memory, .memory_length = world.remembered, .dt = rule.dt, .tau_m = rule.tau_m,
                                 .tau_r = rule.tau_r};
    const ElisaLearnWorld known[MODELS] = {own, own}, told[MODELS] = {own, {0}};
    const double trust[MODELS] = {0.75, 0.25}, all = 1;
    Caller caller = {.world = world, .patience = 100};
    ElisaLearnPlanJudge judge = {.context = &caller, .foresee = foresee, .value = value};
    ElisaLearnPlanRule search = {.steps = AHEAD, .width = ACTIONS, .candidates = PLANS, .elite = 3, .choosing = 1};
    ElisaLearnPlanWorth worth = {.gamma = 0.9, .caution = 0.1, .curiosity = 0.5, .features = FEATURES};
    const size_t cells = (size_t)elisa_learn_plans_cells(&search);
    double *state = calloc(2 * cells, sizeof *state), *random = calloc(2 * 627, sizeof *random), scores[2][PLANS];
    uint32_t choices[SEEN];
    float means[SEEN], variances[SEEN], rewards[SEEN], over[SEEN];
    uint32_t lead[2 * AHEAD], best[AHEAD];
    double looks[2], score;
    float expected[2][MODELS * AHEAD] = {{0}, {0}}, unsure[AHEAD], reward[AHEAD], ending[AHEAD], alone[AHEAD];
    REQUIRE(state != NULL && random != NULL);
    for (int search_of = 0; search_of < 2; ++search_of)
        REQUIRE(elisa_learn_plans_seed(random + search_of * 627, 627, 4) == 0 &&
                elisa_learn_plans_begin(state + search_of * cells, cells, &search) == 0);
#define PLAN(worlds, search_of, judge) elisa_learn_worlds_plan(worlds, MODELS, trust, MODELS, state + (search_of) * cells, cells, \
        random + (search_of) * 627, 627, 3, &worth, judge, lead + (search_of) * AHEAD, AHEAD, NOTHING, looks + (search_of), 1, \
        expected[search_of], MODELS * AHEAD)
    REQUIRE(PLAN(known, 0, NULL) == 0 && PLAN(told, 1, &judge) == 0 && caller.foreseen == 3 && caller.valued == 0);
    REQUIRE(memcmp(state, state + cells, cells * sizeof *state) == 0 && memcmp(random, random + 627, 627 * sizeof *random) == 0);
    /* What the search says of its best plan is what asking for the plan, and then the model, says. A caller's own model is left out. */
    REQUIRE(elisa_learn_plans_best(state, cells, best, AHEAD, NOTHING, &score, 1) == 0 && score == looks[0] && score == looks[1]);
    REQUIRE(memcmp(best, lead, sizeof best) == 0 && memcmp(best, lead + AHEAD, sizeof best) == 0);
    REQUIRE(elisa_learn_world_imagine(WHOLE(world), &rule, 1, best, AHEAD, NOTHING, alone, AHEAD, unsure, AHEAD, reward, AHEAD, ending,
                                      AHEAD) == 0);
    REQUIRE(memcmp(alone, expected[0], sizeof alone) == 0 && memcmp(alone, expected[0] + AHEAD, sizeof alone) == 0);
    REQUIRE(memcmp(alone, expected[1], sizeof alone) == 0);
    for (int step = 0; step < AHEAD; ++step) REQUIRE(expected[1][AHEAD + step] == 0);
    planned_by_one_call(known, trust, NULL, lead, looks[0], expected[0]);
    planned_by_one_call(told, trust, &judge, lead + AHEAD, looks[1], expected[1]);
    caller.foreseen = 3;
    REQUIRE(elisa_learn_worlds_plan(known, MODELS, trust, MODELS, state, cells, random, 627, 0, &worth, NULL, lead, AHEAD, NOTHING, looks, 1,
                                    expected[0], AHEAD) == SHAPE);
    REQUIRE(elisa_learn_worlds_plan(known, MODELS, trust, MODELS, state, cells, random, 627, 0, &worth, NULL, NOTHING, NOTHING, NOTHING,
                                    NOTHING) == 0);
    /* Nobody answers for the second model, and then the caller gives up in the second round. */
    REQUIRE(PLAN(told, 0, NULL) == GIVEN_UP);
    caller.patience = 4;
    REQUIRE(PLAN(told, 1, &judge) == GIVEN_UP && caller.foreseen == 5);
    caller.patience = 100;
#define SCORE(judge, found) elisa_learn_worlds_score(told, MODELS, trust, MODELS, &search, choices, SEEN, NOTHING, &worth, judge, found, PLANS)
    for (int action = 0; action < SEEN; ++action) choices[action] = (uint32_t)(action % 5 % ACTIONS + 1);
    REQUIRE(elisa_learn_world_imagine(WHOLE(world), &rule, PLANS, choices, SEEN, NOTHING, means, SEEN, variances, SEEN, rewards, SEEN,
                                      over, SEEN) == 0);
    REQUIRE(elisa_learn_plans_score(&worth, &all, 1, means, SEEN, variances, SEEN, rewards, SEEN, over, SEEN, NOTHING, scores[0],
                                    PLANS) == 0);
    /* Two models that say the same are worth as much as one that is trusted alone. */
    REQUIRE(SCORE(&judge, scores[1]) == 0 && caller.valued == 0);
    for (int plan = 0; plan < PLANS; ++plan) REQUIRE(fabs(scores[1][plan] - scores[0][plan]) < 1e-6);
    judge.valued = 1;
    worth.caution = worth.curiosity = 0;
    REQUIRE(SCORE(&judge, scores[1]) == 0 && caller.valued == MODELS);
    for (int plan = 0; plan < PLANS; ++plan) REQUIRE(fabs(scores[1][plan] - (0.75 + 2 * 0.25) * means[plan]) < 1e-9);
    search.steps = AHEAD + 1;
    REQUIRE(SCORE(&judge, scores[1]) == SHAPE);
    free(state);
    free(random);
}

/* Vectors: the caller scores each plan by how near its numbers come to a line. */
static void aimed(void) {
    ElisaLearnPlanRule search = {.steps = 2, .width = 2, .candidates = 40, .elite = 6};
    double state[64], random[627], vectors[2 * 40 * 2], scores[40], best[4], score;
    const size_t cells = (size_t)elisa_learn_plans_cells(&search);
    REQUIRE(cells <= 64 && elisa_learn_plans_seed(random, 627, 1) == 0 && elisa_learn_plans_begin(state, cells, &search) == 0);
    for (int round = 0; round < 12; ++round) {
        REQUIRE(elisa_learn_plans_draw(state, cells, random, 627, NOTHING, vectors, 160) == 0);
        for (int plan = 0; plan < 40; ++plan) {
            scores[plan] = 0;
            for (int number = 0; number < 4; ++number)
                scores[plan] -= pow(vectors[(number / 2 * 40 + plan) * 2 + number % 2] - 0.5 * number, 2);
        }
        REQUIRE(elisa_learn_plans_learn(state, cells, NOTHING, vectors, 160, scores, 40) == 0);
    }
    REQUIRE(elisa_learn_plans_best(state, cells, NOTHING, best, 4, &score, 1) == 0 && score > -0.02);
    for (int number = 0; number < 4; ++number) REQUIRE(fabs(best[number] - 0.5 * number) < 0.15);
}

static void ways(void) {
    const float codes[8] = {0, 0, 1, 0, 1, 1, 2, 1}, goal[2] = {1, 1}, scores[6] = {0.2f, 0.5f, 0.5f, 3, 1, 2};
    const uint32_t done[3] = {4, 5, 6}, wanted[6] = {4, 5, 6, 4, 5, 4};
    double far[4];
    uint32_t leaders[4], taken[6];
    float pairs[24], asked[6] = {1, 2, 3, 4, 5, 6}, signals[4] = {10, 10, 10, 10};
    REQUIRE(elisa_learn_goal_distances(codes, 8, goal, 2, far, 4) == 0 && far[0] == sqrt(2) && far[1] == 1 && far[2] == 0);
    REQUIRE(elisa_learn_goal_choices(scores, 6, 3, leaders, 4) == 0);
    REQUIRE(leaders[0] == 1 && leaders[1] == 2 && leaders[2] == 0 && leaders[3] == 2);
    REQUIRE(elisa_learn_goal_pairs(3, 9) == 6 && elisa_learn_goal_pairs(3, 1) == 3 && elisa_learn_goal_pairs(3, 0) == 0);
    REQUIRE(elisa_learn_goal_pair_choices(codes, 8, 2, done, 3, 9, pairs, 24, taken, 6) == 0);
    REQUIRE(memcmp(taken, wanted, sizeof wanted) == 0);
    /* The last pair goes from the first code to the last. */
    REQUIRE(pairs[20] == 0 && pairs[21] == 0 && pairs[22] == 2 && pairs[23] == 1);
    REQUIRE(elisa_learn_goal_pair_choices(codes, 6, 2, done, 3, 9, pairs, 24, taken, 6) == SHAPE);
    REQUIRE(elisa_learn_goal_hand_back(asked, 6, 3, 1, 2, 0.5f, signals, 4) == 0);
    REQUIRE(signals[0] == 11 && signals[1] == 11.5f && signals[2] == 12.5f && signals[3] == 13);
}

/* A layer of these weights, a row for each output, that answers each row on its own. */
static float *answering(uint64_t *counts, uint64_t inputs, uint64_t outputs, const float *weights, size_t *size) {
    const uint64_t widths[2] = {inputs, outputs}, none = 0;
    uint64_t place[2];
    REQUIRE(elisa_learn_network_describe(counts, 9, 1, widths, 2, &none, 1, &none, 1, 0) == 0);
    *size = (size_t)elisa_learn_network_cells(counts, 9);
    float *cells = calloc(*size, sizeof *cells);
    REQUIRE(cells != NULL && elisa_learn_network_place(counts, 9, 0, 0, place, 2) == 0 && place[1] == inputs * outputs);
    memcpy(cells + place[0], weights, inputs * outputs * sizeof *cells);
    return cells;
}

/* Says the same as the networks of `routes`, and which of the two it was asked for how often. */
static int32_t toward(void *asked, uint64_t rows, const float *codes, const float *goal, uint64_t each, uint32_t *choices, float *vectors, uint32_t *counts) {
    ++((int *)asked)[0];
    REQUIRE(vectors == NULL && each == 2);
    for (uint64_t row = 0; row < rows; ++row) counts[row] = 1, choices[2 * row] = codes[row] < goal[0] ? 2 : 0;
    return 0;
}

static int32_t along(void *asked, uint64_t rows, const float *codes, const uint32_t *choices, const float *vectors, float *later) {
    ++((int *)asked)[1];
    REQUIRE(vectors == NULL);
    for (uint64_t row = 0; row < rows; ++row) later[row] = codes[row] + (float)choices[row] - 1;
    return 0;
}

static int32_t unwilling(void *asked, uint64_t rows, const float *codes, const uint32_t *choices, const float *vectors, float *later) {
    (void)asked, (void)rows, (void)codes, (void)choices, (void)vectors, (void)later;
    return 1;
}

/* On a line, one can go left, stay or go right, or jump by any length. */
static void routes(void) {
    const float moves[4] = {1, -1, 0, 1}, wanted[6] = {10, -10, 0, 0, -10, 10}, jumps[2] = {1, 1}, lengths[6] = {0, 0, -1, 1, 0, 0};
    const float start = 0, goal = 3;
    ElisaLearnGoalAim aim = {.actions = 3, .steps = 5, .proposals = 2, .width = 4, .close = 0.1};
    uint64_t forward[9], inverse[9], steps = 9;
    size_t forward_size, inverse_size;
    uint32_t choices[5], *chosen = choices;
    float codes[5], jumped[5], *forward_cells = answering(forward, 4, 1, moves, &forward_size),
                               *inverse_cells = answering(inverse, 2, 3, wanted, &inverse_size);
    double distance = 9;
#define ROUTE(most, taken, vectors, taken_vectors) elisa_learn_goal_route(forward, 9, forward_cells, forward_size, inverse, 9, inverse_cells, \
        inverse_size, &aim, &start, 1, &goal, 1, taken, taken ? most : 0, vectors, taken_vectors, codes, most, &steps, &distance)
    REQUIRE(ROUTE(5, chosen, NULL, 0) == 0 && steps == 3 && distance == 0);
    for (int step = 0; step < 3; ++step) REQUIRE(choices[step] == 2 && codes[step] == (float)(step + 1));
    aim.steps = 2;
    REQUIRE(ROUTE(2, chosen, NULL, 0) == 0 && steps == 2 && distance == 1);
    REQUIRE(ROUTE(5, chosen, NULL, 0) == SHAPE);
    int asked[2] = {0, 0}, waits = 3;
    ElisaLearnRouteGuide guide = {.context = asked, .propose = toward, .foresee = along};
    const ElisaLearnListener listener = {.context = &waits, .cancelled = impatient};
    aim.steps = 5;
#define GUIDED(counts, count, cells, size, guide, listener) elisa_learn_goal_route_guided(counts, count, cells, size, NULL, 0, NULL, 0, &aim, \
        &start, 1, &goal, 1, guide, listener, choices, 5, NULL, 0, codes, 5, &steps, &distance)
    REQUIRE(GUIDED(NULL, 0, NULL, 0, &guide, NULL) == 0 && steps == 3 && distance == 0 && asked[0] == 3 && asked[1] == 3);
    for (int step = 0; step < 3; ++step) REQUIRE(choices[step] == 2 && codes[step] == (float)(step + 1));
    REQUIRE(GUIDED(forward, 9, forward_cells, forward_size, &guide, NULL) == 0 && steps == 3 && asked[0] == 6 && asked[1] == 3);
    REQUIRE(GUIDED(NULL, 0, NULL, 0, &guide, &listener) == GIVEN_UP);
    REQUIRE(GUIDED(NULL, 0, NULL, 0, NULL, NULL) == SHAPE);
    steps = 0, distance = 9;
    REQUIRE(elisa_learn_goal_route_guided(NULL, 0, NULL, 0, NULL, 0, NULL, 0, &aim, &start, 1, &goal, 1, &guide, NULL, choices, 2, NULL, 0,
                                          codes, 2, &steps, &distance) == FULL && steps == 3 && distance == 9);
    guide.foresee = unwilling;
    REQUIRE(GUIDED(NULL, 0, NULL, 0, &guide, NULL) == GIVEN_UP);
    aim.steps = 2, aim.proposals = 0;
    REQUIRE(ROUTE(2, chosen, NULL, 0) == SETTING);
    free(forward_cells), free(inverse_cells);
    forward_cells = answering(forward, 2, 1, jumps, &forward_size), inverse_cells = answering(inverse, 2, 3, lengths, &inverse_size);
    aim = (ElisaLearnGoalAim){.actions = 1, .parts = 1, .steps = 5, .proposals = 2, .width = 4, .close = 0.1};
    REQUIRE(ROUTE(5, (uint32_t *)NULL, jumped, 5) == 0 && steps == 1 && distance == 0 && jumped[0] == 3 && codes[0] == 3);
    free(forward_cells), free(inverse_cells);
}

static void kept(World world, const char *path) {
    World copy = begun();
    char missing[512];
    memcpy(copy.counts, world.counts, world.length * sizeof *copy.counts);
    memcpy(copy.cells, world.cells, world.size * sizeof *copy.cells);
    REQUIRE(elisa_learn_world_save(WHOLE(world), path) == 0 && elisa_learn_world_load(WHOLE(copy), path) == 0);
    REQUIRE(memcmp(world.memory, copy.memory, world.remembered * sizeof *copy.memory) == 0);
    snprintf(missing, sizeof missing, "%s_that_is_not_there", path);
    REQUIRE(elisa_learn_world_load(WHOLE(copy), missing) == STORAGE);
    copy.remembered -= 1;
    REQUIRE(elisa_learn_world_load(WHOLE(copy), path) == FORMAT && elisa_learn_world_reset(WHOLE(copy)) == SHAPE);
    ended(copy);
}

/* One file holds the network, the memory, the rule and what kind of actions there are. */
static void kept_whole(World world, const char *path) {
    World copy = begun();
    ElisaLearnWorldRule own = rule, found = {0};
    uint64_t sizes[3] = {0};
    uint32_t vectors = 0;
    own.weight_decay = 0.25, own.tau_m = 2, own.tau_r = 3, own.threads = 4;
    REQUIRE(elisa_learn_world_save_whole(WHOLE(world), &own, 1, path) == 0);
    REQUIRE(elisa_learn_world_whole_sizes(path, sizes, 2) == SHAPE && elisa_learn_world_whole_sizes(path, sizes, 3) == 0);
    REQUIRE(sizes[0] == world.length && sizes[1] == world.size && sizes[2] == world.remembered);
    REQUIRE(elisa_learn_world_load_whole(WHOLE(copy), &found, &vectors, 1, path) == 0 && vectors == 1);
    REQUIRE(memcmp(&own, &found, sizeof own) == 0 && memcmp(world.counts, copy.counts, world.length * sizeof *copy.counts) == 0);
    REQUIRE(memcmp(world.cells, copy.cells, world.size * sizeof *copy.cells) == 0);
    REQUIRE(memcmp(world.memory, copy.memory, world.remembered * sizeof *copy.memory) == 0);
    REQUIRE(elisa_learn_world_load(WHOLE(copy), path) == FORMAT);
    own.dt = 0;
    REQUIRE(elisa_learn_world_save_whole(WHOLE(world), &own, 0, path) == FORMAT);
    ended(copy);
}

static void refused(World world) {
    const uint32_t choice = 3;
    const float observations[BATCH] = {0};
    ElisaLearnWorldShape none = shape;
    ElisaLearnWorldRule still = rule;
    double losses[3];
    still.dt = 0;
    none.floor = 0;
    REQUIRE(elisa_learn_world_begin(WHOLE(world), &none) == SETTING);
    REQUIRE(elisa_learn_world_change(WHOLE(world), 0, 0.5) == SETTING && elisa_learn_world_change(WHOLE(world), 0.1, 1) == SETTING);
    REQUIRE(elisa_learn_world_predict(WHOLE(world), &rule, &choice, 1, NOTHING, 1.0) == SHAPE);
    REQUIRE(elisa_learn_world_predict(WHOLE(world), &still, &choice, 1, NOTHING, 1.0) == SETTING);
    REQUIRE(elisa_learn_world_predict(WHOLE(world), &rule, &choice, 1, NOTHING, 0.0) == SETTING);
    REQUIRE(elisa_learn_world_learn(WHOLE(world), &rule, observations, BATCH, NOTHING, NOTHING, NOTHING, NOTHING, NOTHING, losses, 3) == SHAPE);
}

/* The arrays of a model that the library owns. */
static World lent_by(uint64_t number) {
    uint64_t found[6];
    REQUIRE(elisa_learn_owned_world_lend(number, found, 6) == 0);
    return (World){.counts = (uint64_t *)(uintptr_t)found[0], .cells = (float *)(uintptr_t)found[2], .memory = (double *)(uintptr_t)found[4],
                   .length = (size_t)found[1], .size = (size_t)found[3], .remembered = (size_t)found[5]};
}

static void same(World left, World right) {
    REQUIRE(left.length == right.length && left.size == right.size && left.remembered == right.remembered);
    REQUIRE(memcmp(left.counts, right.counts, left.length * sizeof *left.counts) == 0);
    REQUIRE(memcmp(left.cells, right.cells, left.size * sizeof *left.cells) == 0);
    REQUIRE(memcmp(left.memory, right.memory, left.remembered * sizeof *left.memory) == 0);
}

/* A model that the library makes, keeps, copies and loads is the one that a program puts together from arrays. */
static void owned(const char *path) {
    const uint64_t hidden[1] = {HIDDEN}, nothing[1] = {0};
    uint64_t number = 0, copy = 0, loaded = 0, refused_number = 0;
    uint32_t vectors = 9;
    double losses[3], again[3];
    ElisaLearnWorldRule found = {0}, wrong = rule;
    ElisaLearnWorldShape unfit = shape;
    World apart = begun();
    REQUIRE(elisa_learn_network_begin(apart.counts, apart.length, apart.cells, apart.size, shape.seed) == 0);
    REQUIRE(elisa_learn_owned_world_open(&shape, &rule, 0, BATCH, hidden, 1, &number, 1) == 0);
    same(lent_by(number), apart);
    taught(lent_by(number), 2, losses), taught(apart, 2, again);
    REQUIRE(memcmp(losses, again, sizeof losses) == 0);
    REQUIRE(elisa_learn_owned_world_copy(number, &copy, 1) == 0);
    REQUIRE(elisa_learn_owned_world_save(number, path) == 0 && elisa_learn_owned_world_load(path, &loaded, 1) == 0);
    taught(lent_by(number), 1, losses);
    same(lent_by(copy), apart);
    same(lent_by(loaded), apart);
    REQUIRE(elisa_learn_owned_world_rule(loaded, &found, &vectors, 1) == 0 && vectors == 0);
    REQUIRE(found.eta == rule.eta && found.adam == 1 && found.momentum == rule.momentum && found.epsilon == rule.epsilon);

    uint64_t record = 0, places[4];
    REQUIRE(elisa_learn_world_record_over(apart.memory, apart.remembered, &rule, &record, 1) == 0 && elisa_learn_world_record_lend(record, places, 4) == 0);
    REQUIRE(places[1] == apart.remembered && memcmp((void *)(uintptr_t)places[0], apart.memory, apart.remembered * sizeof *apart.memory) == 0);
    found = *(ElisaLearnWorldRule *)(uintptr_t)places[2];
    REQUIRE(places[3] == 1 && found.eta == rule.eta && found.adam == 1 && found.second_decay == rule.second_decay && found.epsilon == rule.epsilon);
    REQUIRE(elisa_learn_world_record_close(record) == 0 && elisa_learn_world_record_over(NOTHING, &rule, &record, 1) == SHAPE);

    wrong.dt = 0, unfit.features = 0;
    REQUIRE(elisa_learn_owned_world_open(&shape, &wrong, 0, BATCH, hidden, 1, &refused_number, 1) == SETTING);
    REQUIRE(elisa_learn_owned_world_open(&unfit, &rule, 0, BATCH, hidden, 1, &refused_number, 1) == SETTING);
    unfit.features = UINT64_MAX;
    REQUIRE(elisa_learn_owned_world_open(&unfit, &rule, 0, BATCH, hidden, 1, &refused_number, 1) == SHAPE);
    REQUIRE(elisa_learn_owned_world_open(&shape, &rule, 0, BATCH, nothing, 1, &refused_number, 1) == SHAPE);
    REQUIRE(elisa_learn_owned_world_open(&shape, &rule, 0, 0, hidden, 1, &refused_number, 1) == SHAPE);
    REQUIRE(elisa_learn_owned_world_save(0, path) == SHAPE && elisa_learn_owned_world_copy(0, &refused_number, 1) == SHAPE);
    REQUIRE(elisa_learn_owned_world_load("build/library_test", &refused_number, 1) == STORAGE && refused_number == 0);
    REQUIRE(elisa_learn_owned_world_close(number) == 0 && elisa_learn_owned_world_close(copy) == 0);
    REQUIRE(elisa_learn_owned_world_close(loaded) == 0 && elisa_learn_owned_world_close(0) == 0);
    ended(apart);
}

int main(int count, char **arguments) {
    double early[3], late[3];
    World world = begun();
    REQUIRE(count == 2);
    taught(world, 1, early);
    taught(world, 1500, late);
    REQUIRE(late[0] < early[0] - 1 && late[1] < 0.2 * early[1] && late[2] < 0.1 * early[2]);
    followed(world);
    recorded(world);
    planned(world);
    agreed(world);
    judged(world);
    kept(world, arguments[1]);
    kept_whole(world, arguments[1]);
    owned(arguments[1]);
    refused(world);
    ended(world);
    aimed();
    ways();
    routes();
    puts("worlds: ok");
    return 0;
}
