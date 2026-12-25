/* Teaches a network to act from whole rollouts, stops in the middle of one and carries on, through the headers alone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_networks.h"
#include "elisa_learn_policies.h"

enum { ROWS = 16, INPUTS = 3, HIDDEN = 16, ACTIONS = 2, LAYERS = 2, COUNTS = 13, ROOM = 4, ROLLOUTS = 60 };
enum { SHAPE = 1, CANCELLED = 5, SETTING = 11, UNSTARTED = 30, FULL = 32, RUNNING = 56 };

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

typedef struct {
    uint64_t counts[COUNTS], choice_count, cell_count;
    uint32_t *choices;
    float *cells;
} Record;

/* What the library's functions take for a network and for a record. */
#define NET(network) (network).counts, (network).length, (network).cells, (network).size
#define WHOLE(record) (record).counts, COUNTS, (record).choices, (record).choice_count, (record).cells, (record).cell_count

static const ElisaLearnRolloutRule rule = {.dt = 0.1, .tau_m = 0.1, .tau_r = 0.1, .eta = 0.02, .momentum = 0.9,
                                           .second_decay = 0.999, .epsilon = 1e-8, .adam = 1};

static Network begun(void) {
    const uint64_t widths[LAYERS + 1] = {INPUTS, HIDDEN, ACTIONS + 1}, activations[LAYERS] = {1, 0}, extras[LAYERS] = {0, 0};
    Network network = {NULL, NULL, (size_t)elisa_learn_network_counts(LAYERS), 0};
    network.counts = calloc(network.length, sizeof *network.counts);
    REQUIRE(network.counts != NULL);
    REQUIRE(elisa_learn_network_describe(network.counts, network.length, ROWS, widths, LAYERS + 1, activations, LAYERS, extras,
                                         LAYERS, 2) == 0);
    network.size = (size_t)elisa_learn_network_cells(network.counts, network.length);
    network.cells = calloc(network.size, sizeof *network.cells);
    REQUIRE(network.cells != NULL && elisa_learn_network_begin(NET(network), 1) == 0);
    return network;
}

static void lent(Record *record) {
    record->choices = calloc(record->choice_count, sizeof *record->choices);
    record->cells = calloc(record->cell_count, sizeof *record->cells);
    REQUIRE(record->choices != NULL && record->cells != NULL);
}

static Record recorded(const Network *network, uint64_t room) {
    ElisaLearnRolloutAims aims = {.discount = 0.9f, .reach = 0.95f, .entropy = 0.01f, .guess = 0.5f, .even = 1, .seed = 3};
    Record record = {{0}, 0, 0, NULL, NULL};
    REQUIRE(elisa_learn_rollout_sizes(network->counts, network->length, room, &record.choice_count, 1, &record.cell_count, 1) == 0);
    lent(&record);
    REQUIRE(elisa_learn_rollout_begin(WHOLE(record), network->counts, network->length, room, &aims) == 0);
    return record;
}

static void released(Record *record) {
    free(record->choices);
    free(record->cells);
}

static int stepped(Network *network, Record *record, const float *rewards, const uint32_t *ended, const float *seen,
                   uint32_t *actions) {
    return elisa_learn_rollout_step(NET(*network), WHOLE(*record), (ElisaLearnRolloutRule *)&rule, rewards, ROWS, NULL, 0, ended,
                                    ended ? ROWS : 0, seen, ROWS * INPUTS, actions, ROWS);
}

static int learned(Network *network, Record *record, double *report) {
    return elisa_learn_rollout_learn(NET(*network), WHOLE(*record), (ElisaLearnRolloutRule *)&rule, 1, report, 4);
}

typedef struct {
    uint32_t draw, sides[ROWS], stops;
    double pays[ROWS];
    /* A network to read at every turn, and its copy, which nobody may use meanwhile, or 0. */
    uint64_t read, copy;
} World;

/* A light on one of two sides at the start of a rollout. Choosing its side pays with the last of the ROOM - 1 steps. */
static int32_t lit(void *context, ElisaLearnTurn *turn) {
    World *world = context;
    uint64_t found[4];
    if (world->stops && --world->stops == 0) return 1;
    REQUIRE(world->read == 0 || elisa_learn_network_lend(world->read, found, 4) == 0);
    REQUIRE(world->copy == 0 || elisa_learn_device_network_rest(world->copy, NULL, 0) == RUNNING);
    memset(turn->observations, 0, ROWS * INPUTS * sizeof *turn->observations);
    for (int row = 0; row < ROWS; row++) {
        if (turn->number == 0) {
            world->draw = world->draw * 1664525u + 1013904223u;
            world->sides[row] = world->draw >> 31;
            turn->observations[row * INPUTS + world->sides[row]] = turn->observations[row * INPUTS + 2] = 1;
        }
        if (turn->number == 1) world->pays[row] = turn->actions[row] == world->sides[row];
        turn->rewards[row] = turn->number == ROOM - 1 ? world->pays[row] : 0;
        turn->ended[row] = turn->number == ROOM - 1;
    }
    return 0;
}

/* Many rollouts in one call end where the same ones do that are taken step by step. */
static void practised(void) {
    static double reports[4 * ROLLOUTS];
    Network network = begun(), other = begun();
    Record record = recorded(&network, ROOM), again = recorded(&other, ROOM);
    World world = {.draw = 5}, by_hand = {.draw = 5};
    ElisaLearnEnvironment environment = {.context = &world, .answer = lit};
    uint64_t completed = 9;
#define PRACTISE(steps, count)                                                                                               \
    elisa_learn_rollout_practise(NET(network), WHOLE(record), (ElisaLearnRolloutRule *)&rule, &environment, steps, 1, reports, \
                                 4 * (count), &completed, 1, NULL)
    REQUIRE(PRACTISE(ROOM - 1, ROLLOUTS) == 0 && completed == ROLLOUTS);

    float rewards[ROWS], seen[ROWS * INPUTS];
    double wide[ROWS], elapsed[ROWS], report[4];
    uint32_t actions[ROWS], ended[ROWS];
    ElisaLearnTurn turn = {.environments = ROWS, .inputs = INPUTS, .critics = 1, .actions = actions, .rewards = wide,
                           .elapsed = elapsed, .ended = ended, .observations = seen};
    for (int rollout = 0; rollout < ROLLOUTS; rollout++) {
        turn.number = 0;
        REQUIRE(lit(&by_hand, &turn) == 0);
        REQUIRE(elisa_learn_rollout_start(NET(other), WHOLE(again), (ElisaLearnRolloutRule *)&rule, seen, ROWS * INPUTS, actions,
                                          ROWS) == 0);
        for (turn.number = 1; turn.number < ROOM; turn.number++) {
            REQUIRE(lit(&by_hand, &turn) == 0);
            for (int row = 0; row < ROWS; row++) rewards[row] = (float)wide[row];
            REQUIRE(stepped(&other, &again, rewards, ended, seen, actions) == 0);
        }
        REQUIRE(learned(&other, &again, report) == 0 && memcmp(report, reports + 4 * rollout, sizeof report) == 0);
    }
    REQUIRE(memcmp(network.cells, other.cells, network.size * sizeof *network.cells) == 0);
    REQUIRE(memcmp(network.counts, other.counts, network.length * sizeof *network.counts) == 0);
    REQUIRE(reports[4 * ROLLOUTS - 4] > 0.28 && reports[0] < 0.25);

    /* An environment that ends the call leaves the rollouts before learned. */
    world.stops = 2 * ROOM + 2;
    REQUIRE(PRACTISE(ROOM - 1, ROLLOUTS) == CANCELLED && completed == 2);
    REQUIRE(PRACTISE(ROOM, 1) == FULL && PRACTISE(0, 1) == UNSTARTED);
#undef PRACTISE
    released(&record);
    released(&again);
    free(network.counts);
    free(network.cells);
    free(other.counts);
    free(other.cells);
}

/* One rollout learned from by fading traces, in one call and step by step. Without traces it is learned from exactly. */
static void faded(void) {
    const float decay = 0.9f, many[] = {0.9f, 0.9f}, beyond = 1.5f;
    double report[4], reports[3][4];
    uint64_t completed;
    Network networks[3];
    Record records[3];
#define FADE(place, decays, count)                                                                                             \
    elisa_learn_rollout_practise_by_traces(NET(networks[place]), WHOLE(records[place]), (ElisaLearnRolloutRule *)&rule, decays, \
                                           count, &environment, ROOM - 1, 1, reports[place], 4, &completed, 1, NULL)
    for (int place = 0; place < 3; place++) {
        World world = {.draw = 5};
        ElisaLearnEnvironment environment = {.context = &world, .answer = lit};
        networks[place] = begun();
        records[place] = recorded(&networks[place], ROOM);
        REQUIRE(FADE(place, &beyond, 1) == SETTING && FADE(place, many, 2) == SHAPE);
        world = (World){.draw = 5};
        if (place == 0) REQUIRE(FADE(place, &decay, 1) == 0);
        if (place == 1) REQUIRE(FADE(place, NULL, 0) == 0);
        if (place == 2)
            REQUIRE(elisa_learn_rollout_practise(NET(networks[2]), WHOLE(records[2]), (ElisaLearnRolloutRule *)&rule, &environment,
                                                 ROOM - 1, 1, reports[2], 4, &completed, 1, NULL) == 0);
        REQUIRE(elisa_learn_rollout_learn_by_traces(NET(networks[place]), WHOLE(records[place]), (ElisaLearnRolloutRule *)&rule,
                                                    &decay, 1, 1, report, 4) == UNSTARTED);
    }
#undef FADE
    const size_t size = networks[0].size * sizeof *networks[0].cells;
    REQUIRE(memcmp(networks[1].cells, networks[2].cells, size) == 0 && memcmp(networks[0].cells, networks[1].cells, size) != 0);
    REQUIRE(memcmp(reports[0], reports[1], sizeof report) == 0);
    for (int place = 0; place < 3; place++) {
        released(&records[place]);
        free(networks[place].counts);
        free(networks[place].cells);
    }
}

/* The same rollouts with the network on a GPU of the backend `kind` in `folder`: it learns the task, and comes back whole. */
static void practised_on_a_device(const char *kind, const char *folder) {
    static double reports[4 * ROLLOUTS];
    Network network = begun();
    Record record = recorded(&network, ROOM);
    World world = {.draw = 5};
    ElisaLearnEnvironment environment = {.context = &world, .answer = lit};
    uint64_t completed = 9, device = 0;
    uint32_t cancelled = 0;
    uint8_t message[256] = "";
#define PRACTISE_ON(device)                                                                                                     \
    elisa_learn_rollout_practise_device(NET(network), WHOLE(record), (ElisaLearnRolloutRule *)&rule, &environment, ROOM - 1, 1, \
                                        reports, 4 * ROLLOUTS, &completed, 1, device, message, sizeof message, &cancelled)
    REQUIRE(PRACTISE_ON(0) == SHAPE);
    if (kind != NULL) {
        REQUIRE(elisa_learn_device_open(kind, folder, &device, 1, message, sizeof message) == 0);
        REQUIRE(PRACTISE_ON(device) == 0 && completed == ROLLOUTS && message[0] == 0);
        REQUIRE(network.counts[2] == ROLLOUTS * 2 * ROOM && network.counts[3] == ROLLOUTS);
        double first = 0, last = 0;
        for (int number = 0; number < 10; number++) {
            first += reports[4 * number] / 10;
            last += reports[4 * (ROLLOUTS - 1 - number)] / 10;
        }
        REQUIRE(last > first);
        cancelled = 1;
        REQUIRE(PRACTISE_ON(device) == CANCELLED && completed == 0);
        elisa_learn_device_close(device);
    }
    released(&record);
    free(network.counts);
    free(network.cells);
}

static double furthest(const Network *network, uint64_t owned) {
    uint64_t found[4];
    double most = 0;
    REQUIRE(elisa_learn_network_lend(owned, found, 4) == 0 && found[3] == network->size);
    const float *cells = (const float *)(uintptr_t)found[2];
    for (size_t cell = 0; cell < network->size; cell++) most = fmax(most, fabs((double)cells[cell] - network->cells[cell]));
    return most;
}

/* The same rollouts on a copy that stays on the GPU: many in one call, and one that was taken here and is learned there. */
static void practised_on_a_copy(const char *kind, const char *folder) {
    static double reports[4 * ROLLOUTS], expected[4 * ROLLOUTS];
    Network network = begun();
    Record record = recorded(&network, ROOM), again = recorded(&network, ROOM);
    World world = {.draw = 5}, same = {.draw = 5};
    ElisaLearnEnvironment environment = {.context = &world, .answer = lit}, other = {.context = &same, .answer = lit};
    ElisaLearnRolloutRule *paced = (ElisaLearnRolloutRule *)&rule;
    uint64_t completed = 9, device = 0, owned = 0, copy = 0;
    uint32_t cancelled = 0, actions[ROWS];
    uint8_t message[256] = "";
    double report[4], wanted[4];
#define PRACTISE_THERE(copy)                                                                                               \
    elisa_learn_device_network_rollout_practise(copy, WHOLE(record), paced, &environment, ROOM - 1, 1, reports, 4 * ROLLOUTS, \
                                                &completed, 1, message, sizeof message, &cancelled)
#define LEARN_THERE() elisa_learn_device_network_rollout_learn(copy, WHOLE(again), paced, 1, report, 4, message, sizeof message)
    REQUIRE(PRACTISE_THERE(0) == SHAPE);
    REQUIRE(elisa_learn_device_open(kind, folder, &device, 1, message, sizeof message) == 0);
    REQUIRE(elisa_learn_network_own(NET(network), &owned, 1) == 0);
    REQUIRE(elisa_learn_device_network_open(owned, device, &copy, 1, message, sizeof message) == 0);
    REQUIRE(LEARN_THERE() == UNSTARTED);
    cancelled = 1;
    REQUIRE(PRACTISE_THERE(copy) == CANCELLED && completed == 0 && furthest(&network, owned) == 0);
    cancelled = 0;
    world = same;
    /* Whoever reads the network meanwhile does not keep others from its latest weights. */
    world.read = owned, world.copy = copy;
    released(&record);
    record = recorded(&network, ROOM);
    REQUIRE(PRACTISE_THERE(copy) == 0 && completed == ROLLOUTS && message[0] == 0);
    REQUIRE(elisa_learn_rollout_practise_device(NET(network), WHOLE(again), paced, &other, ROOM - 1, 1, expected, 4 * ROLLOUTS, &completed, 1,
                                                device, message, sizeof message, &cancelled) == 0);
    for (int number = 0; number < 4 * ROLLOUTS; number++) REQUIRE(fabs(reports[number] - expected[number]) < 1e-6);
    REQUIRE(furthest(&network, owned) < 1e-6);

    static const float seen[ROWS * INPUTS] = {1, 0, 1, 0, 1, 1}, pays[ROWS] = {1, 0, 0, 1};
    REQUIRE(elisa_learn_rollout_start(NET(network), WHOLE(again), paced, seen, ROWS * INPUTS, actions, ROWS) == 0);
    for (int step = 1; step < ROOM; step++) REQUIRE(stepped(&network, &again, pays, NULL, seen, actions) == 0);
    memcpy(record.counts, again.counts, sizeof record.counts);
    memcpy(record.choices, again.choices, record.choice_count * sizeof *record.choices);
    memcpy(record.cells, again.cells, record.cell_count * sizeof *record.cells);
    REQUIRE(LEARN_THERE() == 0 && learned(&network, &record, wanted) == 0);
    for (int number = 0; number < 4; number++) REQUIRE(fabs(report[number] - wanted[number]) < 1e-5);
    /* Without the activity that the last steps left, which was here in one of them, the two are the same. */
    uint64_t found[4];
    REQUIRE(elisa_learn_network_lend(owned, found, 4) == 0);
    elisa_learn_network_rest((uint64_t *)(uintptr_t)found[0], found[1], (float *)(uintptr_t)found[2], found[3]);
    elisa_learn_network_rest(NET(network));
    REQUIRE(furthest(&network, owned) < 1e-4);
#undef PRACTISE_THERE
#undef LEARN_THERE
    elisa_learn_device_network_close(copy);
    REQUIRE(elisa_learn_network_disown(owned) == 0);
    elisa_learn_device_close(device);
    released(&record);
    released(&again);
    free(network.counts);
    free(network.cells);
}

/* A borrower that has the library act and learn with the trainer it was lent gets the rollouts of a copy. */
static void practised_with_a_lent_trainer(const char *kind, const char *folder) {
    enum { WORDS = 64 * LAYERS, PAIRS = 2 * LAYERS };
    static double reports[4 * ROLLOUTS], expected[4 * ROLLOUTS];
    Network network = begun();
    Record record = recorded(&network, ROOM), other = recorded(&network, ROOM);
    World world = {.draw = 5}, same = {.draw = 5};
    ElisaLearnEnvironment environment = {.context = &world, .answer = lit}, others = {.context = &same, .answer = lit};
    ElisaLearnRolloutRule *paced = (ElisaLearnRolloutRule *)&rule;
    ElisaLearnLentTrainer trainer = {0};
    uint64_t completed = 9, device = 0, owned[2] = {0}, copies[2] = {0}, found[4];
    uint32_t layers[WORDS], ranges[PAIRS], actions[ROWS];
    uint8_t message[256] = "";
    double report[4], wanted[4];
    REQUIRE(elisa_learn_device_open(kind, folder, &device, 1, message, sizeof message) == 0);
    for (int place = 0; place < 2; place++) {
        REQUIRE(elisa_learn_network_own(NET(network), &owned[place], 1) == 0);
        REQUIRE(elisa_learn_device_network_open(owned[place], device, &copies[place], 1, message, sizeof message) == 0);
    }
    const size_t words = (size_t)elisa_learn_device_network_lent_words(copies[0]);
    REQUIRE(words <= WORDS);
    REQUIRE(elisa_learn_device_network_lend(copies[0], 1, &trainer, layers, words, ranges, PAIRS, message, sizeof message) == 0);
    const uint64_t live[4] = {trainer.library, trainer.trainer, (uint64_t)(uintptr_t)layers, trainer.state};
#define LEARN_LIVE()                                                                                                                \
    elisa_learn_rollout_learn_live(live, 4, network.counts, network.length, ranges, PAIRS, WHOLE(record), paced, 1, report, 4, message, \
                                   sizeof message)
    REQUIRE(LEARN_LIVE() == UNSTARTED);
    REQUIRE(elisa_learn_rollout_practise_live(live, 4, network.counts, network.length, ranges, PAIRS, WHOLE(record), paced, &environment,
                                              ROOM - 1, 1, reports, 4 * ROLLOUTS, &completed, 1, message, sizeof message, NULL) == 0);
    REQUIRE(completed == ROLLOUTS);
    REQUIRE(elisa_learn_device_network_rollout_practise(copies[1], WHOLE(other), paced, &others, ROOM - 1, 1, expected, 4 * ROLLOUTS,
                                                        &completed, 1, message, sizeof message, NULL) == 0);
    REQUIRE(completed == ROLLOUTS && memcmp(reports, expected, sizeof reports) == 0);

    static const float seen[ROWS * INPUTS] = {1, 0, 1, 0, 1, 1}, pays[ROWS] = {1, 0, 0, 1};
    REQUIRE(elisa_learn_rollout_start(NET(network), WHOLE(record), paced, seen, ROWS * INPUTS, actions, ROWS) == 0);
    for (int step = 1; step < ROOM; step++) REQUIRE(stepped(&network, &record, pays, NULL, seen, actions) == 0);
    memcpy(other.counts, record.counts, sizeof other.counts);
    memcpy(other.choices, record.choices, other.choice_count * sizeof *other.choices);
    memcpy(other.cells, record.cells, other.cell_count * sizeof *other.cells);
    REQUIRE(LEARN_LIVE() == 0);
#undef LEARN_LIVE
    REQUIRE(elisa_learn_device_network_rollout_learn(copies[1], WHOLE(other), paced, 1, wanted, 4, message, sizeof message) == 0);
    REQUIRE(memcmp(report, wanted, sizeof report) == 0);
    REQUIRE(elisa_learn_device_network_return(copies[0], &(ElisaLearnOutsideWork){0}) == 0);
    /* Both networks have learned the same. */
    REQUIRE(elisa_learn_network_lend(owned[1], found, 4) == 0 && found[3] == network.size);
    memcpy(network.cells, (const float *)(uintptr_t)found[2], network.size * sizeof *network.cells);
    REQUIRE(furthest(&network, owned[0]) == 0);
    for (int place = 0; place < 2; place++) {
        elisa_learn_device_network_close(copies[place]);
        REQUIRE(elisa_learn_network_disown(owned[place]) == 0);
    }
    elisa_learn_device_close(device);
    released(&record);
    released(&other);
    free(network.counts);
    free(network.cells);
}

/* The arrays of a learner that the library owns. */
static Record lent_by(uint64_t number) {
    uint64_t found[6];
    REQUIRE(elisa_learn_owned_rollout_lend(number, found, 6) == 0 && found[1] == COUNTS);
    Record record = {{0}, found[3], found[5], (uint32_t *)(uintptr_t)found[2], (float *)(uintptr_t)found[4]};
    memcpy(record.counts, (const uint64_t *)(uintptr_t)found[0], sizeof record.counts);
    return record;
}

static void alike(Record left, Record right) {
    REQUIRE(left.choice_count == right.choice_count && left.cell_count == right.cell_count);
    REQUIRE(memcmp(left.counts, right.counts, sizeof left.counts) == 0);
    REQUIRE(memcmp(left.choices, right.choices, left.choice_count * sizeof *left.choices) == 0);
    REQUIRE(memcmp(left.cells, right.cells, left.cell_count * sizeof *left.cells) == 0);
}

/* A world in which somebody tries to change the learner that practises there. */
typedef struct {
    World world;
    uint64_t learner;
} Watched;

static int32_t lit_and_tried(void *context, ElisaLearnTurn *turn) {
    Watched *watched = context;
    uint64_t steps = 9;
    REQUIRE(elisa_learn_owned_rollout_steps(watched->learner, &steps, 1) == 0 && steps < ROOM);
    REQUIRE(elisa_learn_owned_rollout_finish(watched->learner) == RUNNING);
    REQUIRE(elisa_learn_owned_rollout_room(watched->learner, 2 * ROOM) == RUNNING);
    REQUIRE(elisa_learn_owned_rollout_close(watched->learner) == RUNNING);
    return lit(&watched->world, turn);
}

/* Learners by their numbers do what those in arrays do, and find room themselves. */
static void owned(const char *path) {
    enum { STEPS = 40 };
    static const float pays[ROWS] = {1, 0, 0, 1};
    static double reports[4 * ROLLOUTS], expected[4 * ROLLOUTS];
    const ElisaLearnRolloutAims aims = {.discount = 0.9f, .reach = 0.95f, .entropy = 0.01f, .guess = 0.5f, .even = 1};
    ElisaLearnRolloutRule *paced = (ElisaLearnRolloutRule *)&rule;
    Network network = begun(), other = begun();
    Record record = recorded(&other, ROOM);
    uint64_t number = 0, second = 0, loaded = 0, elsewhere = 0, completed = 0, steps = 0;
    uint32_t actions[ROWS], others[ROWS];
    double report[4], wanted[4];
    REQUIRE(elisa_learn_owned_rollout_open(network.counts, network.length, (ElisaLearnRolloutAims *)&aims, 3, &number, 1) == 0);

    Watched watched = {{.draw = 5}, number};
    World world = {.draw = 5};
    ElisaLearnEnvironment tried = {.context = &watched, .answer = lit_and_tried}, environment = {.context = &world, .answer = lit};
    REQUIRE(elisa_learn_owned_rollout_practise(number, NET(network), paced, NULL, 0, &tried, ROOM - 1, 1, reports, 4 * ROLLOUTS,
                                               &completed, 1, NULL) == 0);
    REQUIRE(completed == ROLLOUTS);
    REQUIRE(elisa_learn_rollout_practise(NET(other), WHOLE(record), paced, &environment, ROOM - 1, 1, expected, 4 * ROLLOUTS,
                                         &completed, 1, NULL) == 0);
    REQUIRE(memcmp(reports, expected, sizeof reports) == 0);
    REQUIRE(memcmp(network.cells, other.cells, network.size * sizeof *network.cells) == 0);
    alike(lent_by(number), record);

    /* A rollout that is longer than there is room for. */
    released(&record);
    REQUIRE(elisa_learn_owned_rollout_over(other.counts, other.length, WHOLE(lent_by(number)), &second, 1) == 0);
    REQUIRE(elisa_learn_owned_rollout_room(second, 2 * STEPS) == 0);
    for (int step = 0; step < STEPS; step++) {
        float seen[ROWS * INPUTS];
        for (int place = 0; place < ROWS * INPUTS; place++) seen[place] = (float)((step * 13 + place * 5) % 11) / 11;
        if (step == 0) {
            REQUIRE(elisa_learn_owned_rollout_step(number, NET(network), paced, pays, ROWS, NULL, 0, NULL, 0, seen, ROWS * INPUTS,
                                                   actions, ROWS) == UNSTARTED);
            REQUIRE(elisa_learn_owned_rollout_start(number, NET(network), paced, seen, ROWS * INPUTS, actions, ROWS) == 0);
            REQUIRE(elisa_learn_owned_rollout_start(second, NET(other), paced, seen, ROWS * INPUTS, others, ROWS) == 0);
        } else {
            REQUIRE(elisa_learn_owned_rollout_step(number, NET(network), paced, pays, ROWS, NULL, 0, NULL, 0, seen, ROWS * INPUTS,
                                                   actions, ROWS) == 0);
            REQUIRE(elisa_learn_owned_rollout_step(second, NET(other), paced, pays, ROWS, NULL, 0, NULL, 0, seen, ROWS * INPUTS,
                                                   others, ROWS) == 0);
        }
        REQUIRE(memcmp(actions, others, sizeof actions) == 0);
    }
    REQUIRE(elisa_learn_owned_rollout_steps(number, &steps, 1) == 0 && steps == STEPS - 1);
    REQUIRE(elisa_learn_owned_rollout_room(number, STEPS - 1) == SHAPE && elisa_learn_owned_rollout_room(number, STEPS) == 0);

    /* In the middle of it, a copy and a file hold the same, and the file only fits a network of the same shape. */
    REQUIRE(elisa_learn_owned_rollout_save(number, path) == 0);
    REQUIRE(elisa_learn_owned_rollout_load(path, NULL, 0, &loaded, 1) == SHAPE);
    REQUIRE(elisa_learn_owned_rollout_load(path, network.counts, network.length, &loaded, 1) == 0);
    alike(lent_by(loaded), lent_by(number));
    REQUIRE(elisa_learn_owned_rollout_close(loaded) == 0 && elisa_learn_owned_rollout_copy(number, &loaded, 1) == 0);
    alike(lent_by(loaded), lent_by(number));
    REQUIRE(elisa_learn_owned_rollout_learn(number, NET(network), paced, NULL, 0, 1, report, 4) == 0);
    REQUIRE(elisa_learn_owned_rollout_learn(second, NET(other), paced, NULL, 0, 1, wanted, 4) == 0);
    REQUIRE(memcmp(report, wanted, sizeof report) == 0);
    REQUIRE(memcmp(network.cells, other.cells, network.size * sizeof *network.cells) == 0);

    /* A network that ran elsewhere only tells what it answered. */
    static const float seen[ROWS * INPUTS], rates[ROWS * (ACTIONS + 1)];
    REQUIRE(elisa_learn_owned_rollout_open_elsewhere(ROWS, INPUTS, ACTIONS + 1, (ElisaLearnRolloutAims *)&aims, 3, &elsewhere, 1) == 0);
    for (int step = 0; step < STEPS; step++)
        REQUIRE(elisa_learn_owned_rollout_note(elsewhere, rates, ROWS * (ACTIONS + 1), pays, step ? ROWS : 0, NULL, 0, NULL, 0, seen,
                                               ROWS * INPUTS, actions, ROWS) == 0);
    REQUIRE(elisa_learn_owned_rollout_steps(elsewhere, &steps, 1) == 0 && steps == STEPS - 1);
    REQUIRE(elisa_learn_owned_rollout_finish(elsewhere) == 0);
    REQUIRE(elisa_learn_owned_rollout_steps(elsewhere, &steps, 1) == 0 && steps == 0);
    const uint64_t numbers[] = {number, second, loaded, elsewhere, 0};
    for (int place = 0; place < 5; place++) REQUIRE(elisa_learn_owned_rollout_close(numbers[place]) == 0);
    free(network.counts);
    free(network.cells);
    free(other.counts);
    free(other.cells);
}

int main(int count, char **values) {
    REQUIRE((count == 3 || count == 5) && elisa_learn_abi_version() == 1);
    Network network = begun();
    Record record = recorded(&network, ROOM);
    static const float dark[ROWS * INPUTS], nothing[ROWS];
    uint32_t actions[ROWS], ended[ROWS], draw = 5;
    double report[4], first = 0;
    REQUIRE(learned(&network, &record, report) == UNSTARTED);
    for (int turn = 0; turn < ROLLOUTS; turn++) {
        /* A light on one of two sides. Choosing its side pays two steps later. */
        float seen[ROWS * INPUTS] = {0}, pays[ROWS];
        uint32_t sides[ROWS];
        for (int row = 0; row < ROWS; row++) {
            draw = draw * 1664525u + 1013904223u;
            sides[row] = draw >> 31;
            seen[row * INPUTS + sides[row]] = seen[row * INPUTS + 2] = 1.0f;
            ended[row] = 1;
        }
        REQUIRE(elisa_learn_rollout_start(NET(network), WHOLE(record), (ElisaLearnRolloutRule *)&rule, seen, ROWS * INPUTS,
                                          actions, ROWS) == 0);
        for (int row = 0; row < ROWS; row++) pays[row] = actions[row] == sides[row];
        REQUIRE(stepped(&network, &record, nothing, NULL, dark, actions) == 0);
        REQUIRE(stepped(&network, &record, pays, ended, dark, actions) == 0);
        REQUIRE(learned(&network, &record, report) == 0);
        first = turn == 0 ? report[0] : first;
    }
    /* Half of the steps pay at best. */
    REQUIRE(first < 0.4 && report[0] > 0.45);

    /* A full record moves to a larger one, and a rollout stopped in its middle teaches the same once it carries on. */
    REQUIRE(elisa_learn_rollout_start(NET(network), WHOLE(record), (ElisaLearnRolloutRule *)&rule, dark, ROWS * INPUTS, actions,
                                      ROWS) == 0);
    REQUIRE(stepped(&network, &record, nothing, NULL, dark, actions) == 0);
    REQUIRE(elisa_learn_network_save(NET(network), values[1]) == 0 && elisa_learn_rollout_save(WHOLE(record), values[2]) == 0);
    Network resumed = begun();
    Record smaller = {{0}, 0, 0, NULL, NULL}, larger = recorded(&network, 2 * ROOM);
    REQUIRE(elisa_learn_network_load(NET(resumed), values[1]) == 0);
    REQUIRE(elisa_learn_rollout_saved(values[2], &smaller.choice_count, 1, &smaller.cell_count, 1) == 0);
    lent(&smaller);
    REQUIRE(elisa_learn_rollout_load(WHOLE(smaller), values[2]) == 0);
    REQUIRE(elisa_learn_rollout_move(network.counts, network.length, WHOLE(smaller), WHOLE(larger)) == 0);
    /* A record may shrink to the frames it has, and no further. */
    REQUIRE(elisa_learn_rollout_move(network.counts, network.length, WHOLE(larger), WHOLE(smaller)) == 0);
    REQUIRE(elisa_learn_rollout_move(network.counts, network.length, WHOLE(smaller), WHOLE(larger)) == 0);
    for (int step = 2; step < ROOM; step++) {
        uint32_t others[ROWS];
        REQUIRE(stepped(&network, &record, nothing, NULL, dark, actions) == 0);
        REQUIRE(stepped(&resumed, &larger, nothing, NULL, dark, others) == 0);
        REQUIRE(memcmp(actions, others, sizeof actions) == 0);
    }
    REQUIRE(stepped(&network, &record, nothing, NULL, dark, actions) == FULL);
    Record tight = recorded(&network, 2);
    REQUIRE(elisa_learn_rollout_move(network.counts, network.length, WHOLE(larger), WHOLE(tight)) == SHAPE);
    released(&tight);
    double again[4];
    REQUIRE(learned(&network, &record, report) == 0 && learned(&resumed, &larger, again) == 0);
    REQUIRE(memcmp(report, again, sizeof report) == 0);
    REQUIRE(memcmp(network.cells, resumed.cells, network.size * sizeof *network.cells) == 0);
    REQUIRE(network.counts[2] == resumed.counts[2] && network.counts[3] == resumed.counts[3]);
    released(&record);
    released(&smaller);
    released(&larger);
    free(network.counts);
    free(network.cells);
    free(resumed.counts);
    free(resumed.cells);
    practised();
    faded();
    owned(values[2]);
    practised_on_a_device(count == 5 ? values[3] : NULL, count == 5 ? values[4] : NULL);
    if (count == 5) practised_on_a_copy(values[3], values[4]);
    if (count == 5) practised_with_a_lent_trainer(values[3], values[4]);
    return 0;
}
