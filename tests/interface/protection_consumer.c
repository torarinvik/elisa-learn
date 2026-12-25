/* Learns one task after another from C: weights that matter are held, examples kept, and idle inputs shut out. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn_credit.h"
#include "elisa_learn_exploration.h"
#include "elisa_learn_networks.h"

enum { INPUTS = 3, LAYERS = 1, LENGTH = 5 + 3 * LAYERS + 1, WEIGHTS = INPUTS + 1, ROWS = 64, KEPT = 10 };
enum { SHAPE = 1, STORAGE = 6, SETTING = 11, LIMITS = 40 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

static uint64_t counts[LENGTH];
static float cells[1024], inputs[ROWS * INPUTS], rates[ROWS], signals[ROWS];
static size_t size;
static uint32_t state = 7;

#define NETWORK counts, LENGTH, cells, size

static float drawn(void) {
    state = state * 1664525u + 1013904223u;
    return (float)(state >> 8) / 8388608.0f - 1.0f;
}

static const ElisaLearnCreditBlock rows = {.dt = 1, .tau_m = 1, .tau_r = 1, .steps = 1, .rows = ROWS, .fresh = 1};

/* One lesson: the output should be `slope` times the input in this column. The gradients are left as they were made. */
static void lesson(int column, float slope, float *path) {
    ElisaLearnCreditRule rule = {.eta = 0.2};
    float gradients[WEIGHTS] = {0}, made[WEIGHTS], before[WEIGHTS];
    for (int index = 0; index < ROWS * INPUTS; ++index) inputs[index] = index % INPUTS == column ? drawn() : 0;
    REQUIRE(elisa_learn_credit_run(NETWORK, (ElisaLearnCreditBlock *)&rows, inputs, ROWS * INPUTS, NULL, 0, NULL, 0, rates, ROWS) == 0);
    for (int row = 0; row < ROWS; ++row) signals[row] = slope * inputs[row * INPUTS + column] - rates[row];
    REQUIRE(elisa_learn_credit_reverse(NETWORK, (ElisaLearnCreditBlock *)&rows, inputs, ROWS * INPUTS, NULL, 0, NULL, 0, rates, ROWS,
                                       signals, ROWS, gradients, WEIGHTS, NULL, 0, NULL, 0) == 0);
    memcpy(made, gradients, sizeof made);
    REQUIRE(elisa_learn_parameters_read(NETWORK, before, WEIGHTS) == 0);
    REQUIRE(elisa_learn_credit_step(NETWORK, &rule, gradients, WEIGHTS, ROWS) == 0);
    REQUIRE(elisa_learn_importance_follow(NETWORK, before, WEIGHTS, made, WEIGHTS, ROWS, path, WEIGHTS) == 0);
}

/* Guards of the library's do the same as the functions for arrays, and go on from a file. */
static void guards(const float *importance) {
    float start[WEIGHTS], after[WEIGHTS], found[WEIGHTS], expected[WEIGHTS], path[WEIGHTS] = {0}, gradients[WEIGHTS] = {1, -2, 0.5f, 0};
    const char *file = "build/library_test/guard";
    ElisaLearnCreditRule rule = {.eta = 0.1};
    uint64_t guard = 0, other = 0, loaded = 0;
    REQUIRE(elisa_learn_guard_open(NETWORK, -1, 0, &guard, 1) == LIMITS && guard == 0);
    REQUIRE(elisa_learn_guard_open(counts, LENGTH, cells, size - 1, 1, 0, &guard, 1) == SHAPE && guard == 0);
    REQUIRE(elisa_learn_guard_open(NETWORK, 1, 1, &guard, 1) == 0);
    REQUIRE(elisa_learn_guard_parameters(guard) == WEIGHTS && elisa_learn_guard_records(guard) == 1 && elisa_learn_guard_strength(guard) == 1);

    /* What a step gains is what the function for arrays says of it. */
    REQUIRE(elisa_learn_parameters_read(NETWORK, start, WEIGHTS) == 0);
    memcpy(found, gradients, sizeof found);
    REQUIRE(elisa_learn_credit_step(NETWORK, &rule, found, WEIGHTS, 1) == 0);
    REQUIRE(elisa_learn_guard_follow(guard, NETWORK, start, WEIGHTS, gradients, WEIGHTS) == 0);
    REQUIRE(elisa_learn_importance_follow(NETWORK, start, WEIGHTS, gradients, WEIGHTS, counts[0], path, WEIGHTS) == 0);
    REQUIRE(elisa_learn_parameters_read(NETWORK, after, WEIGHTS) == 0);
    REQUIRE(elisa_learn_importance_path(path, WEIGHTS, start, WEIGHTS, after, WEIGHTS, 0.1, expected, WEIGHTS) == 0);
    REQUIRE(elisa_learn_guard_gained(guard, NETWORK, 0.1, found, WEIGHTS) == 0 && memcmp(found, expected, sizeof found) == 0 && found[0] > 0);
    REQUIRE(elisa_learn_guard_gained(guard, NETWORK, 0, found, WEIGHTS) == LIMITS);

    /* Nothing is drawn back before something is held. */
    REQUIRE(elisa_learn_guard_pull(guard, NETWORK, 1) == 0);
    REQUIRE(elisa_learn_parameters_read(NETWORK, found, WEIGHTS) == 0 && memcmp(found, after, sizeof found) == 0);
    REQUIRE(elisa_learn_guard_hold(guard, NETWORK, importance, WEIGHTS - 1, 1) == SHAPE);
    REQUIRE(elisa_learn_guard_hold(guard, NETWORK, importance, WEIGHTS, -1) == LIMITS);
    REQUIRE(elisa_learn_guard_hold(guard, NETWORK, importance, WEIGHTS, 1) == 0 && elisa_learn_guard_strengthen(guard, 10) == 0);
    REQUIRE(elisa_learn_guard_strengthen(guard, INFINITY) == LIMITS);
    REQUIRE(elisa_learn_guard_importance(guard, found, WEIGHTS) == 0 && memcmp(found, importance, sizeof found) == 0);
    REQUIRE(elisa_learn_parameters_shares(importance, WEIGHTS, 10, expected, WEIGHTS) == 0);
    REQUIRE(elisa_learn_guard_shares(guard, found, WEIGHTS) == 0 && memcmp(found, expected, sizeof found) == 0);

    /* A copy and one from a file hold on to the same, and forget the gains apart from the first. */
    REQUIRE(elisa_learn_guard_copy(guard, &other, 1) == 0 && elisa_learn_guard_save(guard, file) == 0);
    REQUIRE(elisa_learn_guard_load(file, &loaded, 1) == 0 && other != guard && loaded != guard);
    REQUIRE(elisa_learn_guard_restart(guard, NETWORK) == 0 && elisa_learn_guard_strengthen(guard, 0) == 0);
    REQUIRE(elisa_learn_guard_gained(guard, NETWORK, 0.1, found, WEIGHTS) == 0 && found[0] == 0);
    REQUIRE(elisa_learn_guard_gained(loaded, NETWORK, 0.1, found, WEIGHTS) == 0 && found[0] > 0);
    REQUIRE(elisa_learn_parameters_read(NETWORK, expected, WEIGHTS) == 0);
    for (int round = 0; round < 2; ++round) {
        float moved[WEIGHTS] = {1, 1, 1, 1};
        REQUIRE(elisa_learn_credit_step(NETWORK, &rule, moved, WEIGHTS, 1) == 0);
        REQUIRE(elisa_learn_guard_pull(round ? loaded : other, NETWORK, 0.5) == 0);
        REQUIRE(elisa_learn_parameters_read(NETWORK, found, WEIGHTS) == 0);
        /* The important weight is drawn back, and the second one, which matters nothing, is not. */
        REQUIRE(found[0] - expected[0] < 0.1f * (float)(round + 1) && fabsf(found[1] - expected[1] - 0.1f * (float)(round + 1)) < 1e-5f);
    }
    REQUIRE(elisa_learn_guard_load("build/library_test/no_guard", &loaded, 1) == STORAGE);
    REQUIRE(elisa_learn_guard_pull(0, NETWORK, 1) == SHAPE && elisa_learn_guard_parameters(0) == 0);
    REQUIRE(elisa_learn_guard_close(guard) == 0 && elisa_learn_guard_close(other) == 0 && elisa_learn_guard_close(loaded) == 0);
    /* The network gets back what it had. */
    for (int place = 0; place < WEIGHTS; ++place) after[place] = 1;
    REQUIRE(elisa_learn_parameters_pull(NETWORK, start, WEIGHTS, after, WEIGHTS, 1e9) == 0);
}

/* Controls set how a trainer steps, over a guard that the program goes on using, try things out on a copy, and go on from a file. */
static void controls(const float *importance) {
    const char *file = "build/library_test/controls";
    uint64_t trial_counts[LENGTH], guard = 0, number = 0, loaded = 0, held = 0, refused = 9, count = 0;
    float trial_cells[1024], start[WEIGHTS], found[WEIGHTS];
    double moved = 0;
    ElisaLearnCreditBlock timing = {.dt = 1, .tau_m = 1, .tau_r = 1};
    ElisaLearnControlled own = {0}, trial = {0};
    ElisaLearnControlState states[4 + LAYERS];
    ElisaLearnControlChange changes[3];
    ElisaLearnControl wanted[] = {{.kind = 0, .value = 0.5}, {.kind = 2, .value = 3}, {.kind = 4, .layer = 0, .value = 0.25}};
    REQUIRE(elisa_learn_guard_open(NETWORK, 2, 0, &guard, 1) == 0 && elisa_learn_guard_hold(guard, NETWORK, importance, WEIGHTS, 1) == 0);
    REQUIRE(elisa_learn_controls_open(NETWORK, guard, -1, &own.controls, 1) == LIMITS && elisa_learn_controls_open(NETWORK, guard, 0.1, &own.controls, 1) == 0);
    REQUIRE(elisa_learn_controls_set(&own, NETWORK, wanted, 3, &refused, 1) == SHAPE);
    REQUIRE(elisa_learn_signal_trainer_open(&timing, NETWORK, NULL, 0, NULL, 0, &own.trainer, 1) == 0);
    REQUIRE(elisa_learn_controls_settings(&own, NETWORK, states, 4 + LAYERS, &count, 1) == SHAPE);
    own.guard = guard;
    REQUIRE(elisa_learn_controls_settings(&own, NETWORK, states, 1, &count, 1) == SHAPE);
    REQUIRE(elisa_learn_controls_settings(&own, NETWORK, states, 4 + LAYERS, &count, 1) == 0 && count == 3 + LAYERS);
    REQUIRE(states[0].control.value == 0.1 && states[2].control.kind == 2 && states[2].control.value == 2 && states[3].control.kind == 4);

    /* All or none. */
    wanted[2].layer = LAYERS;
    REQUIRE(elisa_learn_controls_set(&own, NETWORK, wanted, 3, &refused, 1) == LIMITS && refused == 2);
    wanted[2].layer = 0;
    wanted[1].kind = 77;
    REQUIRE(elisa_learn_controls_set(&own, NETWORK, wanted, 3, &refused, 1) == LIMITS && refused == 1);
    REQUIRE(elisa_learn_controls_changes(own.controls) == 0 && elisa_learn_guard_strength(guard) == 2);
    wanted[1].kind = 2;

    /* A trial of everything, which leaves the first alone. */
    memcpy(trial_counts, counts, sizeof counts);
    memcpy(trial_cells, cells, sizeof cells);
    REQUIRE(elisa_learn_controls_copy(own.controls, &trial.controls, 1) == 0 && elisa_learn_guard_copy(guard, &trial.guard, 1) == 0);
    REQUIRE(elisa_learn_signal_trainer_open(&timing, trial_counts, LENGTH, trial_cells, size, NULL, 0, NULL, 0, &trial.trainer, 1) == 0);
    REQUIRE(elisa_learn_controls_set(&trial, trial_counts, LENGTH, trial_cells, size, wanted, 3, &refused, 1) == 0 && refused == 3);
    REQUIRE(elisa_learn_guard_strength(trial.guard) == 3 && elisa_learn_guard_strength(guard) == 2 && elisa_learn_controls_learning_rate(own.controls) == 0.1);
    REQUIRE(elisa_learn_controls_adopt(&own, NETWORK, &own, NETWORK) == SHAPE);
    REQUIRE(elisa_learn_controls_adopt(&own, NETWORK, &trial, trial_counts, LENGTH, trial_cells, size) == 0);
    REQUIRE(elisa_learn_controls_learning_rate(own.controls) == 0.5 && elisa_learn_guard_strength(guard) == 3);
    REQUIRE(elisa_learn_controls_changes(own.controls) == 3 && elisa_learn_controls_read_changes(own.controls, changes, 2) == SHAPE);
    REQUIRE(elisa_learn_controls_read_changes(own.controls, changes, 3) == 0 && changes[0].before == 0.1 && changes[0].control.value == 0.5);
    REQUIRE(changes[1].control.kind == 2 && changes[1].before == 2 && changes[2].control.kind == 4 && changes[2].control.value == 0.25);

    /* A step goes no further than the limit, whoever takes it, and the guard that the program has keeps none. */
    ElisaLearnControl limit = {.kind = 1, .value = 0.01};
    uint64_t run = 0;
    REQUIRE(elisa_learn_controls_set(&own, NETWORK, &limit, 1, &refused, 1) == 0);
    REQUIRE(elisa_learn_controls_save(own.controls, guard, file) == 0 && elisa_learn_controls_save(own.controls, 0, file) == SHAPE);
    REQUIRE(elisa_learn_controls_step(&own, NETWORK, &moved, 1) == SHAPE);
    REQUIRE(elisa_learn_signal_run_open(own.trainer, NETWORK, 1, ROWS, 0, 0, &run, 1) == 0);
    for (int index = 0; index < ROWS * INPUTS; ++index) inputs[index] = 1;
    for (int row = 0; row < ROWS; ++row) signals[row] = 40;
    for (int round = 0; round < 2; ++round) {
        double far = 0;
        REQUIRE(elisa_learn_parameters_read(NETWORK, start, WEIGHTS) == 0);
        if (round == 0) {
            REQUIRE(elisa_learn_signal_trainer_forward(own.trainer, run, NETWORK, inputs, ROWS * INPUTS, NULL, 0, NULL, 0, 1) == 0);
            REQUIRE(elisa_learn_signal_trainer_backward(own.trainer, run, NETWORK, inputs, ROWS * INPUTS, NULL, 0, NULL, 0, signals, ROWS, ROWS, NULL, 0) == 0);
            REQUIRE(elisa_learn_controls_step(&own, NETWORK, &moved, 1) == 0);
        } else {
            for (int cell = 0; cell < INPUTS; ++cell) cells[cell] += 1;
            REQUIRE(elisa_learn_controls_follow(own.controls, guard, NETWORK, start, WEIGHTS, &moved, 1) == 0);
        }
        REQUIRE(moved > 0.1 && elisa_learn_parameters_read(NETWORK, found, WEIGHTS) == 0);
        for (int weight = 0; weight < WEIGHTS; ++weight) far += pow(found[weight] - start[weight], 2);
        REQUIRE(fabs(sqrt(far) - 0.01) < 1e-5);
    }
    REQUIRE(elisa_learn_signal_run_close(run) == 0);
    REQUIRE(elisa_learn_controls_follow(own.controls, guard, NETWORK, start, WEIGHTS - 1, &moved, 1) == SHAPE);

    /* The file has the settings, the changes and the guard. */
    REQUIRE(elisa_learn_controls_load(file, &loaded, 1, &held, 1) == 0 && held != 0 && elisa_learn_controls_changes(loaded) == 4);
    REQUIRE(elisa_learn_guard_strength(held) == 3 && elisa_learn_guard_parameters(held) == WEIGHTS && elisa_learn_controls_learning_rate(loaded) == 0.5);
    REQUIRE(elisa_learn_guard_importance(held, found, WEIGHTS) == 0 && memcmp(found, importance, sizeof found) == 0);
    REQUIRE(elisa_learn_guard_importance(guard, found, WEIGHTS) == 0 && memcmp(found, importance, sizeof found) == 0);
    REQUIRE(elisa_learn_controls_load("build/library_test/no_controls", &number, 1, &held, 1) == STORAGE && number == 0 && held == 0);
    REQUIRE(elisa_learn_controls_close(own.controls) == 0 && elisa_learn_controls_close(trial.controls) == 0 && elisa_learn_controls_close(loaded) == 0);
    REQUIRE(elisa_learn_guard_strength(guard) == 3 && elisa_learn_guard_close(guard) == 0 && elisa_learn_guard_close(trial.guard) == 0);
    REQUIRE(elisa_learn_signal_trainer_close(own.trainer) == 0 && elisa_learn_signal_trainer_close(trial.trainer) == 0);
    REQUIRE(elisa_learn_controls_changes(0) == 0 && elisa_learn_controls_learning_rate(0) < 0 && elisa_learn_controls_close(0) == 0);
}

static void weights_are_held(void) {
    float start[WEIGHTS], anchors[WEIGHTS], now[WEIGHTS], path[WEIGHTS] = {0}, importance[WEIGHTS], seen[WEIGHTS] = {0}, shares[WEIGHTS];
    double moved = 0;
    REQUIRE(elisa_learn_parameters_read(NETWORK, start, WEIGHTS) == 0);
    for (int round = 0; round < 100; ++round) lesson(0, 2, path);
    REQUIRE(elisa_learn_parameters_read(NETWORK, anchors, WEIGHTS) == 0 && fabsf(anchors[0] - 2) < 0.01f);
    REQUIRE(elisa_learn_importance_path(path, WEIGHTS, start, WEIGHTS, anchors, WEIGHTS, 0.1, importance, WEIGHTS) == 0);
    REQUIRE(importance[0] > 0.1f && importance[1] == 0 && importance[2] == 0);

    /* The examples say the same: only the first input told anything. */
    REQUIRE(elisa_learn_importance_draw(rates, ROWS, 1, 0, 3, 0, signals, ROWS) == 0);
    REQUIRE(elisa_learn_importance_add(NETWORK, (ElisaLearnCreditBlock *)&rows, inputs, ROWS * INPUTS, rates, ROWS, signals, ROWS, 0,
                                       seen, WEIGHTS) == 0);
    REQUIRE(seen[0] > 1 && seen[1] == 0 && seen[2] == 0);

    /* The first weight stays while the second learns. */
    for (int round = 0; round < 100; ++round) {
        lesson(round % 2, round % 2 ? -1 : 0, path);
        REQUIRE(elisa_learn_parameters_pull(NETWORK, anchors, WEIGHTS, importance, WEIGHTS, 100) == 0);
    }
    REQUIRE(elisa_learn_parameters_read(NETWORK, now, WEIGHTS) == 0);
    REQUIRE(fabsf(now[0] - 2) < 0.05f && fabsf(now[1] + 1) < 0.05f);
    REQUIRE(elisa_learn_parameters_shares(importance, WEIGHTS, 10, shares, WEIGHTS) == 0);
    REQUIRE(shares[1] == 1 && shares[0] == (float)(1 / (1 + 10 * (double)importance[0])));

    guards(importance);
    float kept[1024];
    memcpy(kept, cells, sizeof kept);
    controls(importance);
    memcpy(cells, kept, sizeof kept);

    /* A step from `start` to here was longer than one. */
    REQUIRE(elisa_learn_parameters_limit(NETWORK, start, WEIGHTS, 1, &moved, 1) == 0 && moved > 1);
    REQUIRE(elisa_learn_parameters_limit(NETWORK, start, WEIGHTS, 10, &moved, 1) == 0 && fabs(moved - 1) < 1e-6);

    REQUIRE(elisa_learn_parameters_read(NETWORK, now, WEIGHTS - 1) == SHAPE);
    REQUIRE(elisa_learn_parameters_pull(NETWORK, anchors, WEIGHTS, importance, WEIGHTS, -1) == SETTING);
    REQUIRE(elisa_learn_parameters_limit(NETWORK, start, WEIGHTS - 1, 1, &moved, 1) == SHAPE);
    REQUIRE(elisa_learn_importance_path(path, WEIGHTS, start, WEIGHTS, anchors, WEIGHTS, 0, importance, WEIGHTS) == SETTING);
}

/* Of rows that count up, those kept are spread over all that were seen. */
static void examples_are_kept(void) {
    float store[KEPT], again[4 * KEPT], row;
    uint64_t seen = 0;
    double mean = 0;
    for (int number = 0; number < 1000; ++number) {
        row = (float)number;
        REQUIRE(elisa_learn_rehearsal_keep(store, KEPT, 1, &seen, 1, &row, 1, 5) == 0);
        if (number == 2) {
            REQUIRE(elisa_learn_rehearsal_draw(store, KEPT, 1, seen, 6, 0, again, 4 * KEPT) == 0);
            for (int place = 0; place < 4 * KEPT; ++place) REQUIRE(again[place] <= 2);
        }
    }
    for (int place = 0; place < KEPT; ++place) mean += store[place] / KEPT;
    REQUIRE(seen == 1000 && mean > 250 && mean < 750);
    REQUIRE(elisa_learn_rehearsal_keep(store, KEPT, 3, &seen, 1, again, 3, 5) == SHAPE && seen == 1000);
    REQUIRE(elisa_learn_rehearsal_draw(store, KEPT, 1, 0, 6, 0, again, 4) == SHAPE);
}

/* What the library's own finds out is what the functions for arrays add up, and goes on from a file. */
static void importance_owned(void) {
    const char *file = "build/library_test/weighing";
    uint64_t weighing = 0, loaded = 0;
    REQUIRE(elisa_learn_weighing_open(counts, LENGTH, 2, 0, 9, &weighing, 1) == SETTING && weighing == 0);
    REQUIRE(elisa_learn_weighing_open(counts, LENGTH - 1, 0, 0, 9, &weighing, 1) != 0 && weighing == 0);
    for (uint32_t kind = 0; kind < 2; ++kind) {
        float expected[WEIGHTS] = {0}, found[WEIGHTS], asked[ROWS];
        REQUIRE(elisa_learn_weighing_open(counts, LENGTH, kind, 0, 9, &weighing, 1) == 0);
        REQUIRE(elisa_learn_weighing_parameters(weighing) == WEIGHTS && elisa_learn_weighing_parameters(0) == 0);
        for (uint64_t step = 0; step < 6; ++step) {
            uint64_t own = step < 3 ? weighing : loaded;
            for (int index = 0; index < ROWS * INPUTS; ++index) inputs[index] = drawn();
            REQUIRE(elisa_learn_credit_run(NETWORK, (ElisaLearnCreditBlock *)&rows, inputs, ROWS * INPUTS, NULL, 0, NULL, 0, rates, ROWS) == 0);
            memcpy(asked, rates, sizeof asked);
            if (step == 5) for (int row = 0; row < ROWS; ++row) asked[row] = signals[row] = drawn();
            else if (kind == 0) REQUIRE(elisa_learn_importance_draw(rates, ROWS, 1, 0, 9, step, asked, ROWS) == 0);
            REQUIRE(elisa_learn_importance_add(NETWORK, (ElisaLearnCreditBlock *)&rows, inputs, ROWS * INPUTS, rates, ROWS,
                                               asked, ROWS, kind, expected, WEIGHTS) == 0);
            REQUIRE(elisa_learn_weighing_observe(own, NETWORK, (ElisaLearnCreditBlock *)&rows, inputs, ROWS * INPUTS, NULL, 0, rates, ROWS,
                                                 signals, step == 5 ? ROWS : 0) == 0);
            if (step == 2) REQUIRE(elisa_learn_weighing_save(weighing, file) == 0 && elisa_learn_weighing_load(file, &loaded, 1) == 0);
        }
        /* A block that is refused is not taken in. */
        REQUIRE(elisa_learn_weighing_observe(loaded, NETWORK, (ElisaLearnCreditBlock *)&rows, inputs, ROWS * INPUTS, NULL, 0, rates, ROWS,
                                             signals, ROWS - 1) == SHAPE);
        REQUIRE(elisa_learn_weighing_observe(loaded, NETWORK, (ElisaLearnCreditBlock *)&rows, inputs, ROWS * INPUTS - 1, NULL, 0, rates, ROWS,
                                             NULL, 0) == SHAPE);
        REQUIRE(elisa_learn_weighing_values(loaded, found, WEIGHTS) == 0 && elisa_learn_weighing_values(loaded, found, 1) == SHAPE);
        for (int place = 0; place < WEIGHTS; ++place) REQUIRE(fabsf(found[place] - expected[place] / (6 * ROWS)) <= 1e-6f * found[place] && found[place] > 0);
        REQUIRE(elisa_learn_weighing_close(weighing) == 0 && elisa_learn_weighing_close(loaded) == 0);
    }
    REQUIRE(elisa_learn_weighing_load("build/library_test/no_weighing", &loaded, 1) == STORAGE);
    REQUIRE(elisa_learn_weighing_values(0, signals, WEIGHTS) == SHAPE && elisa_learn_weighing_close(0) == 0);
}

/* Gates of the library's draw, settle and learn as the functions for arrays do, and go on from a file. */
static void gates_owned(void) {
    const char *file = "build/library_test/gating";
    float scores[2] = {1, 1}, gates[ROWS * 2], expected[ROWS * 2], asked[ROWS * 2], settled[2];
    uint64_t gating = 0, loaded = 0, place[2];
    REQUIRE(elisa_learn_gating_open(2, 1, -1, 0.5, 9, &gating, 1) == LIMITS && elisa_learn_gating_open(0, 1, 0, 0.5, 9, &gating, 1) == SHAPE);
    REQUIRE(elisa_learn_gating_open(2, 1, 0, 0.5, 9, &gating, 1) == 0 && gating != 0);
    REQUIRE(elisa_learn_gating_reprice(gating, 0.05) == 0 && elisa_learn_gating_reprice(gating, NAN) == LIMITS);
    REQUIRE(elisa_learn_gating_price(gating) == 0.05 && elisa_learn_gating_price(0) < 0);
    for (int index = 0; index < ROWS * 2; ++index) asked[index] = index % 2 ? 0 : 0.3f;
    for (uint64_t step = 0; step < 60; ++step) {
        uint64_t own = step < 30 ? gating : loaded;
        REQUIRE(elisa_learn_gates_draw(scores, 2, 0.5, 9, step, expected, ROWS * 2) == 0);
        REQUIRE(elisa_learn_gating_draw(own, gates, ROWS * 2) == 0 && memcmp(gates, expected, sizeof gates) == 0);
        REQUIRE(elisa_learn_gates_learn(scores, 2, 0.5, expected, ROWS * 2, asked, ROWS * 2, 0.05, 0.5) == 0);
        REQUIRE(elisa_learn_gating_learn(own, gates, ROWS * 2, asked, ROWS * 2, 0.5) == 0);
        REQUIRE(elisa_learn_gating_lend(own, place, 2) == 0 && place[1] == 2);
        REQUIRE(memcmp((const float *)(uintptr_t)place[0], scores, sizeof scores) == 0);
        if (step == 29) REQUIRE(elisa_learn_gating_save(gating, file) == 0 && elisa_learn_gating_load(file, &loaded, 1) == 0);
    }
    REQUIRE(elisa_learn_gates_settle(scores, 2, expected, 2) == 0 && expected[0] > expected[1]);
    REQUIRE(elisa_learn_gating_settle(loaded, settled, 2) == 0 && memcmp(settled, expected, sizeof settled) == 0);
    REQUIRE(elisa_learn_gating_settle(loaded, settled, 1) == SHAPE && elisa_learn_gating_draw(loaded, gates, 3) == SHAPE);
    REQUIRE(elisa_learn_gating_load("build/library_test/no_gating", &loaded, 1) == STORAGE);
    REQUIRE(elisa_learn_gating_close(gating) == 0 && elisa_learn_gating_close(loaded) == 0 && elisa_learn_gating_close(0) == 0);
}

/* The first gate lets something useful through and the second nothing. */
static void gates_shut(void) {
    float scores[2] = {1, 1}, gates[ROWS * 2], asked[ROWS * 2], settled[2];
    for (uint64_t step = 0; step < 300; ++step) {
        REQUIRE(elisa_learn_gates_draw(scores, 2, 0.5, 9, step, gates, ROWS * 2) == 0);
        for (int gate = 0; gate < ROWS * 2; ++gate) asked[gate] = gate % 2 ? 0 : 0.2f;
        REQUIRE(elisa_learn_gates_learn(scores, 2, 0.5, gates, ROWS * 2, asked, ROWS * 2, 0.05, 0.5) == 0);
    }
    REQUIRE(elisa_learn_gates_settle(scores, 2, settled, 2) == 0 && settled[0] == 1 && settled[1] == 0);
    REQUIRE(elisa_learn_gates_learn(scores, 2, 0, gates, ROWS * 2, asked, ROWS * 2, 0.05, 0.5) == SETTING);
    REQUIRE(elisa_learn_gates_draw(scores, 2, 0.5, 9, 0, gates, 3) == SHAPE);
}

/* Errors that only jump about ask for a small share, and falling ones for all of it. */
static void steps_are_shared(void) {
    double track[5] = {0}, share = 1;
    for (int number = 0; number < 1000; ++number) {
        float error = (number < 200 ? 2.0f - 0.005f * (float)number : 1.0f) + (number % 2 ? 0.1f : -0.1f);
        REQUIRE(elisa_learn_progress_follow(track, 5, &error, 1, 0.1, 0.01) == 0);
        share = elisa_learn_progress_share(track, 5, 0.1, 0.01, 2.5, 50, 0.1, 0.05, 0.3, 0.2, share);
        if (number == 199) REQUIRE(share == 1);
    }
    REQUIRE(fabs(share - 0.3) < 0.01);
}

int main(void) {
    const uint64_t widths[2] = {INPUTS, 1}, activation = 0, extra = 0;
    REQUIRE(elisa_learn_network_describe(counts, LENGTH, ROWS, widths, 2, &activation, 1, &extra, 1, 0) == 0);
    size = (size_t)elisa_learn_network_cells(counts, LENGTH);
    REQUIRE(size > 0 && size <= 1024 && elisa_learn_network_begin(NETWORK, 1) == 0);
    weights_are_held();
    examples_are_kept();
    importance_owned();
    gates_shut();
    gates_owned();
    steps_are_shared();
    printf("protection: success\n");
    return 0;
}
