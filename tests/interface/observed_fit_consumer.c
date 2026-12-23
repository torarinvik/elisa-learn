/* Fits a network that the library scores, keeps and resumes, and that calls back, through the generated headers alone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_networks.h"

enum { BATCH = 4, INPUTS = 2, HIDDEN = 8, OUTPUTS = 2, LAYERS = 2, STEPS = 20, PASSES = 30, SHAPE = 1 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

typedef struct {
    uint64_t counts[64], best_counts[64];
    float *cells, *best_cells;
    size_t length, size;
    double losses[PASSES], scores[PASSES], seconds[PASSES];
    uint64_t passes[2];
} Fit;

/* What the callback saw, and when it is to stop. */
typedef struct {
    const Fit *fit;
    int begun, scored, finished, stop_after, answer;
} Seen;

static float inputs[STEPS * BATCH * INPUTS], targets[STEPS * BATCH * OUTPUTS];
static const int64_t labels[BATCH] = {0, 1, 1, 0};

static Fit started(void) {
    static const uint64_t widths[LAYERS + 1] = {INPUTS, HIDDEN, OUTPUTS}, activations[LAYERS] = {1, 0}, extras[LAYERS];
    Fit fit = {.length = (size_t)elisa_learn_network_counts(LAYERS)};
    REQUIRE(fit.length <= 64);
    REQUIRE(elisa_learn_network_describe(fit.counts, fit.length, BATCH, widths, LAYERS + 1, activations, LAYERS, extras, LAYERS,
                                         2) == 0);
    fit.size = (size_t)elisa_learn_network_cells(fit.counts, fit.length);
    fit.cells = calloc(fit.size, sizeof *fit.cells);
    fit.best_cells = calloc(fit.size, sizeof *fit.best_cells);
    REQUIRE(fit.cells != NULL && fit.best_cells != NULL);
    REQUIRE(elisa_learn_network_begin(fit.counts, fit.length, fit.cells, fit.size, 3) == 0);
    return fit;
}

static void released(Fit *fit) {
    free(fit->cells);
    free(fit->best_cells);
}

static int32_t watched(void *context, uint64_t pass, uint32_t stage, double *values, uint64_t count) {
    Seen *seen = context;
    if (stage == 1) {
        REQUIRE(count == 1 && values[0] == 0.0);
        values[0] = 0.02 / (double)(1 + pass);
        seen->begun++;
    } else if (stage == 2) {
        REQUIRE(count == 1);
        values[0] = -seen->fit->losses[pass];
        seen->scored++;
    } else {
        REQUIRE(stage == 4 && values == NULL && count == 0 && seen->fit->passes[0] == pass + 1);
        seen->finished++;
        if ((int)pass + 1 == seen->stop_after) return seen->answer;
    }
    return 0;
}

static int32_t fitted(Fit *fit, ElisaLearnFitObserver *observer, size_t passes) {
    static const double rates[PASSES];
    ElisaLearnNetworkRule rule = {.dt = 0.1, .tau_m = 0.4, .tau_r = 0.4, .momentum = 0.9, .second_decay = 0.999,
                                  .epsilon = 1e-8, .adam = 1};
    ElisaLearnFitPlan plan = {.copies = 1, .hold = 1, .rested = 1, .restored = 1, .shuffled = 1, .seed = 5};
    int measured = observer->measure != 0;
    return elisa_learn_network_fit_observed(
        fit->counts, fit->length, fit->cells, fit->size, &rule, &plan, observer, rates, passes, inputs, STEPS * BATCH * INPUTS,
        targets, STEPS * BATCH * OUTPUTS, NULL, 0, NULL, 0, inputs, measured ? STEPS * BATCH * INPUTS : 0, labels,
        measured ? BATCH : 0, NULL, 0, fit->losses, passes, NULL, 0, fit->scores, passes, fit->seconds, passes, fit->passes, 2,
        fit->best_counts, fit->length, fit->best_cells, fit->size, NULL);
}

static void same(const Fit *one, const Fit *other) {
    REQUIRE(memcmp(one->passes, other->passes, sizeof one->passes) == 0);
    REQUIRE(memcmp(one->losses, other->losses, sizeof one->losses) == 0);
    REQUIRE(memcmp(one->scores, other->scores, sizeof one->scores) == 0);
    REQUIRE(memcmp(one->counts, other->counts, sizeof one->counts) == 0);
    REQUIRE(memcmp(one->cells, other->cells, one->size * sizeof *one->cells) == 0);
}

/* A learner that the library asks to learn, which trains a network of its own in the library's place. */
typedef struct {
    Fit fit;
    ElisaLearnNetworkRule rule;
    int asked, stop_at;
} Pupil;

static int32_t answered(ElisaLearnFitQuestion *question) {
    Pupil *pupil = question->context;
    Fit *fit = &pupil->fit;
    if (++pupil->asked == pupil->stop_at) return 0;
    REQUIRE((question->stage == 8) == (question->inputs != NULL) && (question->stage == 8) == (question->targets != NULL));
    switch (question->stage) {
    case 1:
        question->numbers[0] = 0.02 / (double)(1 + question->pass_number);
        REQUIRE(elisa_learn_network_rest(fit->counts, fit->length, fit->cells, fit->size) == 0);
        break;
    case 2:
        question->numbers[0] = -fit->losses[question->pass_number];
        break;
    case 4:
        REQUIRE(question->numbers[0] == (fit->passes[1] == question->pass_number + 1));
        break;
    case 8:
        REQUIRE(question->count == 1);
        pupil->rule.eta = question->rate;
        REQUIRE(elisa_learn_network_train(fit->counts, fit->length, fit->cells, fit->size, &pupil->rule, question->inputs,
                                          question->steps * BATCH * INPUTS, question->targets, question->steps * BATCH * OUTPUTS,
                                          question->numbers, 1) == 0);
        break;
    case 32:
        memcpy(fit->best_counts, fit->counts, sizeof fit->counts);
        memcpy(fit->best_cells, fit->cells, fit->size * sizeof *fit->cells);
        break;
    case 64:
        memcpy(fit->counts, fit->best_counts, sizeof fit->counts);
        memcpy(fit->cells, fit->best_cells, fit->size * sizeof *fit->cells);
        break;
    default:
        REQUIRE(0);
    }
    return 1;
}

static int32_t learned(Pupil *pupil, uint64_t everyone, size_t passes) {
    static const double rates[PASSES];
    ElisaLearnFitLearner learner = {.context = pupil, .answer = answered, .networks = 1, .everyone = everyone,
                                    .input_width = BATCH * INPUTS, .target_width = BATCH * OUTPUTS};
    ElisaLearnFitPlan plan = {.copies = 1, .hold = 1, .rested = 1, .restored = 1, .shuffled = 1, .seed = 5};
    Fit *fit = &pupil->fit;
    return elisa_learn_learner_fit(&learner, &plan, NULL, 0, rates, passes, inputs, STEPS * BATCH * INPUTS, targets,
                                   STEPS * BATCH * OUTPUTS, fit->losses, passes, NULL, 0, fit->scores, passes, fit->seconds, passes,
                                   fit->passes, 2);
}

/* A learner of its own takes the same passes as the fit WHOLE of the library's, and ends the same. */
static void taught_elsewhere(const Fit *whole) {
    Pupil pupil = {.fit = started(), .rule = {.dt = 0.1, .tau_m = 0.4, .tau_r = 0.4, .momentum = 0.9, .second_decay = 0.999,
                                              .epsilon = 1e-8, .adam = 1}};
    REQUIRE(learned(&pupil, 1, PASSES) == 0);
    same(whole, &pupil.fit);
    REQUIRE(learned(&pupil, 0, PASSES) == SHAPE);
    pupil.asked = 0;
    pupil.stop_at = 6;
    REQUIRE(learned(&pupil, 1, PASSES) == 5 && pupil.asked == 6 && pupil.fit.passes[0] == 1);
    released(&pupil.fit);
}

int main(int count, char **values) {
    REQUIRE(count == 3 && elisa_learn_abi_version() == 1);
    remove(values[2]);
    for (int step = 0; step < STEPS; step++)
        for (int row = 0; row < BATCH; row++) {
            inputs[(step * BATCH + row) * INPUTS] = (float)(row / 2);
            inputs[(step * BATCH + row) * INPUTS + 1] = (float)(row % 2);
            targets[(step * BATCH + row) * OUTPUTS + labels[row]] = 1.0f;
        }

    /* A fit that calls back before each pass, for its score and after it, and one that stops halfway and is resumed. */
    Fit whole = started(), half = started(), resumed = started();
    Seen seen = {.fit = &whole};
    ElisaLearnFitObserver observer = {.context = &seen, .watch = watched, .stages = 7, .network_path = (uint8_t *)values[1]};
    REQUIRE(fitted(&whole, &observer, PASSES) == 0);
    REQUIRE(seen.begun == PASSES && seen.scored == PASSES && seen.finished == PASSES && whole.passes[0] == PASSES);
    REQUIRE(whole.passes[1] > 0 && whole.scores[whole.passes[1] - 1] == -whole.losses[whole.passes[1] - 1]);

    taught_elsewhere(&whole);

    seen = (Seen){.fit = &half, .stop_after = PASSES / 2, .answer = 1};
    observer.fit_path = (uint8_t *)values[2];
    REQUIRE(fitted(&half, &observer, PASSES) == 0 && half.passes[0] == PASSES / 2);
    seen = (Seen){.fit = &resumed};
    observer.resumed = 1;
    REQUIRE(fitted(&resumed, &observer, PASSES) == 0 && seen.finished == PASSES - PASSES / 2);
    same(&whole, &resumed);
    /* Fewer passes than the file holds, and a file that is not a fit's, are refused. */
    REQUIRE(fitted(&half, &observer, 3) == 7);
    observer.fit_path = (uint8_t *)values[1];
    REQUIRE(fitted(&half, &observer, PASSES) == 7);

    /* The network kept at the best pass is the one the fit ended with. */
    Fit kept = started();
    REQUIRE(elisa_learn_network_load(kept.counts, kept.length, kept.cells, kept.size, values[1]) == 0);
    REQUIRE(memcmp(kept.cells, whole.cells, whole.size * sizeof *whole.cells) == 0);

    /* A callback that gives the fit up cancels it. */
    Fit given_up = started();
    seen = (Seen){.fit = &given_up, .stop_after = 2, .answer = 2};
    observer = (ElisaLearnFitObserver){.context = &seen, .watch = watched, .stages = 7};
    REQUIRE(fitted(&given_up, &observer, PASSES) == 5 && given_up.passes[0] == 2);

    /* The library scores the networks by itself. */
    Fit scored = started();
    double accuracy, rates[1];
    float *answered = calloc(STEPS * BATCH * OUTPUTS, sizeof *answered);
    ElisaLearnNetworkRule rule = {.dt = 0.1, .tau_m = 0.4, .tau_r = 0.4, .momentum = 0.9, .second_decay = 0.999, .epsilon = 1e-8,
                                  .adam = 1};
    REQUIRE(answered != NULL);
    seen = (Seen){.fit = &scored};
    observer = (ElisaLearnFitObserver){.context = &seen, .watch = watched, .stages = 1, .measure = 1, .kept = 1, .hold = STEPS};
    REQUIRE(fitted(&scored, &observer, PASSES) == 0 && seen.scored == 0 && scored.passes[1] > 0);
    REQUIRE(elisa_learn_network_predict(scored.counts, scored.length, scored.cells, scored.size, &rule, inputs,
                                        STEPS * BATCH * INPUTS, answered, STEPS * BATCH * OUTPUTS) == 0);
    REQUIRE(elisa_learn_top_f32(answered + (STEPS - 1) * BATCH * OUTPUTS, BATCH * OUTPUTS, OUTPUTS, labels, BATCH, 1, rates, 1) == 0);
    accuracy = scored.scores[scored.passes[1] - 1];
    REQUIRE(accuracy == rates[0] && accuracy > 0.5);
    observer.measure = 9;
    REQUIRE(fitted(&scored, &observer, PASSES) == 11);

    free(answered);
    released(&whole);
    released(&half);
    released(&resumed);
    released(&kept);
    released(&given_up);
    released(&scored);
    return 0;
}
