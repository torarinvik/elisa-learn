/* Gives a network's rates something to aim at, alone, several at once and with an objective of the caller's own. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn_objectives.h"

enum { ROWS = 4, WIDTH = 3, BATCH = 4, SIZE = ROWS * WIDTH, KINDS = 17 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

static const float RATES[SIZE] = {0.5f, -1.0f, 0.25f, 1.5f, 0.125f, -0.75f, 1.0f, 0.5f, -0.5f, 0.75f, 2.0f, -1.25f};
static const float TARGETS[SIZE] = {0.0f, 1.0f, 0.5f, -0.5f, 0.25f, 0.75f, 1.0f, -1.0f, 0.0f, 0.5f, 1.5f, 0.25f};

static ElisaLearnObjectiveInputs inputs(void) {
    static float alike[ROWS / 2] = {1.0f, 0.0f}, rewards[ROWS] = {0.0f, 1.0f, 0.5f, -1.0f}, answers[SIZE] = {[0] = 1, [4] = 1, [8] = 1, [9] = 1};
    return (ElisaLearnObjectiveInputs){.targets = (float *)TARGETS, .target_count = SIZE, .answers = answers, .answer_count = SIZE,
                                       .alike = alike, .alike_count = ROWS / 2, .following = (float *)TARGETS, .following_count = SIZE,
                                       .rewards = rewards, .reward_count = ROWS};
}

/* The caller's own objective pushes the first rate up by twice its weight. */
static double pushes(void *context, uint64_t place, const float *rates, uint64_t width, uint64_t batch, double weight, float *scratch) {
    REQUIRE(place == 1 && width == WIDTH && batch == BATCH && rates[1] == RATES[1]);
    for (int one = 0; one < SIZE; one++) REQUIRE(scratch[one] == 0.0f);
    ++*(int *)context;
    scratch[0] = (float)(2 * weight);
    return 3;
}

int main(void) {
    float signals[SIZE] = {0}, expected[SIZE] = {0}, scratch[SIZE];
    double loss, half = 0, losses[3], sizes[3], total;
    uint64_t failed;
    ElisaLearnObjectiveInputs given = inputs();

    /* Half the squared distance, for a mean over the rows, by hand. */
    ElisaLearnObjective squared = {.kind = 1, .weight = 1};
    REQUIRE(elisa_learn_objectives_aim(&squared, &given, RATES, SIZE, WIDTH, BATCH, signals, SIZE, &loss, 1) == 0);
    for (int one = 0; one < SIZE; one++) {
        half += 0.5 * (RATES[one] - TARGETS[one]) * (RATES[one] - TARGETS[one]);
        expected[one] = TARGETS[one] - RATES[one];
        REQUIRE(fabsf(signals[one] - expected[one]) < 1e-6f);
    }
    REQUIRE(fabs(loss - half / ROWS) < 1e-6);

    /* Several at once: one is the caller's own and one is switched off, whatever it lacks. */
    int calls = 0;
    ElisaLearnOwnObjectives own = {.context = &calls, .add = pushes};
    ElisaLearnObjective several[3] = {{.kind = 1, .weight = 1}, {.kind = 0, .weight = 0.5}, {.kind = 14, .weight = 0}};
    memset(signals, 0, sizeof signals);
    REQUIRE(elisa_learn_objectives_add(several, 3, &own, &given, RATES, SIZE, WIDTH, BATCH, signals, SIZE, scratch, SIZE, losses, 3,
                                       sizes, 3, &total, 1, &failed, 1) == 0);
    REQUIRE(calls == 1 && losses[0] == loss && losses[1] == 3 && losses[2] == 0 && sizes[2] == 0 && failed == 3);
    REQUIRE(total == loss + 1.5 && fabsf(signals[0] - expected[0] - 1) < 1e-6f && fabs(sizes[1] - sqrt(1.0 / SIZE)) < 1e-6);

    /* What does not fit changes nothing, and the caller learns which one it was. */
    memcpy(expected, signals, sizeof signals);
    several[2].weight = 1;
    REQUIRE(elisa_learn_objectives_add(several, 3, &own, &given, RATES, SIZE, WIDTH, BATCH, signals, SIZE, scratch, SIZE, losses, 3,
                                       sizes, 3, &total, 1, &failed, 1) == 1 && failed == 2);
    REQUIRE(elisa_learn_objectives_add(several, 2, NULL, &given, RATES, SIZE, WIDTH, BATCH, signals, SIZE, scratch, SIZE, losses, 2,
                                       sizes, 2, &total, 1, &failed, 1) == 1 && failed == 1);
    REQUIRE(calls == 1 && memcmp(signals, expected, sizeof signals) == 0);
    float lost[SIZE];
    memcpy(lost, RATES, sizeof lost);
    lost[5] = NAN;
    ElisaLearnObjective quiet[2] = {{.kind = 1, .weight = 0}, {.kind = 7, .weight = 1}};
    REQUIRE(elisa_learn_objectives_add(quiet, 2, NULL, &given, lost, SIZE, WIDTH, BATCH, signals, SIZE, scratch, SIZE, losses, 2,
                                       sizes, 2, &total, 1, &failed, 1) == 2 && failed == 1);

    /* Every kind that these rates suit, and what neurons keep for themselves. */
    float mean[WIDTH] = {0}, variance[WIDTH] = {0}, lateral[WIDTH * WIDTH] = {0};
    ElisaLearnLocalWishes wishes = {.mean = mean, .variance = variance, .lateral = lateral, .width = WIDTH, .lateral_length = WIDTH * WIDTH,
                                    .group = WIDTH, .rate = 0.1, .floor = 1, .spread = 1, .decorrelate = 0.5};
    static const int suited[KINDS] = {[1] = 1, [4] = 1, [5] = 1, [7] = 1, [8] = 1, [9] = 1, [10] = 1, [11] = 1, [12] = 1, [14] = 1, [15] = 1, [16] = 1};
    for (uint32_t kind = 0; kind < KINDS; kind++) {
        ElisaLearnObjective one = {.kind = kind, .weight = 1, .size = 2, .seed = 7, .floor = 1, .knee = 1, .margin = 1,
                                   .temperature = 0.5f, .gamma = 0.9f, .kept = &wishes};
        memset(signals, 0, sizeof signals);
        REQUIRE(elisa_learn_objectives_aim(&one, &given, RATES, SIZE, WIDTH, BATCH, signals, SIZE, &loss, 1) == !suited[kind]);
        if (suited[kind]) REQUIRE(isfinite(loss));
        REQUIRE(one.turn == (kind == 9 || kind == 15));
    }
    double rate;
    ElisaLearnObjective local = {.kind = 16, .weight = 1, .kept = &wishes};
    REQUIRE(variance[0] > 0 && elisa_learn_objectives_stable_rate(&local, &rate, 1) == 0 && rate > 0);
    REQUIRE(elisa_learn_objectives_stable_rate(&squared, &rate, 1) == 1);

    /* The same turn draws the same groups, and blocks take a turn each. */
    double alone, blocks[2];
    float twice[2 * SIZE], apart[2 * SIZE] = {0};
    ElisaLearnObjective grouped = {.kind = 9, .weight = 1, .size = 2, .seed = 3, .turn = 5}, again = grouped;
    memset(signals, 0, sizeof signals);
    REQUIRE(elisa_learn_objectives_aim(&grouped, &given, RATES, SIZE, WIDTH, BATCH, signals, SIZE, &alone, 1) == 0 && grouped.turn == 6);
    memcpy(twice, RATES, sizeof RATES);
    memcpy(twice + SIZE, RATES, sizeof RATES);
    REQUIRE(elisa_learn_objectives_decorrelate(&again, twice, 2 * SIZE, WIDTH, apart, 2 * SIZE, blocks, 2) == 0 && again.turn == 7);
    REQUIRE(blocks[0] == alone && memcmp(apart, signals, sizeof signals) == 0);
    REQUIRE(elisa_learn_objectives_decorrelate(&again, twice, 2 * SIZE, WIDTH, apart, 2 * SIZE, blocks, 0) == 1);

    /* A row with two guesses of one feature: scores, means, spreads. The second is the more probable. */
    const float row[6] = {0.0f, 1.0f, 5.0f, -5.0f, 0.0f, 1.0f};
    float shares[2], means[2], spreads[2], chances[2], stands[2];
    REQUIRE(elisa_learn_objectives_guesses(row, 6, 0.5f, shares, 2, means, 2, spreads, 2) == 0);
    REQUIRE(elisa_learn_objectives_probabilities(row, 2, 2, chances, 2) == 0);
    REQUIRE(elisa_learn_objectives_variances(row + 4, 2, 0.5f, stands, 2) == 0);
    REQUIRE(means[0] == -5.0f && means[1] == 5.0f && shares[0] > shares[1] && fabsf(shares[0] - chances[1]) < 1e-6f);
    REQUIRE(spreads[0] == stands[1] && spreads[1] == stands[0] && fabsf(stands[0] - 0.5f - logf(2)) < 1e-6f);
    REQUIRE(elisa_learn_objectives_guesses(row, 5, 0.5f, shares, 2, means, 2, spreads, 2) == 1);

    double found[3];
    REQUIRE(elisa_learn_objectives_measure(RATES, SIZE, WIDTH, 0.01f, found, 3) == 0);
    REQUIRE(found[0] >= 1 && found[0] <= WIDTH && found[1] == 0 && found[2] >= 0 && found[2] <= 1);
    return 0;
}
