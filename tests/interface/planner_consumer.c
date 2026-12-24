/* Keeps what a planner knows of two models from C: it trusts them by what they expected, and goes on from a file. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn_predictions.h"

enum { SHAPE = 1, NOT_FINITE = 2, STORAGE = 6, FORMAT = 7, LIMITS = 40, MODELS = 2, RANDOM = 627 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

static const char *path = "build/library_test/planner";

static double *part(uint64_t planner, int number, uint64_t length) {
    uint64_t lent[4];
    REQUIRE(elisa_learn_planner_lend(planner, lent, 4) == 0 && lent[2 * number + 1] == length);
    return (double *)(uintptr_t)lent[2 * number];
}

static void refuses(uint64_t planner) {
    ElisaLearnPlannerRule rule = {.gamma = NAN};
    double impossible[MODELS] = {-INFINITY, -INFINITY}, together = 7;
    const double before = part(planner, 0, MODELS)[0];
    uint64_t none = 0;
    REQUIRE(elisa_learn_planner_change(planner, &rule) == LIMITS);
    rule.gamma = 0.5;
    REQUIRE(elisa_learn_planner_open(0, &rule, 1, &none, 1) == SHAPE && none == 0);
    rule.switching = 1;
    REQUIRE(elisa_learn_planner_open(MODELS, &rule, 1, &none, 1) == LIMITS && none == 0);
    REQUIRE(elisa_learn_planner_weigh(planner, impossible, MODELS, &together, 1) == NOT_FINITE && together == 7);
    REQUIRE(elisa_learn_planner_weigh(planner, impossible, 1, &together, 1) == SHAPE && part(planner, 0, MODELS)[0] == before);
    REQUIRE(elisa_learn_planner_load("build/library_test/no_planner", &none, 1) == STORAGE && elisa_learn_planner_close(0) == 0);
}

int main(void) {
    ElisaLearnPlannerRule rule = {.gamma = 0.9, .caution = 0.1, .switching = 0.25}, found = {0};
    double evidence[MODELS], together = 0;
    uint64_t planner = 0, again = 0;
    evidence[0] = log(0.75);
    evidence[1] = log(0.25);
    REQUIRE(elisa_learn_planner_open(MODELS, &rule, 7, &planner, 1) == 0 && planner != 0);
    REQUIRE(elisa_learn_planner_weigh(planner, evidence, MODELS, &together, 1) == 0 && fabs(together - log(0.5)) < 1e-12);
    REQUIRE(fabs(part(planner, 0, MODELS)[0] - 0.75) < 1e-12);
    REQUIRE(elisa_learn_planner_pass_step(planner) == 0 && fabs(part(planner, 0, MODELS)[0] - 0.625) < 1e-12);
    refuses(planner);

    rule.curiosity = 2;
    REQUIRE(elisa_learn_planner_change(planner, &rule) == 0 && elisa_learn_planner_save(planner, path) == 0);
    REQUIRE(elisa_learn_planner_load(path, &again, 1) == 0 && elisa_learn_planner_rule(again, &found) == 0);
    REQUIRE(found.gamma == 0.9 && found.curiosity == 2 && found.switching == 0.25 && found.valued == 0);
    REQUIRE(memcmp(part(planner, 0, MODELS), part(again, 0, MODELS), MODELS * sizeof(double)) == 0);
    REQUIRE(memcmp(part(planner, 1, RANDOM), part(again, 1, RANDOM), RANDOM * sizeof(double)) == 0);
    REQUIRE(elisa_learn_planner_close(again) == 0);
    REQUIRE(elisa_learn_planner_over(part(planner, 0, MODELS), MODELS, part(planner, 1, RANDOM), RANDOM, &rule, &again, 1) == 0);
    REQUIRE(part(again, 0, MODELS)[1] == part(planner, 0, MODELS)[1] && elisa_learn_planner_close(again) == 0);
    REQUIRE(elisa_learn_planner_close(planner) == 0);
    FILE *file = fopen(path, "ab");
    REQUIRE(file != NULL && fputc(1, file) == 1 && fclose(file) == 0);
    REQUIRE(elisa_learn_planner_load(path, &again, 1) == FORMAT);
    return 0;
}
