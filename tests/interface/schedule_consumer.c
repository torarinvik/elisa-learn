/* Follows learning-rate schedules through elisa_learn.h alone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "elisa_learn.h"

enum { PLATEAU = 8 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

static void rates(void) {
    REQUIRE(elisa_learn_rate_step(1, 0.5, 2, 3) == 0.5);
    REQUIRE(elisa_learn_rate_exponential(2, 0.5, 2) == 0.5);
    REQUIRE(elisa_learn_rate_cosine(1, 4, 0.25, 0) == 1 && elisa_learn_rate_cosine(1, 4, 0.25, 9) == 0.25);
    REQUIRE(elisa_learn_rate_linear(1, 4, 0, 1) == 0.75);
    /* Cycles of 2, 4 and 8 passes start at passes 0, 2 and 6. */
    REQUIRE(elisa_learn_rate_restarts(1, 2, 0, 2, 2) == 1 && elisa_learn_rate_restarts(1, 2, 0, 2, 6) == 1);
    REQUIRE(elisa_learn_rate_warmup(4, 0) == 0.25 && elisa_learn_rate_warmup(4, 9) == 1);
    /* No passes give no rate, and the last pass that can be counted still has one. */
    REQUIRE(isnan(elisa_learn_rate_step(1, 0.5, 0, 0)) && isnan(elisa_learn_rate_cosine(1, 0, 0, 0)));
    REQUIRE(isnan(elisa_learn_rate_linear(1, 0, 0, 0)) && isnan(elisa_learn_rate_warmup(0, 0)));
    REQUIRE(isnan(elisa_learn_rate_restarts(1, 0, 0, 1, 0)) && isnan(elisa_learn_rate_restarts(1, 1, 0, 0, 0)));
    REQUIRE(isfinite(elisa_learn_rate_restarts(1, 3, 0, 5, UINT64_MAX)));
    REQUIRE(isfinite(elisa_learn_rate_restarts(1, 3, 0, 1, UINT64_MAX)));
}

static void plateau(void) {
    static const double losses[] = {1, 0.995, 0.99, 0.5, 0.6, 0.7, 0.8, 0.9, 1};
    static const double expected[] = {1, 1, 1, 0.5, 0.5, 0.5, 0.3, 0.3, 0.3};
    double state[PLATEAU];
    REQUIRE(elisa_learn_plateau_begin(state, PLATEAU, 1, 0.5, 2, 0.3, 0.01) == 0);
    for (size_t index = 0; index < sizeof losses / sizeof *losses; index++) {
        REQUIRE(state[0] == expected[index]);
        REQUIRE(elisa_learn_plateau_observe(state, PLATEAU, losses[index]) == 0);
    }
    REQUIRE(elisa_learn_plateau_observe(state, PLATEAU - 1, 1) == 1);
    REQUIRE(elisa_learn_plateau_begin(state, PLATEAU, 1, 1, 2, 0, 0) == 10);
    REQUIRE(elisa_learn_plateau_begin(state, PLATEAU, 1, 0.5, 0, 0, 0) == 10);
    REQUIRE(elisa_learn_plateau_begin(state, PLATEAU, 1, 0.5, 2, -1, 0) == 10);
    REQUIRE(elisa_learn_plateau_begin(state, PLATEAU, 1, 0.5, 2, 0, INFINITY) == 10);
}

int main(void) {
    REQUIRE(elisa_learn_abi_version() == 1);
    rates();
    plateau();
    return 0;
}
