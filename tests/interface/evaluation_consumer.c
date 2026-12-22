/* Scores predictions through elisa_learn.h alone, against answers worked out by hand. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "elisa_learn.h"

enum { SHAPE = 1, LABEL = 8, ONE_SIDED = 9 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

static int near(double found, double expected) { return fabs(found - expected) < 1e-12; }

static void classes(void) {
    static const double rates[9] = {0.7, 0.2, 0.1, 0.1, 0.8, 0.1, 0.3, 0.3, 0.4};
    static const float single[9] = {0.7f, 0.2f, 0.1f, 0.1f, 0.8f, 0.1f, 0.3f, 0.3f, 0.4f};
    static const int64_t labels[3] = {0, 1, 0}, outside[3] = {0, 3, 0};
    static const double measures[9] = {1, 0.5, 2.0 / 3, 1, 1, 1, 0, 0, 0};
    int64_t found[3];
    uint64_t counts[9], support[3];
    double value, scores[9], rows[9];
    REQUIRE(elisa_learn_predict_f64(rates, 9, 3, found, 3) == 0);
    REQUIRE(found[0] == 0 && found[1] == 1 && found[2] == 2);
    REQUIRE(elisa_learn_predict_f32(single, 9, 3, found, 3) == 0 && found[2] == 2);
    REQUIRE(elisa_learn_top_f64(rates, 9, 3, labels, 3, 1, &value, 1) == 0 && near(value, 2.0 / 3));
    /* Equal rates rank in class order, so class 0 is second in the last row. */
    REQUIRE(elisa_learn_top_f64(rates, 9, 3, labels, 3, 2, &value, 1) == 0 && value == 1);
    REQUIRE(elisa_learn_top_f64(rates, 9, 3, labels, 3, 4, &value, 1) == SHAPE);
    REQUIRE(elisa_learn_cross_entropy_f64(rates, 9, 3, labels, 3, 1e-12, &value, 1) == 0);
    REQUIRE(near(value, -(log(0.7) + log(0.8) + log(0.3)) / 3));
    REQUIRE(elisa_learn_cross_entropy_f64(rates, 9, 3, outside, 3, 1e-12, &value, 1) == LABEL);
    REQUIRE(elisa_learn_confusion_f64(rates, 9, 3, labels, 3, counts, 9) == 0);
    for (int cell = 0; cell < 9; cell++) REQUIRE(counts[cell] == (cell == 0 || cell == 2 || cell == 4));
    REQUIRE(elisa_learn_class_scores(counts, 9, scores, 9, support, 3) == 0);
    for (int index = 0; index < 9; index++) REQUIRE(near(scores[index], measures[index]));
    REQUIRE(support[0] == 2 && support[1] == 1 && support[2] == 0);
    REQUIRE(elisa_learn_balanced_accuracy(counts, 9, 3, &value, 1) == 0 && value == 0.75);
    REQUIRE(elisa_learn_one_hot(labels, 3, 3, rows, 9) == 0);
    for (int cell = 0; cell < 9; cell++) REQUIRE(rows[cell] == (cell == 0 || cell == 4 || cell == 6));
    REQUIRE(elisa_learn_one_hot(labels, 3, 3, rows, 8) == SHAPE);
}

static void ranking(void) {
    static const double rates[8] = {0.9, 0.1, 0.6, 0.4, 0.6, 0.4, 0.2, 0.8};
    static const int64_t labels[4] = {0, 0, 1, 1}, same[4] = {1, 1, 1, 1};
    double area;
    /* Of the four pairs three are in order and one is tied. */
    REQUIRE(elisa_learn_roc_area_f64(rates, 8, 2, labels, 4, &area, 1) == 0 && area == 0.875);
    REQUIRE(elisa_learn_roc_area_f64(rates, 8, 2, same, 4, &area, 1) == ONE_SIDED);
}

static void values(void) {
    static const double found[3] = {1, 2, 4}, targets[3] = {1, 2, 3};
    static const float single[3] = {1, 2, 4};
    double value;
    REQUIRE(elisa_learn_squared_error_f64(found, 3, targets, 3, &value, 1) == 0 && near(value, 1.0 / 3));
    REQUIRE(elisa_learn_absolute_error_f32(single, 3, targets, 3, &value, 1) == 0 && near(value, 1.0 / 3));
    REQUIRE(elisa_learn_determination_f64(found, 3, targets, 3, 1, &value, 1) == 0 && value == 0.5);
    REQUIRE(elisa_learn_determination_f64(found, 3, targets, 3, 2, &value, 1) == SHAPE);
}

int main(void) {
    classes();
    ranking();
    values();
    return 0;
}
