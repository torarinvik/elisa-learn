/* Reads a data set from C, divides, scales and frames it, and gets it back from a file. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"

enum { SHAPE = 1, STORAGE = 6, UNKNOWN = 8, RAGGED = 14, NOT_A_NUMBER = 15, LIMITS = 40 };
enum { ROWS = 5, WIDTH = 2, CLASSES = 2, BATCH = 4, STEPS = 2, FRAMES = 4 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

static const char *table = "build/library_test/samples.csv", *kept = "build/library_test/samples";
static const ElisaLearnTableFormat commas = {.delimiter = ',', .header = 0, .labelled = 1, .label_column = -1};

static void write_table(const char *text) {
    FILE *file = fopen(table, "wb");
    REQUIRE(file != NULL && fputs(text, file) >= 0 && fclose(file) == 0);
}

static int32_t read_table(const char *text, uint64_t *fault, uint64_t *set) {
    write_table(text);
    return elisa_learn_sample_set_read(table, (ElisaLearnTableFormat *)&commas, fault, 3, set, 1);
}

static void tables(uint64_t *set) {
    uint64_t fault[3] = {0}, place[8], other = 0, numbered = 0, unknown = 9;
    REQUIRE(read_table("1,2,pear\n3,4\n", fault, set) == RAGGED && fault[0] == 2 && fault[1] == 2 && fault[2] == 3 && *set == 0);
    REQUIRE(read_table("1,2,pear\n3,four,fig\n", fault, set) == NOT_A_NUMBER && fault[0] == 2);
    REQUIRE(elisa_learn_sample_set_read("build/library_test/no_table", (ElisaLearnTableFormat *)&commas, fault, 3, set, 1) == STORAGE);
    REQUIRE(read_table("1,10,pear\n3,30,fig\n5,50,pear\n7,70,fig\n9,90,pear\n", fault, set) == 0 && *set != 0);
    REQUIRE(elisa_learn_sample_set_lend(*set, place, 8) == 0 && place[1] == ROWS * WIDTH && place[3] == ROWS && place[7] == CLASSES && elisa_learn_sample_set_width(*set) == WIDTH);
    REQUIRE(((double *)(uintptr_t)place[0])[3] == 30 && ((uint32_t *)(uintptr_t)place[2])[0] == 1);
    REQUIRE(memcmp((char *)(uintptr_t)place[4], "figpear", 7) == 0 && ((uint64_t *)(uintptr_t)place[6])[0] == 3);

    /* The only class of another table has the number that it has here, and this one has a class that is not there. */
    REQUIRE(read_table("2,20,pear\n", fault, &other) == 0);
    REQUIRE(elisa_learn_sample_set_number_as(other, *set, &unknown, 1, &numbered, 1) == 0 && elisa_learn_sample_set_lend(numbered, place, 8) == 0);
    REQUIRE(*(uint32_t *)(uintptr_t)place[2] == 1 && place[7] == CLASSES && elisa_learn_sample_set_close(numbered) == 0);
    REQUIRE(elisa_learn_sample_set_number_as(*set, other, &unknown, 1, &numbered, 1) == UNKNOWN && unknown == 1);
    REQUIRE(elisa_learn_sample_set_close(other) == 0);
}

static void parts(uint64_t set) {
    uint64_t places[ROWS], held = 0, times[ROWS] = {0}, part = 0, place[8];
    REQUIRE(elisa_learn_sample_set_divide(set, 0.4, 3, 0, places, ROWS, &held, 1) == 0 && held == 2);
    REQUIRE(elisa_learn_sample_set_divide(set, 1, 3, 0, places, ROWS, &held, 1) == LIMITS);
    REQUIRE(elisa_learn_sample_set_divide(set, 0.4, 3, 0, places, ROWS - 1, &held, 1) == SHAPE);
    for (uint64_t fold = 0; fold < 3; ++fold) {
        REQUIRE(elisa_learn_sample_set_fold(set, fold, 3, 3, 1, places, ROWS, &held, 1) == 0 && held >= 1 && held <= 2);
        for (uint64_t index = 0; index < held; ++index) ++times[places[index]];
    }
    for (int row = 0; row < ROWS; ++row) REQUIRE(times[row] == 1);
    REQUIRE(elisa_learn_sample_set_take(set, places, held, &part, 1) == 0 && elisa_learn_sample_set_lend(part, place, 8) == 0);
    REQUIRE(place[1] == held * WIDTH && ((double *)(uintptr_t)place[0])[0] == 2 * (double)places[0] + 1);
    REQUIRE(elisa_learn_sample_set_close(part) == 0);
}

static void frames(uint64_t set) {
    float inputs[FRAMES * BATCH * WIDTH], targets[FRAMES * BATCH * CLASSES];
    REQUIRE(elisa_learn_sample_set_frames(set, BATCH, STEPS) == FRAMES && elisa_learn_sample_set_frames(set, 0, STEPS) == 0);
    REQUIRE(elisa_learn_sample_set_inputs(set, BATCH, STEPS, inputs, FRAMES * BATCH * WIDTH) == 0);
    REQUIRE(elisa_learn_sample_set_targets(set, BATCH, STEPS, 1, -1, targets, FRAMES * BATCH * CLASSES) == 0);
    /* The third frame begins with the last sample, and goes on with the first one. */
    REQUIRE(inputs[2 * BATCH * WIDTH] == 9 && inputs[2 * BATCH * WIDTH + WIDTH] == 1 && inputs[BATCH * WIDTH] == 1);
    REQUIRE(targets[0] == -1 && targets[1] == 1 && targets[2] == 1 && targets[3] == -1);
    REQUIRE(elisa_learn_sample_set_inputs(set, BATCH, STEPS, inputs, 1) == SHAPE);
}

static void scales(uint64_t set) {
    uint64_t place[8], scale = 0, loaded = 0;
    double *values, sum = 0, squares = 0;
    REQUIRE(elisa_learn_sample_set_lend(set, place, 8) == 0);
    values = (double *)(uintptr_t)place[0];
    REQUIRE(elisa_learn_sample_scale_standard(set, &scale, 1) == 0 && elisa_learn_sample_scale_save(scale, kept) == 0);
    REQUIRE(elisa_learn_sample_scale_load(kept, &loaded, 1) == 0 && elisa_learn_sample_scale_apply(loaded, values, ROWS * WIDTH) == 0);
    for (int row = 0; row < ROWS; ++row) sum += values[row * WIDTH + 1], squares += values[row * WIDTH + 1] * values[row * WIDTH + 1];
    REQUIRE(fabs(sum) < 1e-12 && fabs(squares / ROWS - 1) < 1e-12);
    REQUIRE(elisa_learn_sample_scale_undo(scale, values, ROWS * WIDTH) == 0 && fabs(values[3] - 30) < 1e-12);
    REQUIRE(elisa_learn_sample_scale_apply(scale, values, 3) == SHAPE && elisa_learn_sample_set_load(kept, &loaded, 1) != 0);
    REQUIRE(elisa_learn_sample_scale_close(loaded) == 0 && elisa_learn_sample_scale_close(scale) == 0);
    REQUIRE(elisa_learn_sample_scale_between(set, 1, 1, &scale, 1) == LIMITS);
}

static void files(void) {
    const double numbers[2] = {1, 2};
    uint64_t set = 0, loaded = 0, one[8], other[8];
    REQUIRE(elisa_learn_sample_set_moons(20, 0.1, 5, &set, 1) == 0 && elisa_learn_sample_set_save(set, kept) == 0);
    REQUIRE(elisa_learn_sample_set_load(kept, &loaded, 1) == 0);
    REQUIRE(elisa_learn_sample_set_lend(set, one, 8) == 0 && elisa_learn_sample_set_lend(loaded, other, 8) == 0 && one[1] == other[1]);
    REQUIRE(memcmp((void *)(uintptr_t)one[0], (void *)(uintptr_t)other[0], one[1] * sizeof(double)) == 0);
    REQUIRE(elisa_learn_sample_set_close(set) == 0 && elisa_learn_sample_set_close(loaded) == 0 && elisa_learn_sample_set_close(0) == 0);
    REQUIRE(elisa_learn_sample_set_spirals(20, 1, 1.5, 0, 5, &set, 1) == LIMITS);
    /* Samples without classes lend no names, and have nothing to answer. */
    REQUIRE(elisa_learn_sample_set_open(numbers, 2, 1, NULL, 0, NULL, 0, NULL, 0, &set, 1) == 0 && elisa_learn_sample_set_lend(set, one, 8) == 0);
    REQUIRE(one[2] == 0 && one[3] == 0 && one[7] == 0 && elisa_learn_sample_set_targets(set, 1, 1, 1, 0, NULL, 0) == SHAPE);
    REQUIRE(elisa_learn_sample_set_close(set) == 0);
}

int main(void) {
    uint64_t set = 0;
    tables(&set);
    parts(set);
    frames(set);
    scales(set);
    files();
    REQUIRE(elisa_learn_sample_set_close(set) == 0);
    puts("sample sets: ok");
    return 0;
}
