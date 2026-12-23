/* Learns to tell three kinds of flowers apart from a file alone, through the headers. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_credit.h"
#include "elisa_learn_networks.h"

enum { ROWS = 150, FEATURES = 2, KINDS = 3, LAYERS = 2, LENGTH = 5 + 3 * LAYERS + 1, ROUNDS = 200, CHOICE = 3 };
enum { SHAPE = 1, STORAGE = 6, UNKNOWN = 8, RAGGED = 14, NOT_A_NUMBER = 15, NO_COLUMN = 16 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

#define BYTES(text) (const uint8_t *)(text), strlen(text)

static uint32_t state = 5;

static double drawn(void) {
    state = state * 1664525u + 1013904223u;
    return (double)(state >> 8) / 8388608.0 - 1.0;
}

static void written(const char *path) {
    static const char *const kinds[KINDS] = {"\"rose, red\"", "aster", " lily "};
    FILE *file = fopen(path, "w");
    REQUIRE(file != NULL && fprintf(file, "length,width,kind\r\n\r\n") > 0);
    for (int row = 0; row < ROWS; ++row)
        REQUIRE(fprintf(file, "%.17g, %g,%s\n", 100 * (row % KINDS) + 60 * drawn(), 0.3 * drawn() + (row % KINDS == 1), kinds[row % KINDS]) > 0);
    REQUIRE(fclose(file) == 0);
}

/* The largest of a row's rates is the class it names. */
static int right(const float *rates, const uint32_t *codes) {
    int count = 0;
    for (int row = 0; row < ROWS; ++row) {
        uint32_t best = 0;
        for (uint32_t kind = 1; kind < KINDS; ++kind)
            if (rates[row * KINDS + kind] > rates[row * KINDS + best]) best = kind;
        count += best == codes[row];
    }
    return count;
}

static void learned(const double *samples, const uint32_t *codes) {
    const uint64_t widths[LAYERS + 1] = {FEATURES, 8, KINDS}, activations[LAYERS] = {1, 0}, extras[LAYERS] = {0, 0};
    const ElisaLearnCreditRule rule = {.eta = 0.01, .adam = 1, .momentum = 0.9, .second_decay = 0.999, .epsilon = 1e-8};
    const ElisaLearnPractice practice = {.rows = 25, .aim = CHOICE, .weight = 1, .shuffled = 1};
    const ElisaLearnCreditBlock block = {.dt = 1, .tau_m = 1, .tau_r = 1, .steps = 1, .rows = ROWS, .fresh = 1};
    static float inputs[ROWS * FEATURES], targets[ROWS * KINDS], rates[ROWS * (8 + KINDS)];
    uint64_t counts[LENGTH], completed;
    double losses[ROUNDS];
    for (int index = 0; index < ROWS * FEATURES; ++index) inputs[index] = (float)samples[index];
    for (int row = 0; row < ROWS; ++row) targets[row * KINDS + codes[row]] = 1;
    REQUIRE(elisa_learn_network_describe(counts, LENGTH, 25, widths, LAYERS + 1, activations, LAYERS, extras, LAYERS, 2) == 0);
    const size_t size = (size_t)elisa_learn_network_cells(counts, LENGTH);
    float *cells = calloc(size, sizeof *cells);
    REQUIRE(cells != NULL && elisa_learn_network_begin(counts, LENGTH, cells, size, 1) == 0);
    REQUIRE(elisa_learn_credit_practise(counts, LENGTH, cells, size, (ElisaLearnCreditRule *)&rule, (ElisaLearnPractice *)&practice, NULL, 0,
                                        inputs, ROWS * FEATURES, targets, ROWS * KINDS, losses, ROUNDS, &completed, 1) == 0);
    REQUIRE(completed == ROUNDS && losses[ROUNDS - 1] < 0.2 * losses[0]);
    REQUIRE(elisa_learn_credit_run(counts, LENGTH, cells, size, (ElisaLearnCreditBlock *)&block, inputs, ROWS * FEATURES, NULL, 0, NULL, 0,
                                   rates, ROWS * (8 + KINDS)) == 0);
    REQUIRE(right(rates + ROWS * 8, codes) >= ROWS * 95 / 100);
    free(cells);
}

static void from_a_file(const char *path) {
    ElisaLearnTableFormat format = {.delimiter = ',', .header = 1, .labelled = 1, .label_column = -1};
    ElisaLearnTable table;
    uint64_t length = 0, classes = 0, numbers[ROWS], ends[ROWS], examples[ROWS];
    double samples[ROWS * FEATURES], means[FEATURES], deviations[FEATURES];
    uint32_t codes[ROWS];
    REQUIRE(elisa_learn_file_size(path, &length) == 0 && length > 0);
    uint8_t *text = malloc(length);
    REQUIRE(text != NULL && elisa_learn_file_read(path, text, length) == 0);
    REQUIRE(elisa_learn_file_read(path, text, length - 1) == SHAPE);
    REQUIRE(elisa_learn_table_measure(text, length, &format, &table) == 0);
    REQUIRE(table.rows == ROWS && table.features == FEATURES && table.label_bytes == ROWS / 3 * (9 + 5 + 4));
    uint8_t *labels = malloc(table.label_bytes);
    REQUIRE(labels != NULL);
    REQUIRE(elisa_learn_table_read(text, length, &format, &table, samples, ROWS * FEATURES, numbers, ROWS, ends, ROWS, labels,
                                   table.label_bytes) == 0);
    REQUIRE(numbers[0] == 3 && numbers[ROWS - 1] == ROWS + 2 && ends[0] == 9 && memcmp(labels, "rose, redasterlily", 18) == 0);
    REQUIRE(elisa_learn_labels_number(labels, table.label_bytes, ends, ROWS, codes, ROWS, examples, ROWS, &classes) == 0);
    REQUIRE(classes == KINDS && codes[0] == 2 && codes[1] == 0 && codes[2] == 1 && examples[2] % KINDS == 0);
    REQUIRE(elisa_learn_samples_moments(samples, ROWS * FEATURES, 2, means, FEATURES, deviations, FEATURES) == 0);
    REQUIRE(elisa_learn_samples_scale(samples, ROWS * FEATURES, means, FEATURES, deviations, FEATURES) == 0);
    learned(samples, codes);
    free(text), free(labels);
    REQUIRE(elisa_learn_file_size("/no/such/table.csv", &length) == STORAGE);
}

/* What cannot be read says where it is, and labels are found among classes that are known. */
static void refused(void) {
    const char *const ragged = "1,2,a\n\n1,a\n", *const wrong = "1,2,a\n3,x1 ,b\n";
    ElisaLearnTableFormat format = {.delimiter = ',', .labelled = 1, .label_column = 2};
    ElisaLearnTable table;
    double samples[4];
    uint64_t ends[2], unknown = 9;
    const uint64_t one = 1, classes[2] = {1, 2}, given[3] = {1, 2, 3};
    uint8_t labels[2];
    uint32_t codes[3];
    REQUIRE(elisa_learn_table_measure(BYTES(ragged), &format, &table) == RAGGED);
    REQUIRE(table.row == 3 && table.columns == 2 && table.features == 3 && table.start == 7 && table.end == 10);
    REQUIRE(elisa_learn_table_measure(BYTES(wrong), &format, &table) == 0 && table.rows == 2);
    REQUIRE(elisa_learn_table_read(BYTES(wrong), &format, &table, samples, 4, NULL, 0, ends, 2, labels, 2) == NOT_A_NUMBER);
    REQUIRE(table.row == 2 && strncmp(wrong + table.start, "x1 ", table.end - table.start) == 0);
    format.label_column = 3;
    REQUIRE(elisa_learn_table_measure(BYTES(wrong), &format, &table) == NO_COLUMN && table.columns == 3);
    REQUIRE(elisa_learn_labels_find(BYTES("bab"), given, 3, BYTES("ba"), classes, 2, codes, 3, &unknown) == 0);
    REQUIRE(codes[0] == 0 && codes[1] == 1 && codes[2] == 0);
    REQUIRE(elisa_learn_labels_find(BYTES("bab"), given, 3, BYTES("b"), &one, 1, codes, 3, &unknown) == UNKNOWN && unknown == 1);
}

int main(int count, char **arguments) {
    REQUIRE(count == 2 && elisa_learn_abi_version() == 1);
    written(arguments[1]);
    from_a_file(arguments[1]);
    refused();
    printf("tables: success\n");
    return 0;
}
