/* Owns a mixture with another among its experts by one number: teaches it, takes networks out and puts them back,
   changes its experts, and keeps it in a file. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn_mixtures.h"
#include "elisa_learn_networks.h"

enum { ROWS = 16, INPUTS = 2, HIDDEN = 5, ADAM = 2, MOST = 4, SHAPE = 1, FORMAT = 7, WAITING = 51, COUNT = 57 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

typedef struct {
    ElisaLearnMixture members[MOST];
    size_t count;
} List;

static List whole(uint64_t tree) {
    List list = {.count = elisa_learn_mixture_tree_count(tree)};
    REQUIRE(list.count > 0 && list.count <= MOST && elisa_learn_mixture_tree_lend(tree, list.members, list.count) == 0);
    return list;
}

/* A network with a curved layer between, or none where there are no hidden neurons. */
static uint64_t network(uint64_t rows, uint64_t hidden, uint64_t outputs, uint64_t seed) {
    const uint64_t deep[] = {INPUTS, hidden, outputs}, flat[] = {INPUTS, outputs}, kinds[] = {1, 0}, extras[] = {0, 0};
    const size_t layers = hidden ? 2 : 1, length = elisa_learn_network_counts(layers);
    uint64_t *counts = calloc(length, sizeof *counts), handle = 0;
    REQUIRE(elisa_learn_network_describe(counts, length, rows, hidden ? deep : flat, layers + 1, hidden ? kinds : &kinds[1], layers, extras,
                                         layers, ADAM) == 0);
    const size_t size = elisa_learn_network_cells(counts, length);
    float *cells = calloc(size, sizeof *cells);
    REQUIRE(elisa_learn_network_begin(counts, length, cells, size, seed) == 0);
    REQUIRE(elisa_learn_network_own(counts, length, cells, size, &handle, 1) == 0 && handle != 0);
    free(cells);
    free(counts);
    return handle;
}

/* One of a network and a mixture of two answers each row, or two networks where there is nothing within. */
static uint64_t mixture(uint64_t within, uint64_t seed) {
    const ElisaLearnMixtureRule rule = {.price = 0.0, .entropy = 0.01, .seed = (uint32_t)seed};
    const uint64_t router = network(ROWS, 0, 2, seed), first = network(1, HIDDEN, 1, seed + 1),
                   second = within ? 0 : network(1, 0, 1, seed + 2), experts[] = {first, second};
    uint64_t tree = 0;
    REQUIRE(elisa_learn_mixture_tree_open(router, experts, 2, &within, within != 0, ADAM, 1, &rule, NULL, 0, &tree, 1) == 0 && tree != 0);
    REQUIRE(elisa_learn_network_disown(router) == 0 && elisa_learn_network_disown(first) == 0);
    REQUIRE(elisa_learn_network_disown(second) == 0);
    return tree;
}

/* Answer rows that depend on NUMBER and learn from them, and return the mean of half the squared errors. */
static double lesson(const ElisaLearnMixture *list, size_t count, int number, int stops) {
    const ElisaLearnMixtureStep rule = {.eta = 0.01, .momentum = 0.9, .second_decay = 0.999, .epsilon = 1e-8, .adam = 1};
    float inputs[INPUTS * ROWS], answers[ROWS], signals[ROWS], rewards[ROWS];
    double error = 0;
    for (int place = 0; place < INPUTS * ROWS; place++) inputs[place] = (float)((place * 7919 + number * 104729) % 2001) / 1000.0f - 1.0f;
    REQUIRE(elisa_learn_mixtures_answer(list, count, 1, inputs, INPUTS * ROWS, 1, answers, ROWS) == 0);
    for (int row = 0; row < ROWS; row++) {
        const float across = inputs[INPUTS * row], up = inputs[INPUTS * row + 1];
        signals[row] = (across > 0 ? 2 * up : 1 - up) - answers[row];
        rewards[row] = -signals[row] * signals[row];
        error += signals[row] * signals[row] / 2 / ROWS;
    }
    if (stops)
        REQUIRE(elisa_learn_mixtures_credit(list, count, 1, 0, signals, ROWS, NULL, 0) == 0);
    else
        REQUIRE(elisa_learn_mixtures_learn(list, count, &rule, 1, signals, ROWS, rewards, ROWS) == 0);
    return error;
}

static double lessons(uint64_t tree, int first, int last) {
    const List list = whole(tree);
    double error = 0;
    for (int number = first; number < last; number++) error = 0.98 * error + 0.02 * lesson(list.members, list.count, number, 0);
    return error;
}

/* The files of both, which hold all that they know, are the same. */
static int same(uint64_t first, uint64_t second, const char *path) {
    static char bytes[2][1 << 16];
    size_t lengths[2];
    const uint64_t trees[] = {first, second};
    for (int one = 0; one < 2; one++) {
        REQUIRE(elisa_learn_mixture_tree_save(trees[one], path) == 0);
        FILE *file = fopen(path, "rb");
        REQUIRE(file != NULL);
        lengths[one] = fread(bytes[one], 1, sizeof bytes[one], file);
        fclose(file);
        REQUIRE(lengths[one] > 0 && lengths[one] < sizeof bytes[one]);
    }
    return lengths[0] == lengths[1] && memcmp(bytes[0], bytes[1], lengths[0]) == 0;
}

/* Write a mixture of networks as one file for what it remembers and one for each network, and gather them again. */
static void in_parts(const char *path) {
    enum { FILES = 3, LENGTH = 512 };
    char names[FILES + 1][LENGTH], paths[FILES * LENGTH];
    uint64_t tree = mixture(0, 21), again = 0, own = 0, arrays[4];
    size_t used = 0;
    lessons(tree, 0, 30);
    for (uint64_t place = 0; place <= FILES; place++) REQUIRE(snprintf(names[place], LENGTH, "%s.%d", path, (int)place) < LENGTH);
    const ElisaLearnMixture one = whole(tree).members[0];
    REQUIRE(elisa_learn_mixture_save(one.router.counts, one.router.count_length, one.router.cells, one.router.cell_length, one.experts.counts,
                                     one.experts.count_length, one.experts.cells, one.experts.cell_length, one.state, one.state_length,
                                     one.choices, one.choice_length, one.cells, one.cell_length, names[FILES]) == 0);
    for (uint64_t place = 0; place < FILES; place++) {
        /* The router comes first, whose place in the mixture is the last one. */
        REQUIRE(elisa_learn_mixture_tree_network(tree, 0, place == 0 ? FILES - 1 : place - 1, &own, 1) == 0);
        REQUIRE(elisa_learn_network_lend(own, arrays, 4) == 0);
        REQUIRE(elisa_learn_network_save((uint64_t *)(uintptr_t)arrays[0], arrays[1], (float *)(uintptr_t)arrays[2], arrays[3], names[place]) == 0);
        REQUIRE(elisa_learn_network_disown(own) == 0);
        memcpy(paths + used, names[place], strlen(names[place]) + 1);
        used += strlen(names[place]) + 1;
    }
    const uint8_t *text = (const uint8_t *)paths;
    const size_t two = strlen(names[0]) + strlen(names[1]) + 2;
    REQUIRE(elisa_learn_mixture_tree_gather(names[FILES], text, used - 1, &again, 1) == SHAPE);
    REQUIRE(elisa_learn_mixture_tree_gather(names[FILES], text, two, &again, 1) == COUNT);
    REQUIRE(elisa_learn_mixture_tree_gather(names[0], text, used, &again, 1) == FORMAT);
    REQUIRE(elisa_learn_mixture_tree_gather(names[FILES], text, used, &again, 1) == 0);
    REQUIRE(lessons(tree, 30, 60) == lessons(again, 30, 60) && same(tree, again, path));
    REQUIRE(elisa_learn_mixture_tree_close(tree) == 0 && elisa_learn_mixture_tree_close(again) == 0);
    for (int place = 0; place <= FILES; place++) REQUIRE(remove(names[place]) == 0);
}

int main(int count, char **arguments) {
    REQUIRE(count == 2);
    const char *path = arguments[1];
    uint64_t inner = mixture(0, 11), tree = mixture(inner, 5), other = 0, own = 0, resumed = 0;
    REQUIRE(elisa_learn_mixture_tree_count(tree) == 2 && elisa_learn_mixture_tree_count(inner) == 1);
    REQUIRE(elisa_learn_mixture_tree_count(0) == 0);

    /* It learns, and a file and a copy go on as it does. */
    const double before = lessons(tree, 0, 100);
    REQUIRE(elisa_learn_mixture_tree_save(tree, path) == 0 && elisa_learn_mixture_tree_load(path, &resumed, 1) == 0);
    REQUIRE(elisa_learn_mixture_tree_copy(tree, 0, &other, 1) == 0);
    const double after = lessons(tree, 100, 1500);
    REQUIRE(after < before && after == lessons(resumed, 100, 1500) && after == lessons(other, 100, 1500));
    REQUIRE(same(tree, resumed, path) && same(tree, other, path));
    REQUIRE(elisa_learn_mixture_tree_close(resumed) == 0);

    /* The mixture within is a list of its own, which learns without the rest. */
    List list = whole(tree);
    uint64_t found[2] = {0, 0};
    REQUIRE(elisa_learn_mixture_tree_within(tree, 0, 1, found, 2) == 0 && found[0] == 1 && found[1] == 1);
    REQUIRE(elisa_learn_mixture_tree_within(tree, 0, 0, found, 2) == SHAPE && elisa_learn_mixture_tree_within(tree, 0, 2, found, 2) == SHAPE);
    lesson(list.members + found[0], found[1], 3, 0);
    REQUIRE(!same(tree, other, path) && elisa_learn_mixture_tree_close(other) == 0);

    /* An expert and the router come out and go back in. */
    REQUIRE(elisa_learn_mixture_tree_copy(tree, 0, &other, 1) == 0);
    for (uint64_t place = 0; place <= 2; place += 2) {
        REQUIRE(elisa_learn_mixture_tree_network(tree, 0, place, &own, 1) == 0);
        REQUIRE(elisa_learn_mixture_tree_replace(tree, 0, place, own, 0) == 0 && elisa_learn_network_disown(own) == 0);
    }
    REQUIRE(lessons(tree, 0, 20) == lessons(other, 0, 20) && same(tree, other, path));
    REQUIRE(elisa_learn_mixture_tree_network(tree, 0, 1, &own, 1) == SHAPE && elisa_learn_mixture_tree_network(tree, 0, 3, &own, 1) == SHAPE);
    REQUIRE(elisa_learn_mixture_tree_network(tree, 2, 0, &own, 1) == SHAPE);

    /* More experts, fewer, others, and more rows. */
    REQUIRE(elisa_learn_mixture_tree_split(tree, 1, 0, 0.1, 3) == 0 && elisa_learn_mixture_tree_split(tree, 0, 1, 0.1, 3) == SHAPE);
    REQUIRE(whole(tree).members[1].state[1] == 3 && whole(tree).members[0].state[1] == 2);
    REQUIRE(elisa_learn_mixture_tree_remove(tree, 1, 2) == 0 && elisa_learn_mixture_tree_remove(tree, 1, 2) == SHAPE);
    REQUIRE(elisa_learn_mixture_tree_replace(tree, 0, 0, 0, inner) == 0 && elisa_learn_mixture_tree_count(tree) == 3);
    REQUIRE(elisa_learn_mixture_tree_replace(tree, 0, 0, 0, tree) == SHAPE && elisa_learn_mixture_tree_replace(tree, 0, 0, 0, 0) == SHAPE);
    REQUIRE(elisa_learn_mixture_tree_room(tree, 1, 4 * ROWS, 2) == 0 && isfinite(lessons(tree, 0, 20)));

    /* It goes over to Adam where it kept fewer moments, but not while a call is wrong. */
    REQUIRE(elisa_learn_mixture_tree_remember(tree, 0, 3) == SHAPE && elisa_learn_mixture_tree_remember(tree, 9, 2) == SHAPE);
    for (uint64_t inside = 0; inside < elisa_learn_mixture_tree_count(tree); inside++)
        REQUIRE(elisa_learn_mixture_tree_remember(tree, inside, 2) == 0 && whole(tree).members[inside].router.counts[4] == 2);
    REQUIRE(isfinite(lessons(tree, 0, 20)));

    /* A mixture whose networks are in files of their own is one value again. */
    in_parts(path);

    /* Gradients that wait keep the experts as they are, and out of a file. */
    list = whole(tree);
    lesson(list.members, list.count, 1, 1);
    REQUIRE(elisa_learn_mixture_tree_remove(tree, 0, 0) == WAITING && elisa_learn_mixture_tree_save(tree, path) == FORMAT);
    REQUIRE(elisa_learn_mixture_tree_lend(tree, list.members, 1) == SHAPE && elisa_learn_mixture_tree_lend(0, list.members, 1) == SHAPE);
    REQUIRE(elisa_learn_mixture_tree_close(tree) == 0 && elisa_learn_mixture_tree_close(other) == 0);
    REQUIRE(elisa_learn_mixture_tree_close(inner) == 0 && elisa_learn_mixture_tree_close(0) == 0);
    puts("mixture trees: ok");
    return 0;
}
