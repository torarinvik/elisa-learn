/* Prepares and draws samples through the generated header alone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

enum { WORDS = 625, COUNT = 1000 };

int main(void) {
    /* Two features: one that varies, whose sum needs more than a double on the way, and one that does not. */
    const double samples[8] = {1e16, 5, 1, 5, -1e16, 5, 1, 5};
    double means[2], deviations[2], lowest[2], spans[2], scaled[8];
    REQUIRE(elisa_learn_samples_moments(samples, 8, 2, means, 2, deviations, 2) == 0);
    REQUIRE(means[0] == 0.5 && means[1] == 5 && deviations[1] == 1);
    memcpy(scaled, samples, sizeof scaled);
    REQUIRE(elisa_learn_samples_scale(scaled, 8, means, 2, deviations, 2) == 0 && scaled[1] == 0);
    REQUIRE(elisa_learn_samples_unscale(scaled, 8, means, 2, deviations, 2) == 0 && scaled[0] == 1e16 && scaled[1] == 5);
    REQUIRE(elisa_learn_samples_ranges(samples, 8, lowest, 2, spans, 2) == 0 && lowest[0] == -1e16 && spans[0] == 2e16);
    REQUIRE(spans[1] == 0 && elisa_learn_samples_moments(samples, 7, 2, means, 2, deviations, 2) == 1);

    /* Three samples in batches of two for two steps, and three sequences of two steps side by side. */
    const float rows[6] = {1, 2, 3, 4, 5, 6};
    const float held[16] = {1, 2, 3, 4, 1, 2, 3, 4, 5, 6, 1, 2, 5, 6, 1, 2}, beside[8] = {1, 3, 2, 4, 5, 1, 6, 2};
    float frames[16];
    REQUIRE(elisa_learn_samples_present(rows, 6, 2, 2, 2, frames, 16) == 0 && memcmp(frames, held, sizeof held) == 0);
    REQUIRE(elisa_learn_samples_side_by_side(rows, 6, 2, 1, 2, frames, 8) == 0 && memcmp(frames, beside, sizeof beside) == 0);
    REQUIRE(elisa_learn_samples_present(rows, 6, 2, 2, 2, frames, 15) == 1);
    REQUIRE(elisa_learn_samples_averages(samples, 8, means, 2) == 0 && means[0] == 0.5);

    /* A column that varies by 2e16 and one that does not, and the last of every two frames of two numbers. */
    double last[4];
    REQUIRE(elisa_learn_samples_between(samples, 8, -1, 1, lowest, 2, spans, 2) == 0 && spans[0] == 1e16 && spans[1] == 1);
    REQUIRE(elisa_learn_samples_between(samples, 8, 1, 1, lowest, 2, spans, 2) == 1);
    REQUIRE(elisa_learn_samples_final(samples, 8, 2, 2, last, 4) == 0);
    REQUIRE(memcmp(last, samples + 2, 2 * sizeof *last) == 0 && memcmp(last + 2, samples + 6, 2 * sizeof *last) == 0);
    REQUIRE(elisa_learn_samples_final(samples, 8, 2, 3, last, 4) == 1 && elisa_learn_samples_final(samples, 8, 2, 0, last, 4) == 1);

    /* Five places in three parts, and no part without a place. */
    uint64_t starts[4], parts[4] = {0, 1, 3, 5};
    REQUIRE(elisa_learn_samples_part_starts(5, starts, 4) == 0 && memcmp(starts, parts, sizeof parts) == 0);
    REQUIRE(elisa_learn_samples_part_starts(2, starts, 4) == 1 && elisa_learn_samples_part_starts(5, starts, 2) == 1);

    /* Draws from the generator that init_genrand(5489) of the Mersenne Twister's authors starts. */
    static uint32_t state[WORDS] = {5489};
    static uint64_t order[COUNT], groups[COUNT];
    static float weights[COUNT], again[COUNT];
    static double points[2 * COUNT];
    int seen[COUNT] = {0}, first = 0;
    for (uint32_t word = 1; word < 624; word++) state[word] = 1812433253u * (state[word - 1] ^ (state[word - 1] >> 30)) + word;
    state[624] = 624;
    REQUIRE(elisa_learn_draw_uniforms(state, WORDS, 0.5, weights, COUNT) == 0);
    /* The first two words are 3499211612 and 581869302. */
    REQUIRE(weights[0] == (float)(-0.5 + ((3499211612u >> 5) * 67108864.0 + (581869302u >> 6)) / 9007199254740992.0));
    REQUIRE(elisa_learn_draw_uniforms(state, WORDS, 0.5, again, COUNT) == 0 && memcmp(weights, again, sizeof again) == 0);
    REQUIRE(elisa_learn_draw_normals(state, WORDS, 0.5, weights, COUNT) == 0);
    double square = 0;
    for (int place = 0; place < COUNT; place++) square += weights[place] * weights[place];
    REQUIRE(fabs(sqrt(square / COUNT) - 0.5) < 0.05);

    REQUIRE(elisa_learn_draw_order(state, WORDS, order, COUNT) == 0);
    for (int place = 0; place < COUNT; place++) seen[order[place]]++;
    for (int place = 0; place < COUNT; place++) REQUIRE(seen[place] == 1);
    /* One sample in ten is of the second group, so a tenth of the order holds ten of them. */
    for (int place = 0; place < COUNT; place++) groups[place] = place % 10 == 0;
    REQUIRE(elisa_learn_stratify(order, COUNT, groups, COUNT, 2) == 0);
    for (int place = 0; place < COUNT / 10; place++) first += (int)groups[order[place]];
    REQUIRE(first == 10 && elisa_learn_stratify(order, COUNT, groups, COUNT, 1) == 1);

    REQUIRE(elisa_learn_draw_moons(state, WORDS, 0, points, 2 * COUNT) == 0);
    REQUIRE(fabs(hypot(points[0], points[1]) - 1) < 1e-12 && fabs(hypot(points[2] - 1, points[3] - 0.5) - 1) < 1e-12);
    REQUIRE(elisa_learn_draw_spirals(state, WORDS, 3, 1.5, 0, points, 2 * COUNT) == 0 && hypot(points[4], points[5]) <= 1);
    state[624] = 625;
    REQUIRE(elisa_learn_draw_order(state, WORDS, order, COUNT) == 1);
    return 0;
}
