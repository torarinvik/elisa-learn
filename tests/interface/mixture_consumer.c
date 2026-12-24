/* Teaches a router and four experts a function in pieces, stops and resumes, and lets experts compete and grow in
   number, through the generated headers alone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elisa_learn.h"
#include "elisa_learn_mixtures.h"
#include "elisa_learn_networks.h"

enum { ROWS = 32, INPUTS = 2, OUTPUTS = 1, EXPERTS = 4, KEPT = 2, HIDDEN = 8, LESSONS = 1500, USAGE = 9, CHOSEN = 7 };
/* What the library advises to do with an expert. */
enum { TAKE_OUT = 2, COPY = 3, SEED = 9 };
enum { SHAPE = 1, CANCELLED = 5, FORMAT = 7, SETTING = 11, UNANSWERED = 30, ASLEEP = 50 };

#define REQUIRE(condition)                                            \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

typedef struct {
    uint64_t *router, *experts, lengths[3];
    float *router_cells, *expert_cells, *cells;
    double *state;
    uint32_t *choices;
    size_t router_length, expert_length, router_size, expert_size;
} Mixture;

/* The seven arrays of a mixture, as the library's functions take them. */
#define WHOLE(m)                                                                                                         \
    (m).router, (m).router_length, (m).router_cells, (m).router_size, (m).experts, (m).expert_length, (m).expert_cells,  \
        (m).expert_size, (m).state, (m).lengths[0], (m).choices, (m).lengths[1], (m).cells, (m).lengths[2]

/* An even draw from -1 up to 1. */
static float noise(uint32_t *state) {
    *state = *state * 1664525u + 1013904223u;
    return (float)(*state / 2147483648.0 - 1.0);
}

static Mixture described(uint64_t experts, uint64_t kept) {
    const uint64_t scoring[] = {INPUTS, experts}, answering[] = {INPUTS, HIDDEN, OUTPUTS}, kinds[] = {1, 0}, extras[] = {0, 0};
    Mixture m = {.router_length = elisa_learn_network_counts(1), .expert_length = elisa_learn_network_counts(2)};
    m.router = calloc(m.router_length, sizeof *m.router);
    m.experts = calloc(m.expert_length, sizeof *m.experts);
    REQUIRE(elisa_learn_network_describe(m.router, m.router_length, ROWS, scoring, 2, &kinds[1], 1, extras, 1, 2) == 0);
    REQUIRE(elisa_learn_network_describe(m.experts, m.expert_length, 1, answering, 3, kinds, 2, extras, 2, 2) == 0);
    m.router_size = elisa_learn_network_cells(m.router, m.router_length);
    m.expert_size = experts * elisa_learn_network_cells(m.experts, m.expert_length);
    m.router_cells = calloc(m.router_size, sizeof *m.router_cells);
    m.expert_cells = calloc(m.expert_size, sizeof *m.expert_cells);
    REQUIRE(elisa_learn_mixture_sizes(m.router, m.router_length, m.experts, m.expert_length, kept, m.lengths, 3) == 0);
    m.state = calloc(m.lengths[0], sizeof *m.state);
    m.choices = calloc(m.lengths[1], sizeof *m.choices);
    m.cells = calloc(m.lengths[2], sizeof *m.cells);
    return m;
}

static void released(Mixture *m) {
    free(m->router);
    free(m->experts);
    free(m->router_cells);
    free(m->expert_cells);
    free(m->state);
    free(m->choices);
    free(m->cells);
}

/* Experts that differ in depth and width: the last one is a single linear layer. */
static Mixture varied(uint64_t kept) {
    const uint64_t scoring[] = {INPUTS, 3}, wide[] = {INPUTS, 12, OUTPUTS}, deep[] = {INPUTS, 6, 6, OUTPUTS},
                   kinds[] = {1, 1, 0}, extras[] = {0, 0, 0};
    const size_t sets[] = {elisa_learn_network_counts(2), elisa_learn_network_counts(3), elisa_learn_network_counts(1)};
    Mixture m = {.router_length = elisa_learn_network_counts(1), .expert_length = sets[0] + sets[1] + sets[2]};
    m.router = calloc(m.router_length, sizeof *m.router);
    m.experts = calloc(m.expert_length, sizeof *m.experts);
    uint64_t *second = m.experts + sets[0], *third = second + sets[1];
    REQUIRE(elisa_learn_network_describe(m.router, m.router_length, ROWS, scoring, 2, &kinds[2], 1, extras, 1, 2) == 0);
    REQUIRE(elisa_learn_network_describe(m.experts, sets[0], 1, wide, 3, &kinds[1], 2, extras, 2, 2) == 0);
    REQUIRE(elisa_learn_network_describe(second, sets[1], 1, deep, 4, kinds, 3, extras, 3, 2) == 0);
    const uint64_t straight[] = {INPUTS, OUTPUTS};
    REQUIRE(elisa_learn_network_describe(third, sets[2], 1, straight, 2, &kinds[2], 1, extras, 1, 2) == 0);
    const size_t sizes[] = {elisa_learn_network_cells(m.experts, sets[0]), elisa_learn_network_cells(second, sets[1]),
                            elisa_learn_network_cells(third, sets[2])};
    m.router_size = elisa_learn_network_cells(m.router, m.router_length);
    m.expert_size = sizes[0] + sizes[1] + sizes[2];
    m.router_cells = calloc(m.router_size, sizeof *m.router_cells);
    m.expert_cells = calloc(m.expert_size, sizeof *m.expert_cells);
    REQUIRE(elisa_learn_network_begin(m.router, m.router_length, m.router_cells, m.router_size, 1) == 0);
    REQUIRE(elisa_learn_network_begin(m.experts, sets[0], m.expert_cells, sizes[0], 2) == 0);
    REQUIRE(elisa_learn_network_begin(second, sets[1], m.expert_cells + sizes[0], sizes[1], 3) == 0);
    REQUIRE(elisa_learn_network_begin(third, sets[2], m.expert_cells + sizes[0] + sizes[1], sizes[2], 4) == 0);
    REQUIRE(elisa_learn_mixture_sizes(m.router, m.router_length, m.experts, m.expert_length - 1, kept, m.lengths, 3) == SHAPE);
    REQUIRE(elisa_learn_mixture_sizes(m.router, m.router_length, m.experts, sets[0] + sets[1], kept, m.lengths, 3) == SHAPE);
    REQUIRE(elisa_learn_mixture_sizes(m.router, m.router_length, m.experts, m.expert_length, kept, m.lengths, 3) == 0);
    m.state = calloc(m.lengths[0], sizeof *m.state);
    m.choices = calloc(m.lengths[1], sizeof *m.choices);
    m.cells = calloc(m.lengths[2], sizeof *m.cells);
    return m;
}

/* Take lessons FIRST up to LAST, and answer the last one's mean squared error. */
static double taught(Mixture *m, int first, int last) {
    ElisaLearnMixtureStep step = {.eta = 0.01, .momentum = 0.9, .second_decay = 0.999, .epsilon = 1e-8, .adam = 1};
    double loss = 0;
    for (int lesson = first; lesson < last; lesson++) {
        float inputs[ROWS * INPUTS], answers[ROWS], signals[ROWS], rewards[ROWS];
        uint32_t random = 100 + lesson;
        for (int place = 0; place < ROWS * INPUTS; place++) inputs[place] = noise(&random);
        REQUIRE(elisa_learn_mixture_answer(WHOLE(*m), 1, inputs, ROWS * INPUTS, 1, answers, ROWS) == 0);
        loss = 0;
        for (int row = 0; row < ROWS; row++) {
            float x = inputs[row * INPUTS], y = inputs[row * INPUTS + 1], wanted = x > 0 ? 2 * y : 1 - y;
            signals[row] = wanted - answers[row];
            rewards[row] = -signals[row] * signals[row];
            loss -= rewards[row] / ROWS;
        }
        REQUIRE(elisa_learn_mixture_learn(WHOLE(*m), &step, signals, ROWS, rewards, ROWS) == 0);
    }
    return loss;
}

/* Start with one expert, and do what the library advises. Answers how many there are in the end, and the mean error of
   the last lessons. */
static uint64_t grown(double *error) {
    ElisaLearnMixtureStep step = {.eta = 0.01, .momentum = 0.9, .second_decay = 0.999, .epsilon = 1e-8, .adam = 1};
    ElisaLearnSpecialistRule aim = {.good = 1e-3, .gain = 0.05, .idle = 0.005, .most = 3, .settle = 200, .least = 1};
    double loss;
    ElisaLearnMixtureRule rule = {.seed = 3};
    uint64_t experts = 1, length = elisa_learn_specialists_cells(aim.most);
    double *specialists = calloc(length, sizeof *specialists);
    Mixture m = described(experts, 1);
    REQUIRE(elisa_learn_network_begin(m.router, m.router_length, m.router_cells, m.router_size, 1) == 0);
    REQUIRE(elisa_learn_network_begin(m.experts, m.expert_length, m.expert_cells, m.expert_size, 2) == 0);
    REQUIRE(elisa_learn_mixture_begin(WHOLE(m), 1, &rule, NULL, 0) == 0);
    REQUIRE(elisa_learn_specialists_begin(specialists, length - 1, aim.most, &aim) == SHAPE);
    REQUIRE(elisa_learn_specialists_begin(specialists, length, experts, &aim) == 0);
    for (int lesson = 0; lesson < 4 * LESSONS; lesson++) {
        float inputs[ROWS * INPUTS], targets[ROWS];
        uint32_t random = 100 + lesson, advice[2], members[4];
        for (int place = 0; place < ROWS * INPUTS; place++) inputs[place] = noise(&random);
        for (int row = 0; row < ROWS; row++)
            targets[row] = inputs[row * INPUTS] > 0 ? 2 * inputs[row * INPUTS + 1] : 1 - inputs[row * INPUTS + 1];
        REQUIRE(elisa_learn_mixture_compete(WHOLE(m), &step, specialists, length, inputs, ROWS * INPUTS, targets, ROWS - 1,
                                            &loss, 1, advice, 2) == SHAPE);
        REQUIRE(elisa_learn_mixture_compete(WHOLE(m), &step, specialists, length, inputs, ROWS * INPUTS, targets, ROWS,
                                            &loss, 1, advice, 2) == 0);
        if (lesson >= 3 * LESSONS) *error += loss / LESSONS;
        if (advice[0] == TAKE_OUT || advice[0] == COPY) {
            uint64_t kept = 0;
            for (uint32_t expert = 0; expert < experts; expert++)
                if (advice[0] == COPY || expert != advice[1]) members[kept++] = expert;
            if (advice[0] == COPY) members[kept++] = advice[1];
            Mixture other = described(kept, 1);
            REQUIRE(elisa_learn_mixture_regroup(WHOLE(m), WHOLE(other), 1, members, kept - 1, 0.3, 0) == SHAPE);
            REQUIRE(elisa_learn_mixture_regroup(WHOLE(m), WHOLE(other), 1, members, kept, NAN, 0) == SETTING);
            REQUIRE(elisa_learn_mixture_regroup(WHOLE(m), WHOLE(other), 1, members, kept, 0.3,
                                                elisa_learn_specialists_draw(specialists, length, SEED)) == 0);
            released(&m);
            m = other;
            experts = kept;
        }
        if (advice[0] != 0) REQUIRE(elisa_learn_specialists_restart(specialists, length, experts) == 0);
    }
    /* Another seed draws other copies, and there is none for less than one expert needs. */
    REQUIRE(elisa_learn_specialists_draw(specialists, length, 0) != elisa_learn_specialists_draw(specialists, length, SEED));
    REQUIRE(elisa_learn_specialists_draw(specialists, 1, SEED) == 0);
    released(&m);
    free(specialists);
    return experts;
}

/* Many examples in one call: the losses fall, and what is refused or cancelled teaches nothing. */
static void practised(void) {
    enum { EXAMPLES = 100, ROUNDS = 60 };
    static float inputs[EXAMPLES * INPUTS], targets[EXAMPLES];
    double losses[ROUNDS];
    uint64_t completed = 0;
    uint32_t random = 7, cancelled = 0;
    ElisaLearnMixtureRule rule = {.price = 0.01, .entropy = 0.01, .seed = 3};
    ElisaLearnMixtureStep step = {.eta = 0.01, .momentum = 0.9, .second_decay = 0.999, .epsilon = 1e-8, .adam = 1};
    ElisaLearnMixturePractice practice = {.weight = 1, .seed = 5, .shuffled = 1, .exploring = 1};
    for (int place = 0; place < EXAMPLES * INPUTS; place++) inputs[place] = noise(&random);
    for (int row = 0; row < EXAMPLES; row++)
        targets[row] = inputs[row * INPUTS] > 0 ? 2 * inputs[row * INPUTS + 1] : 1 - inputs[row * INPUTS + 1];
    Mixture m = described(EXPERTS, KEPT);
    REQUIRE(elisa_learn_network_begin(m.router, m.router_length, m.router_cells, m.router_size, 1) == 0);
    REQUIRE(elisa_learn_network_begin(m.experts, m.expert_length, m.expert_cells, m.expert_size, 2) == 0);
    REQUIRE(elisa_learn_mixture_begin(WHOLE(m), KEPT, &rule, NULL, 0) == 0);
#define PRACTISE(examples)                                                                                             \
    elisa_learn_mixture_practise(WHOLE(m), &step, &practice, NULL, 0, inputs, EXAMPLES * INPUTS, targets, examples,    \
                                 losses, ROUNDS, &completed, 1, &cancelled)
    REQUIRE(PRACTISE(EXAMPLES - 1) == SHAPE);
    practice.aim = 5;
    REQUIRE(PRACTISE(EXAMPLES) == SETTING);
    practice.aim = 0;
    cancelled = 1;
    REQUIRE(PRACTISE(EXAMPLES) == CANCELLED && m.router[3] == 0);
    cancelled = 0;
    REQUIRE(PRACTISE(EXAMPLES) == 0 && completed == ROUNDS && losses[ROUNDS - 1] < losses[0] / 3);
    practice.patience = 1;
    practice.margin = 1e9;
    REQUIRE(PRACTISE(EXAMPLES) == 0 && completed == 2);
#undef PRACTISE
    released(&m);
}

/* The same with many examples in one call, which returns whenever the experts should change. */
static double contended(uint64_t *experts) {
    enum { EXAMPLES = 40 * ROWS, ROUNDS = 150 };
    static float inputs[EXAMPLES * INPUTS], targets[EXAMPLES];
    static uint32_t order[EXAMPLES];
    static double losses[ROUNDS];
    uint64_t next[2] = {0, 0}, length = elisa_learn_specialists_cells(3);
    uint32_t random = 11, advice[2] = {0, 0}, members[4], cancelled = 1;
    ElisaLearnMixtureStep step = {.eta = 0.01, .momentum = 0.9, .second_decay = 0.999, .epsilon = 1e-8, .adam = 1};
    ElisaLearnSpecialistRule aim = {.good = 1e-3, .gain = 0.05, .idle = 0.005, .most = 3, .settle = 200, .least = 1};
    ElisaLearnMixtureContest contest = {.seed = 2, .shuffled = 1};
    ElisaLearnMixtureRule rule = {.seed = 3};
    double *specialists = calloc(length, sizeof *specialists);
    for (int place = 0; place < EXAMPLES * INPUTS; place++) inputs[place] = noise(&random);
    for (int row = 0; row < EXAMPLES; row++)
        targets[row] = inputs[row * INPUTS] > 0 ? 2 * inputs[row * INPUTS + 1] : 1 - inputs[row * INPUTS + 1];
    *experts = 1;
    Mixture m = described(1, 1);
    REQUIRE(elisa_learn_network_begin(m.router, m.router_length, m.router_cells, m.router_size, 1) == 0);
    REQUIRE(elisa_learn_network_begin(m.experts, m.expert_length, m.expert_cells, m.expert_size, 2) == 0);
    REQUIRE(elisa_learn_mixture_begin(WHOLE(m), 1, &rule, NULL, 0) == 0);
    REQUIRE(elisa_learn_specialists_begin(specialists, length, 1, &aim) == 0);
#define CONTEND(examples)                                                                                               \
    elisa_learn_mixture_contend(WHOLE(m), &step, &contest, specialists, length, inputs, EXAMPLES * INPUTS, targets,     \
                                examples, order, EXAMPLES, next, 2, losses, ROUNDS, advice, 2, &cancelled)
    REQUIRE(CONTEND(EXAMPLES - 1) == SHAPE);
    REQUIRE(CONTEND(EXAMPLES) == CANCELLED && next[0] == 0 && next[1] == 0);
    cancelled = 0;
    while (next[0] < ROUNDS) {
        REQUIRE(CONTEND(EXAMPLES) == 0 && (advice[0] != 0 || next[0] == ROUNDS));
        if (advice[0] == TAKE_OUT || advice[0] == COPY) {
            uint64_t kept = 0;
            for (uint32_t expert = 0; expert < *experts; expert++)
                if (advice[0] == COPY || expert != advice[1]) members[kept++] = expert;
            if (advice[0] == COPY) members[kept++] = advice[1];
            Mixture other = described(kept, 1);
            REQUIRE(elisa_learn_mixture_regroup(WHOLE(m), WHOLE(other), 1, members, kept, 0.3,
                                                elisa_learn_specialists_draw(specialists, length, SEED)) == 0);
            released(&m);
            m = other;
            *experts = kept;
        }
        if (advice[0] != 0) REQUIRE(elisa_learn_specialists_restart(specialists, length, *experts) == 0);
    }
#undef CONTEND
    released(&m);
    free(specialists);
    return losses[ROUNDS - 1];
}

int main(int count, char **values) {
    REQUIRE(count == 2 && elisa_learn_abi_version() == 1 && strstr(elisa_learn_status_text(ASLEEP), "awake") != NULL);
    ElisaLearnMixtureRule rule = {.price = 0.01, .entropy = 0.01, .seed = 3};
    Mixture m = described(EXPERTS, KEPT), resumed = described(EXPERTS, KEPT);
    REQUIRE(elisa_learn_network_begin(m.router, m.router_length, m.router_cells, m.router_size, 1) == 0);
    REQUIRE(elisa_learn_network_begin(m.experts, m.expert_length, m.expert_cells, m.expert_size, 2) == 0);
    REQUIRE(elisa_learn_mixture_begin(WHOLE(m), KEPT, &rule, NULL, 0) == 0);
    double before = taught(&m, 0, 1);
    taught(&m, 1, LESSONS / 2);

    /* A mixture that stopped in the middle goes on as if it had not. */
    REQUIRE(elisa_learn_mixture_save(WHOLE(m), values[1]) == 0);
    memcpy(resumed.router, m.router, m.router_length * sizeof *m.router);
    memcpy(resumed.experts, m.experts, m.expert_length * sizeof *m.experts);
    memcpy(resumed.router_cells, m.router_cells, m.router_size * sizeof *m.router_cells);
    memcpy(resumed.expert_cells, m.expert_cells, m.expert_size * sizeof *m.expert_cells);
    REQUIRE(elisa_learn_mixture_load(WHOLE(resumed), values[1]) == 0);
    double after = taught(&m, LESSONS / 2, LESSONS);
    REQUIRE(after == taught(&resumed, LESSONS / 2, LESSONS) && after < before / 20);
    REQUIRE(memcmp(m.expert_cells, resumed.expert_cells, m.expert_size * sizeof *m.expert_cells) == 0);
    REQUIRE(memcmp(m.state, resumed.state, m.lengths[0] * sizeof *m.state) == 0);

    double answered = 0;
    for (int expert = 0; expert < EXPERTS; expert++) answered += m.state[USAGE + expert];
    REQUIRE(answered == (double)LESSONS * ROWS * KEPT);

    /* Sleeping experts are not chosen, and as many as answer a row stay awake. */
    float inputs[ROWS * INPUTS] = {0}, answers[ROWS], signals[ROWS] = {0};
    REQUIRE(elisa_learn_mixture_wake(WHOLE(m), 0, 0) == 0 && elisa_learn_mixture_wake(WHOLE(m), 2, 0) == 0);
    REQUIRE(elisa_learn_mixture_wake(WHOLE(m), 1, 0) == ASLEEP && elisa_learn_mixture_wake(WHOLE(m), EXPERTS, 1) == SHAPE);
    REQUIRE(elisa_learn_mixture_answer(WHOLE(m), 1, inputs, ROWS * INPUTS, 0, answers, ROWS) == 0);
    for (int place = 0; place < ROWS * KEPT; place++) REQUIRE(m.choices[CHOSEN * EXPERTS + 1 + place] % 2 == 1);

    /* Refused lessons move no weight. */
    ElisaLearnMixtureStep step = {.eta = NAN, .momentum = 0.9, .second_decay = 0.999, .epsilon = 1e-8, .adam = 1};
    REQUIRE(elisa_learn_mixture_learn(WHOLE(m), &step, signals, ROWS, NULL, 0) == SETTING);
    step.eta = 0.01;
    REQUIRE(elisa_learn_mixture_learn(WHOLE(m), &step, signals, ROWS - 1, NULL, 0) == SHAPE);
    REQUIRE(memcmp(m.expert_cells, resumed.expert_cells, m.expert_size * sizeof *m.expert_cells) == 0);
    REQUIRE(elisa_learn_mixture_learn(WHOLE(m), &step, signals, ROWS, NULL, 0) == 0);
    REQUIRE(elisa_learn_mixture_learn(WHOLE(m), &step, signals, ROWS, NULL, 0) == UNANSWERED);
    REQUIRE(elisa_learn_mixture_begin(WHOLE(m), EXPERTS + 1, &rule, NULL, 0) == SHAPE);
    REQUIRE(elisa_learn_network_save(m.router, m.router_length, m.router_cells, m.router_size, values[1]) == 0);
    REQUIRE(elisa_learn_mixture_load(WHOLE(resumed), values[1]) == FORMAT);
    released(&m);
    released(&resumed);

    Mixture mixed = varied(2);
    REQUIRE(elisa_learn_mixture_begin(WHOLE(mixed), 2, &rule, NULL, 0) == 0);
    before = taught(&mixed, 0, 1);
    REQUIRE(taught(&mixed, 1, LESSONS) < before / 20);
    released(&mixed);

    practised();
    double error = 0;
    REQUIRE(grown(&error) > 1 && error < 0.08);
    uint64_t experts;
    REQUIRE(contended(&experts) < 0.08 && experts > 1);
    return 0;
}
