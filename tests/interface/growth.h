/* How much more memory a process needs, the longer it does the same thing. */
#include <stdio.h>
#include <sys/resource.h>

enum { WARMING = 2000, LESSONS = 50000, ALLOWED = 50 };

/* The most memory that this process ever had, in bytes. */
static long long needed(void) {
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
#ifdef __APPLE__
    return usage.ru_maxrss;
#else
    return usage.ru_maxrss * 1024LL;
#endif
}

/* Whether 50,000 more lessons leave less than 50 bytes each behind. */
static int stays_small(const char *name, void (*lesson)(void *context, int number), void *context) {
    for (int number = 0; number < WARMING; number++) lesson(context, number);
    const long long before = needed();
    for (int number = 0; number < LESSONS; number++) lesson(context, number);
    const double grown = (double)(needed() - before) / LESSONS;
    if (grown >= ALLOWED) fprintf(stderr, "%s: %.1f bytes a lesson\n", name, grown);
    return grown < ALLOWED;
}
