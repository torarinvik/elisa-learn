/* Breaks the rule that `without_python.sh` enforces, so that its self-test can see the rule hold:
   `start PROGRAM` runs a Python, `load LIBRARY` loads one, and `nothing` leaves Python alone. */
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

int main(int count, char **arguments) {
    if (count == 2 && strcmp(arguments[1], "nothing") == 0) return 0;
    if (count == 3 && strcmp(arguments[1], "load") == 0) {
        if (dlopen(arguments[2], RTLD_NOW | RTLD_GLOBAL) != NULL) return 0;
        fprintf(stderr, "%s\n", dlerror());
        return 1;
    }
    if (count == 3 && strcmp(arguments[1], "start") == 0) {
        int status = 1;
        pid_t child = fork();
        if (child == 0) {
            execl(arguments[2], arguments[2], "-c", "pass", (char *)NULL);
            _exit(127);
        }
        return child < 0 || waitpid(child, &status, 0) != child || status != 0;
    }
    fprintf(stderr, "usage: %s nothing | start PROGRAM | load LIBRARY\n", arguments[0]);
    return 2;
}
