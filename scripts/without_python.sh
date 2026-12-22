#!/bin/sh
# Runs a command while Python can neither start nor load, and ends with the command's status:
#
#   scripts/without_python.sh COMMAND ARGUMENTS...
#   scripts/without_python.sh --self-test      # checks that starting and loading Python really fail
#
# macOS: a sandbox refuses to run Python, and kills a process that reads Python's library or packages. Linux: in a
# mount namespace of the command's own, every Python program, library and package folder on the root file system is
# covered by an empty one without permissions; this needs `sudo`. A program that tries Python, fails and carries on
# without it passes, unless macOS killed it. Both ways know Python by its usual file names: a copy under another
# name, or one built into a program, goes unnoticed.
set -eu
script=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")

fail() { echo "without_python: $1" >&2; exit 1; }

self_test() {
    python=$(command -v "${PYTHON:-python3}") || fail "the self-test needs a Python to withhold"
    library=$("$python" -c 'import os, sysconfig as s
print(next((p for f in (s.get_config_var("PYTHONFRAMEWORKPREFIX"), s.get_config_var("LIBDIR"))
            for n in (s.get_config_var("INSTSONAME"), s.get_config_var("LDLIBRARY"))
            if f and n and ".a" not in n and os.path.isfile(p := os.path.join(f, n))), ""))')
    [ -n "$library" ] || fail "$python has no shared library to withhold; set PYTHON to one that has"
    folder=$(mktemp -d)
    trap 'rm -rf "$folder"' EXIT
    ${CC:-cc} -Wall -Wextra -Werror -o "$folder/probe" "$(dirname "$script")/python_probe.c"
    # A probe that fails without the gate would prove nothing about it.
    "$folder/probe" start "$python" || fail "$python does not start even outside the gate"
    "$folder/probe" load "$library" || fail "$library does not load even outside the gate"
    "$script" "$folder/probe" nothing || fail "a program that leaves Python alone does not run"
    for attempt in "start $python" "load $library"; do
        if ("$script" "$folder/probe" "${attempt%% *}" "${attempt#* }"; exit $?) 2> /dev/null; then
            fail "did not stop: $attempt"
        fi
    done
    echo "without_python: stops a program that starts $python and one that loads $library"
}

# Runs as root in a mount namespace of its own: covers Python, then becomes the caller again, with its environment.
cover_and_run() {
    user=$1 group=$2 environment=$3
    shift 3
    covers=$(mktemp -d)
    trap 'rm -rf "$covers"' EXIT
    mkdir "$covers/folder"
    touch "$covers/file"
    chmod 000 "$covers/folder" "$covers/file"
    find / -xdev \
        -type d \( -name site-packages -o -name dist-packages -o -path '*/lib/python[0-9]*' \) -print -prune -o \
        -type f \( -name python -o -name 'python[0-9]' -o -name 'python[0-9].[0-9]*' -o -name 'libpython*.so*' \) \
        ! -name '*-config' -print > "$covers/list" 2> /dev/null || true
    [ -s "$covers/list" ] || echo "without_python: found no Python to cover" >&2
    while IFS= read -r found; do
        if [ -d "$found" ]; then cover=$covers/folder; else cover=$covers/file; fi
        mount --bind "$cover" "$found" || fail "cannot cover $found"
    done < "$covers/list"
    status=0
    # shellcheck disable=SC2016
    setpriv --reuid "$user" --regid "$group" --init-groups --no-new-privs \
        sh -c '. "$0"; rm -f "$0"; exec "$@"' "$environment" "$@" || status=$?
    exit "$status"
}

case ${1:-} in
    '') fail "name a command to run" ;;
    --self-test) self_test; exit ;;
    --covered) shift; cover_and_run "$@" ;;
esac

case $(uname -s) in
    Darwin)
        exec sandbox-exec -p '(version 1)
            (allow default)
            (deny process-exec*
                (regex #"/[Pp]ython[0-9.]*t?$") (regex #"/Python3?\.framework/"))
            (deny file-read-data file-map-executable (with send-signal SIGKILL)
                (regex #"/libpython[^/]*$") (regex #"/Python3?\.framework/")
                (regex #"/(site|dist)-packages/") (regex #"/lib/python[0-9.]+t?/"))' "$@" ;;
    Linux)
        # `sudo` clears the environment, so the command reads it back from a file.
        environment=$(mktemp)
        export -p > "$environment"
        exec sudo unshare --mount --propagation private \
            sh "$script" --covered "$(id -u)" "$(id -g)" "$environment" "$@" ;;
    *) fail "knows no way to withhold Python on $(uname -s)" ;;
esac
