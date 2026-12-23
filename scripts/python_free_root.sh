#!/bin/bash
# Runs a command on Debian or Ubuntu in a root folder of its own that holds no Python:
#
#   scripts/python_free_root.sh COMPILER FOLDER... -- COMMAND ARGUMENTS...
#
# The root holds the packages named below and those that every Debian system has, with all they depend on. COMPILER is
# the folder into which `install_stage1.sh` put the Elisa compiler, and each FOLDER a Git checkout, or a folder outside
# any to build in. All keep their usual paths. The command runs in the first FOLDER.
#
# With a compiler the root shows what building needs: it holds the tracked files of the checkouts, nothing built, a C
# compiler and LLVM. ELISAC, ELISA_STAGE1 and ELISA_RUNTIME_OBJ are set, and so is ELISA_ALLOW_STALE_STAGE1, because the compiler's
# command starts Python to check that it is up to date. Every program and library that the command built is then
# listed with what it needs. With `none` for COMPILER the root shows what running needs: it holds no compiler, and
# the folders with everything that was built in them.
#
# The script fails where the command does, or where a file needs Python. `chroot` needs root. /proc is mounted in a
# mount namespace of the command's own; where a container forbids that, /proc stays empty, and the script says so.
# ROOT names a new folder to use and keep. TRACE names a file that gets every program started, every file opened and
# every attempt to find Python, for which it needs `strace`.
set -euo pipefail

RUNNING="mawk make procps"
BUILDING="gcc libc6-dev clang-23 lld-23 llvm-23 curl git libsqlite3-dev"

fail() { echo "python_free_root: $1" >&2; exit 1; }

# The packages with everything they depend on, as they are installed here.
needed_packages() {
    local -A taken=()
    local waiting=("$@") package needs
    while [ ${#waiting[@]} -gt 0 ]; do
        package=${waiting[0]}
        waiting=("${waiting[@]:1}")
        [ -z "${taken[$package]:-}" ] || continue
        # What is not installed is a virtual package, or one that another took the place of.
        needs=$(dpkg-query -W -f='${db:Status-Status}, ${Pre-Depends}, ${Depends}' "$package" 2> /dev/null) || continue
        [ "${needs%%,*}" = installed ] || continue
        taken[$package]=1
        # shellcheck disable=SC2207
        waiting+=($(tr ',' '\n' <<< "${needs#*,}" | sed -E 's/\|.*//; s/\([^)]*\)//g; s/:any//g; s/ //g'))
    done
    printf '%s\n' "${!taken[@]}" | sort
}

# Copies the files of the packages, without scripts for Python that some carry for a debugger.
packages_copied() {
    local root=$1 link package alternatives=/etc/alternatives
    shift
    for link in bin sbin lib lib64; do [ ! -L "/$link" ] || cp -P "/$link" "$root/$link"; done
    # shellcheck disable=SC2046
    needed_packages $(dpkg-query -W -f='${Package} ${Essential}\n' | sed -n 's/ yes$//p') "$@" > "$root/packages"
    for package in "$@"; do grep -qxF "$package" "$root/packages" || fail "install the package $package"; done
    ! grep -E '^(lib)?python' "$root/packages" >&2 || fail "the packages above bring Python"
    xargs dpkg-query -L < "$root/packages" | sort -u |
        grep -vE '\.py$|/python([0-9.]*)(/|$)|^/\.$|/share/(doc|man|locale)/' |
        while IFS= read -r file; do
            if [ -e "$file" ] || [ -L "$file" ]; then printf '%s\n' "$file"; fi
        done > "$root/files"
    tar -cf - --no-recursion -T "$root/files" 2> /dev/null | tar -xf - -C "$root" --keep-directory-symlink
    # The names that Debian's alternatives give to programs and libraries belong to no package.
    find /usr/bin /usr/sbin /usr/lib "$alternatives" -type l ! -name '*python*' \
        \( -lname "$alternatives/*" -o -path "$alternatives/*" \) -print0 |
        tar -cf - --null -T - 2> /dev/null | tar -xf - -C "$root" --keep-directory-symlink
    cp /etc/passwd /etc/group /etc/nsswitch.conf /etc/hosts "$root/etc/"
    cp -R /etc/ld.so.conf /etc/ld.so.conf.d "$root/etc/"
    ldconfig -r "$root" 2> /dev/null
    mkdir -p "$root/proc" "$root/dev/shm" "$root/tmp" "$root/root"
    chmod 1777 "$root/tmp" "$root/dev/shm"
    mknod -m 666 "$root/dev/null" c 1 3
    mknod -m 666 "$root/dev/zero" c 1 5
    mknod -m 666 "$root/dev/urandom" c 1 9
}

# The checkout that a folder lies in, or the folder itself where it lies in none.
whole_folder() { git -C "$1" rev-parse --show-toplevel 2> /dev/null || (cd "$1" && pwd); }

# Copies a checkout: what Git tracks, and with `built` also what was built in it and is ignored.
folder_copied() {
    local root=$1 folder=$2 built=$3
    mkdir -p "$root$folder"
    if ! git -C "$folder" rev-parse 2> /dev/null; then
        [ "$built" = no ] || cp -a "$folder/." "$root$folder/"
        return
    fi
    {
        git -C "$folder" ls-files -z
        [ "$built" = no ] || git -C "$folder" ls-files -z --others --ignored --exclude-standard
    } | tar -C "$folder" --format=posix -cf - --null -T - | tar -xf - -C "$root$folder"
}

# Fails where a Python program or library lies in the root.
no_python_in() {
    local found
    found=$(find "$1" \( -type f -o -type l \) \( -name python -o -name 'python[0-9]' -o -name 'python[0-9].[0-9]*' \
        -o -name 'libpython*' \) -print -quit)
    [ -z "$found" ] || fail "Python lies in the root: $found"
}

# Lists the programs and libraries that were built in the folders, with what each needs and whether it names Python,
# as one does that can start it. Fails where one needs Python.
built_files_checked() {
    local root=$1 folder file needs named count=0 bad=
    shift
    for folder in "$@"; do
        while IFS= read -r file; do
            readelf -h "$file" > /dev/null 2>&1 || continue
            count=$((count + 1))
            needs=$(readelf -d "$file" 2> /dev/null | sed -nE 's/.*\((NEEDED|RPATH|RUNPATH)\).*\[(.*)\]/\2/p' |
                sort -u | tr '\n' ' ')
            named=$(strings -a "$file" | grep -i python | sort -u | head -3 | tr '\n' ' ' || true)
            echo "${file#"$root"}: needs ${needs:-nothing}${named:+| names Python: $named}"
            if grep -qi python <<< "$needs" || strings -a "$file" | grep -E 'Py_Initialize|libpython' > /dev/null; then
                bad=$file
            fi
        done < <(find "$root$folder" -type f -newer "$root/files" | sort)
    done
    echo "python_free_root: looked at $count built files"
    [ -z "$bad" ] || fail "$bad needs Python"
}

[ "$(id -u)" = 0 ] || fail "chroot needs root"
command -v dpkg-query > /dev/null || fail "needs Debian or Ubuntu"
compiler=${1:?name the installed compiler, or none}
shift
settings=(PATH=/usr/bin:/bin:/usr/sbin:/sbin HOME=/root LC_ALL=C)
packages=$RUNNING
built=yes
if [ "$compiler" != none ]; then
    compiler=$(cd "$compiler" && pwd)
    [ -x "$compiler/stage1/bin/elisac-stage1" ] || fail "no installed compiler in $compiler"
    packages="$RUNNING $BUILDING"
    built=no
    settings+=(LLVM_CONFIG=/usr/lib/llvm-23/bin/llvm-config ELISA_LLVM_LIBS=-lLLVM-23 ELISA_ALLOW_STALE_STAGE1=1
        ELISAC="$compiler/elisac-stage1" ELISA_STAGE1="$compiler/elisac-stage1"
        ELISA_RUNTIME_OBJ="$compiler/elisacore_runtime.o")
fi
folders=()
while [ $# -gt 0 ] && [ "$1" != -- ]; do folders+=("$(whole_folder "$1")"); shift; done
[ ${#folders[@]} -gt 0 ] && [ $# -gt 1 ] || fail "name a folder, --, and a command"
shift

if [ -n "${ROOT:-}" ]; then mkdir "$ROOT"; root=$(cd "$ROOT" && pwd); else
    root=$(mktemp -d)
    trap 'rm -rf "${root:?}"' EXIT
fi
# shellcheck disable=SC2086
packages_copied "$root" $packages
if [ "$compiler" != none ]; then
    mkdir -p "$root$compiler"
    cp -a "$compiler/." "$root$compiler/"
fi
for folder in "${folders[@]}"; do folder_copied "$root" "$folder" "$built"; done
no_python_in "$root"
echo "python_free_root: $(wc -l < "$root/packages") packages, $(du -sh "$root" | cut -f1), no Python"

tracer=()
if [ -n "${TRACE:-}" ]; then
    tracer=(strace -f -qq -s 200 -e "trace=execve,openat,newfstatat,access,faccessat2" -e signal=none
        -o "|grep -aE '(execve|openat)\\(.* = [0-9]+\$|[Pp]ython' > '$TRACE'")
fi
# shellcheck disable=SC2016
entered=(unshare --mount --propagation private sh -c 'mount -t proc proc "$0/proc" && exec chroot "$0" "$@"')
if ! unshare --mount --propagation private true 2> /dev/null; then
    echo "python_free_root: this machine forbids mounting, so the command runs without /proc" >&2
    entered=(chroot)
fi
status=0
# shellcheck disable=SC2016
"${tracer[@]}" "${entered[@]}" "$root" /usr/bin/env -i "${settings[@]}" \
    /bin/bash -c 'cd "$0" && exec "$@"' "${folders[0]}" "$@" || status=$?
[ $status = 0 ] || fail "the command ended with status $status"
[ "$compiler" = none ] || built_files_checked "$root" "${folders[@]}"
no_python_in "$root"
