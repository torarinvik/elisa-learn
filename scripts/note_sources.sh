#!/bin/sh
# Keeps in FILE what SOURCE and every file that it includes say, and writes FILE only when that changes. What is made of
# SOURCE depends on FILE: the times of the sources do not tell that one was edited while it was compiled, or put back in
# the second in which that ended.
#
#   scripts/note_sources.sh FILE STARTED SOURCE
#
# STARTED is that of write_if_changed.sh.
set -eu
file=$1 started=$2
shift 2
scripts=$(dirname "$0")
known=no
if [ -f "$file" ]; then known=yes; fi
"$scripts/write_if_changed.sh" "$file" "$started" "$scripts/included_sources.sh" --contents "$@"
if [ "$known" = yes ]; then exit 0; fi
# The first time nothing is known of what was built before, so FILE is as old as the newest source.
newest=$1
"$scripts/included_sources.sh" "$@" | {
    while IFS= read -r source; do
        if [ "$source" -nt "$newest" ]; then newest=$source; fi
    done
    touch -r "$newest" "$file"
}
