#!/bin/sh
# Writes what COMMAND prints to FILE, unless FILE says just that. Prints nothing.
#
#   scripts/write_if_changed.sh FILE STARTED COMMAND [ARGUMENT...]
#
# What was built from an earlier FILE must be older than a new one, and some versions of make compare times by the whole
# second. So a new FILE waits for the second after STARTED, when make was started, in seconds as `date +%s` gives them.
# Fails where COMMAND does, and leaves FILE as it is.
set -eu
file=$1 started=$2 new=$1.$$
shift 2
mkdir -p "$(dirname "$file")"
trap 'rm -f "$new"' EXIT
"$@" > "$new"
if cmp -s "$new" "$file"; then exit 0; fi
[ "$(date +%s)" -gt "$started" ] || sleep 1
touch "$new"
mv -f "$new" "$file"
