#!/bin/sh
# Prints what tells one Elisa compiler from another, for the Makefile to build anew when it changes:
#
#   scripts/compiler_identity.sh COMPILER
#
# COMPILER may be the compiler itself or a script that starts it, as the installed `elisac-stage1` is. Then the
# checksum is that of the program behind it, with the sources it says it was built from. A script whose program
# cannot be found stands for itself. Fails where there is no such command.
set -eu
program=$(command -v "$1") || exit 1

is_script() { [ "$(head -c 2 "$1" | tr -d '\0')" = "#!" ]; }

# The program that a script starts, or nothing.
started_by() {
    case $1 in
        */scripts/elisac_stage1.sh)
            product=${1%/scripts/elisac_stage1.sh}/bin/elisac-stage1
            if [ -f "${ELISA_STAGE1_BIN:-}" ] && ! is_script "$ELISA_STAGE1_BIN"; then product=$ELISA_STAGE1_BIN; fi
            echo "$product" ;;
        *)
            root=$(sed -n 's/^root=//p' "$1" | head -n 1 | tr -d "\"'")
            sed -n 's/^exec "\([^"]*\)".*/\1/p' "$1" | tail -n 1 | while IFS= read -r path; do
                case $path in
                    '$root/'*) echo "$root/${path#??????}" ;;
                    *) echo "$path" ;;
                esac
            done ;;
    esac
}

for _ in 1 2 3 4; do
    is_script "$program" || break
    next=$(started_by "$program")
    [ -f "$next" ] || break
    program=$next
done
cksum < "$program"
if [ -f "$program.provenance.json" ]; then
    grep -E '"(source_revision|source_tree_sha256)"' "$program.provenance.json" || true
fi
