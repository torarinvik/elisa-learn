#!/bin/sh
# Prints an Elisa source file and every file that it includes, directly or through others, each once.
# Files of the standard library are left out, as the compiler's stamp stands for them.
# With --contents each file's text follows its name.
# usage: scripts/included_sources.sh [--contents] FILE
contents=0
if [ "$1" = --contents ]; then contents=1; shift; fi
exec awk -v contents="$contents" -v first="$1" '
# A path without "." and "folder/.." in it.
function plain(path,    parts, kept, count, place, depth) {
    count = split(path, parts, "/")
    depth = 0
    for (place = 1; place <= count; place++)
        if (parts[place] == ".." && depth > 0 && kept[depth] != "..") depth--
        else if (parts[place] != ".") kept[++depth] = parts[place]
    path = kept[1]
    for (place = 2; place <= depth; place++) path = path "/" kept[place]
    return path
}
BEGIN {
    files[1] = first
    known[first] = 1
    last = 1
    for (current = 1; current <= last; current++) {
        file = files[current]
        folder = file
        if (!sub(/\/[^\/]*$/, "/", folder)) folder = ""
        print file
        while ((status = (getline line < file)) > 0) {
            if (contents) print line
            if (line !~ /^[ \t]*include[ \t]+"/) continue
            split(line, quoted, "\"")
            if (quoted[2] ~ /^std:/) continue
            path = plain(folder quoted[2])
            if (!(path in known)) { known[path] = 1; files[++last] = path }
        }
        if (status < 0) { print "cannot read " file > "/dev/stderr"; exit 1 }
        close(file)
    }
}'
