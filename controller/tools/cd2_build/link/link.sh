#!/bin/sh
# Run CMake's own link command for the controller, with the output redirected away from controller/bin/controller.
# $1 = link.txt, $2 = output path. Refuses to run if the redirection did not apply.
orig=$(cat "$1")
cmd=$(printf '%s' "$orig" | sed "s| -o [^ ]*/bin/controller | -o $2 |")
[ "$cmd" = "$orig" ] && { echo "link.sh: output path not found in $1" >&2; exit 1; }
case "$cmd" in *"/bin/controller "*) echo "link.sh: would still write bin/controller" >&2; exit 1;; esac
eval "$cmd"
