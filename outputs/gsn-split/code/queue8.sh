#!/bin/bash
set -eu
source "$(dirname "$0")/env8.sh";cd "$h"
tag=$1;shift
for name in "$@";do
 until [ -f "$v/pred/$name/scan24.npz" ];do sleep 4;done
done
exec 7>"$v/batch8.lock"
flock 7
"$py" code/base8.py timings
bash code/score8.sh "$@" >logs/"score_$tag".log 2>&1
