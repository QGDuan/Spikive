#!/bin/bash
set -eo pipefail
export FOLLOW16=1
source "$(dirname "$0")/env.sh"
labels=(Cmean=groupmean Crad=groupradius Cspr=groupspread Crisk=grouprisk Cext=groupextent Cpart=grouppart Cshape=groupshape)
"$PY" -Bu code/run16.py U16 "${labels[@]}" --workers 4 >logs/compact.log 2>&1
source eval/env.sh
for name in click cross;do
    flags=()
    if [[ "$name" = cross ]];then flags=(--cross);fi
    "$PY" devscore.py U16 U14 U15 "${labels[@]%%=*}" --edge -j 4 --detail "${flags[@]}" --save "/dev/shm/gsn16/eval/dev/compact-$name.csv" >"../logs/compact-$name.score"
done
