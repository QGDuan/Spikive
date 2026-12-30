#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
"$PY" -Bu code/spectral16.py mixed between patch overlap >logs/soft2-fit.log 2>&1
args=(Sm=mix_mixed Sb=mix_between Sp=mix_patch So=mix_overlap)
"$PY" -Bu code/run16.py U16 "${args[@]}" --workers 5 >logs/soft2.log 2>&1
source eval/env.sh
for name in click cross;do
    flags=()
    if [[ "$name" = cross ]];then flags=(--cross);fi
    "$PY" devscore.py U16 U14 U15 "${args[@]%%=*}" --edge -j 4 --detail "${flags[@]}" --save "/dev/shm/gsn16/eval/dev/soft2-$name.csv" >"../logs/soft2-$name.score"
done
