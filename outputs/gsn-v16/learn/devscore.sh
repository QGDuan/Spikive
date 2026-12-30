#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
P1="$PWD"
B=/dev/shm/gsn16/learn
source "$P1/../eval/env.sh"
cd "$P1/../eval"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR=$B
"$PY" -Bu devscore.py U14 U14 U15 "${@/#/L}" --edge -j 3 --detail --save "$B/$1.edge.csv" |tee "$B/$1.edge.log"
"$PY" -Bu devscore.py U14 U14 U15 "${@/#/L}" --edge -j 3 --detail --cross --save "$B/$1.edgecross.csv" |tee "$B/$1.edgecross.log"
