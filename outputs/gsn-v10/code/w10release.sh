#!/usr/bin/env bash
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source ../gsn-split/code/env8.sh
export W10_TMP="${W10_TMP:-/dev/shm/gsn10/ray}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR="$W10_TMP/tmp"
mkdir -p "$TMPDIR"
export W10_PICK=rgb W10_PATCH=1 W10_SITE=1 W10_TAG=Z W10_REQUIRE_SIMD=1 W10_DUAL=1 W10_POLICY=S
unset W10_EXACT_GEO W10_WORKER W10_CALIBRATION
model=$("$py" -B -c "import json;print(json.load(open('ray/data10/manifest.json'))['scan97-radio']['candidate'])")
"$py" -B code/w10bench.py init
node code/w10bench.cjs garden scan97 room > logs/w10Z1.log &p1=$!
node code/w10bench.cjs horse bonsai scan24 > logs/w10Z2.log &p2=$!
node code/w10bench.cjs truck lounge > logs/w10Z3.log &p3=$!
wait "$p1";wait "$p2";wait "$p3"
"$py" -B code/w10bench.py Z Z local+"$model"
"$py" -B code/w10paired.py Z
