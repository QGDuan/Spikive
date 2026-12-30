#!/usr/bin/env bash
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source ../gsn-split/code/env8.sh
export W10_TMP="${W10_TMP:-/dev/shm/gsn10/ray}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR="$W10_TMP/tmp"
mkdir -p "$TMPDIR"
export W10_PICK=rgb W10_PATCH=1 W10_SITE=1 W10_POLICY=S
unset W10_EXACT_GEO W10_WORKER W10_CALIBRATION W10_DUAL W10_REQUIRE_SIMD
model=$("$py" -B -c "import json;print(json.load(open('ray/data10/manifest.json'))['scan97-radio']['candidate'])")
"$py" -B code/w10bench.py init
function test_precision() {
 local variant=$1
 W10_PRECISION=$variant W10_TAG=exact$variant node code/w10bench.cjs truck bonsai scan97 scan24 garden horse room lounge >logs/w10precision_$variant.log
 "$py" -B code/w10bench.py exact$variant Z local+"$model" >logs/w10precision_${variant}_stats.log
 tail -1 metrics/w10bench_exact$variant.csv
}
test_precision x &p1=$!
test_precision f &p2=$!
test_precision xf &p3=$!
wait "$p1";wait "$p2";wait "$p3"
