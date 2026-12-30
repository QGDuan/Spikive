#!/usr/bin/env bash
# Run from any directory. Never point the benchmark at the desktop service.
set -euo pipefail
cd -- "$(dirname -- "$0")"
export V=$(realpath ../../gsn-v13)
mkdir -p /dev/shm/gsn14/switch metrics
export R=$(mktemp -d /dev/shm/gsn14/switch/check.XXXXXXXX)
function discard_test_directory(){
 [[ "$R" == /dev/shm/gsn14/switch/check.???????? ]] || return 1
 find -P "$R" -depth -delete
}
trap discard_test_directory EXIT
export TMPDIR="$R/tmp"
mkdir -p "$TMPDIR"
node precompile.cjs "$R/check.json"
cmp histograms.json "$R/check.json"
for name in test wave continuous;do
 bash build.sh "$name"
 if [[ "$name" != test ]];then python3 wave.py "$R/$name";fi
 if [[ "$name" == continuous ]];then python3 visual14.py "$R/$name";fi
 for script in play12 decode12 time12draw w10splat;do node --check "$R/$name/$script.js";done
done
export KEEP=0,1 PLAN=dinov3,radio,dinov3,sam1,sam2,sam1 HASHES=1 RAW=0 PROBE=0
export SCENES=scan97,scan24,horse,garden,truck,bonsai,room,lounge
node verify.cjs
SCENES=horse,garden PROBE=1 node bench.cjs base 18831 1 profile
SCENES=horse,garden PROBE=1 node bench.cjs test 18832 1 after
node bench.cjs base 18831 1 comparison13
node bench.cjs wave 18833 1 comparison14
python3 stats.py comparison13 comparison14
RAW=1 node bench.cjs base 18831 1 rgb13
RAW=1 node bench.cjs continuous 18833 1 rgb14
python3 stats.py rgb13 rgb14
node hits.cjs
node alpha.cjs continuous
node pulse.cjs continuous
node compare.cjs
bash fallback.sh
