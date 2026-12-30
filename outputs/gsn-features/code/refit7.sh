#!/bin/bash
set -eu
source "$(dirname "$0")/env7.sh"
cd "$r"
for tag in "$@";do
 OPENBLAS_NUM_THREADS=3 "$py" -u code/refit7.py "$tag"
 flock "$v/scoring.lock" "$py" -u "$d/code/eval6.py" score all "$v/$tag" --out "$r/eval/$tag"
done
