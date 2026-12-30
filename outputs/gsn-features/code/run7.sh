#!/bin/bash
set -eu
source "$(dirname "$0")/env7.sh"
cd "$r"
tag="$1"
export OPENBLAS_NUM_THREADS=3
"$py" -u code/probe7.py "$@"
export OPENBLAS_NUM_THREADS=1
flock "$v/scoring.lock" "$py" -u "$d/code/eval6.py" score all "$v/$tag" --out "$r/eval/$tag"
