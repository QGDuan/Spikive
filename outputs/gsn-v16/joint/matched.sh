#!/bin/bash
set -eo pipefail
run="$1"
source "$(dirname "$0")/../render/env.sh"
export R=/dev/shm/gsn16/dc TMPDIR=/dev/shm/gsn16/dc/tmp
mkdir -p "$TMPDIR"
cd ../joint
"$PY" -Bu matched16.py "$run" >logs/fixed"$run".log 2>&1
