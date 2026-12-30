#!/usr/bin/env bash
# Optional, only for the already observed V15 click set and peak-ID maps.
set -euo pipefail
cd "$(dirname "$0")"
P1="$PWD"
B=/dev/shm/gsn16/learn
mkdir -p "$B"
source "$P1/../eval/env.sh"
cd "$P1"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR=$B
"$PY" -Bu test_invariants.py
"$PY" -Bu fit.py --ablate
"$PY" -Bu verify.py
"$PY" -Bu replay.py native static plain complete
bash devscore.sh native static plain complete
"$PY" -Bu old_audit.py
"$PY" -Bu clean.py
