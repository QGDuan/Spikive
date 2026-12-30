#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/u11.sh"
export LEARN11=/dev/shm/gsn11/repeat/learn ACT11=/dev/shm/gsn11/repeat/weights
export HEBB11="$ACT11" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$py" -Bu code/repeat11.py
"$py" -Bu code/activity11.py sam1
bash code/knock11.sh U0repeat
