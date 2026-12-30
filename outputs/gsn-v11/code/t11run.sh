#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for teacher in "${@:-sam1}"; do
 for scene in scan24 scan97 room garden truck horse bonsai lounge;do
  printf '%s %s %s\n' "$scene" "$teacher" "${T11_COUNT:-2048}"
 done
done | xargs -n3 -P"${T11_WORKERS:-12}" python3 -B code/t11pilot.py
