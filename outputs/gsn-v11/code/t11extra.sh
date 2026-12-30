#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export T11_LEARN="${T11_EXTRA:-/dev/shm/gsn11/extra}" T11_SKIP=2048 T11_AUDIT=t11extra.csv
mkdir -p "$T11_LEARN"
# The heaviest scenes begin first, without changing seed order, thresholds or model.
for scene in scan24 bonsai garden scan97 truck horse lounge room;do
 for teacher in sam1 sam2 dinov3 radio; do
  printf '%s %s 6144\n' "$scene" "$teacher"
 done
done | xargs -n3 -P"${T11_WORKERS:-13}" python3 -B code/t11pilot.py
python3 -B code/t11proof.py
