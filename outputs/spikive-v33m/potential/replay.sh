#!/bin/bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export PY="${PY:-$PYTHON}"
mkdir -p work
export V33M_POTENTIAL_OUT
V33M_POTENTIAL_OUT=$(mktemp -d "$PWD/work/verify-XXXXXXXX")
export TMPDIR="$V33M_POTENTIAL_OUT"
for file in recompute owen validate consensus diagram; do
 "$PY" -Bu "$file.py" >"$TMPDIR/$file.log" 2>&1 || { tail -10 "$TMPDIR/$file.log"; exit 1; }
done
for name in *.csv validation.json potential.png; do
 cmp -s "$name" "$TMPDIR/$name" || { echo "$name differs" >&2; exit 1; }
done
echo "PASS 28 scenes, 4 models, 896 prompts and all outputs"
