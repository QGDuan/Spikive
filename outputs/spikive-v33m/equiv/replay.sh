#!/bin/bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
set -euo pipefail
cd "$(dirname "$0")"
export PY="${PY:-$PYTHON}"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export LD_LIBRARY_PATH="$SPIKIVE_DATA/gsn-v24/work/lib/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export V33M_EQUIV_OUT
V33M_EQUIV_OUT=$(mktemp -d "$PWD/replay-XXXXXXXX")
echo "$V33M_EQUIV_OUT"
export TMPDIR="$V33M_EQUIV_OUT"
export MPLCONFIGDIR="$TMPDIR/mpl"
for name in unroll sensitivity tokens route gradient multiplex summary diagram; do
 "$PY" -Bu "$name.py" >"$TMPDIR/$name.log" 2>&1 || { tail -20 "$TMPDIR/$name.log"; exit 1; }
done
for f in traces.csv slope.json slope.csv geometry.json tokens.json routes.json heads.csv vectors.csv timing.csv gradients.csv multiplex.csv summary.json; do
  cmp -s "$f" "$TMPDIR/$f" || { echo "$f differs" >&2; exit 1; }
done
echo 'PASS numeric replay'
