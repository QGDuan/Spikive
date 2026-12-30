#!/bin/bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$SPIKIVE_DATA/gsn-v24/work/lib/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$SPIKIVE_DATA/spikive-w14-budget/work"
export XDG_CACHE_HOME="$TMPDIR/cache" || exit $?
export TORCH_HOME="$TMPDIR/torch" MPLCONFIGDIR="$TMPDIR/mpl" CUDA_CACHE_PATH="$TMPDIR/cuda"
mkdir -p "$TMPDIR"/{cache,mpl,cuda,torch}
exec "$PYTHON" -Bu "$@"
