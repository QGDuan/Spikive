#!/usr/bin/env bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
set -euo pipefail
cd "$(dirname "$0")/../../raw"
export TMPDIR="$PWD/work" CUDA_CACHE_PATH="$PWD/work/cuda" XDG_CACHE_HOME="$PWD/work/cache" MPLCONFIGDIR="$PWD/work/mpl"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$SPIKIVE_DATA/gsn-v24/work/lib/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
exec "$PYTHON" -Bu ../energy/code/cues.py "$@"
